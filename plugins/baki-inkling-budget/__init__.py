"""BAKI Inkling 2 Mini automatic reasoning-budget & sampling guardrail plugin.

Empirical basis (BAKI V12 eval, 2026-12-06/07):
- Single-pass native llama.cpp `reasoning_budget_tokens` + `temp=0.6` lifted
  IFEval `high` from 74.86% -> 91.87% strict (0 empty replies) and GPQA-Diamond
  `high` from 39.90% -> 73.23% (0% truncation) while strictly beating two-pass
  0.9 -> 0.6 sampling in accuracy, DSpark acceptance, and GPU energy.
- Greedy decoding (`temp=0.0`) at `high` effort triggers constraint-checking
  repetition loops; `temp=0.6, top_p=0.95` eliminates them.

Hooks into Hermes' official `llm_request` middleware chain without modifying
Hermes core or immutable V12 binaries.
"""

from __future__ import annotations

from typing import Any

DEFAULT_BUDGET_MESSAGE = (
    "\nOkay, I have thought enough. Let me give my final answer clearly now."
)

HIGH_EFFORTS = frozenset({"high", "xhigh", "max", "ultra"})
MEDIUM_EFFORTS = frozenset({"medium"})
LOW_EFFORTS = frozenset({"minimal", "low"})
DISABLED_EFFORTS = frozenset({"none", "off", "false"})


def _is_inkling_route(model: str, base_url: str) -> bool:
    m = (model or "").strip().lower()
    if "inkling" in m:
        return True
    u = (base_url or "").strip().lower()
    # Match local BAKI Inkling ports only when model alias is generic
    if ("127.0.0.1:8091" in u or "localhost:8091" in u or "127.0.0.1:18180" in u or "localhost:18180" in u):
        return "bonsai" not in m
    return False


def _extract_effort(request: dict[str, Any]) -> str:
    extra = request.get("extra_body")
    if not isinstance(extra, dict):
        extra = {}

    for candidate in (
        request.get("reasoning_effort"),
        extra.get("reasoning_effort"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip().lower()

    reasoning_obj = extra.get("reasoning")
    if isinstance(reasoning_obj, dict):
        if reasoning_obj.get("enabled") is False:
            return "none"
        eff = reasoning_obj.get("effort")
        if isinstance(eff, str) and eff.strip():
            return eff.strip().lower()

    # BAKI daily llama-server default is minimal (0.1)
    return "minimal"


def _has_explicit_budget(request: dict[str, Any]) -> bool:
    if request.get("reasoning_budget_tokens") is not None:
        return True
    extra = request.get("extra_body")
    if isinstance(extra, dict) and extra.get("reasoning_budget_tokens") is not None:
        return True
    return False


def _read_settings(ctx: Any) -> dict[str, Any]:
    return {
        "enabled": bool(ctx.get_config("enabled", True)),
        "minimal_budget_tokens": int(ctx.get_config("minimal_budget_tokens", 2048)),
        "medium_budget_tokens": int(ctx.get_config("medium_budget_tokens", 2048)),
        "high_budget_tokens": int(ctx.get_config("high_budget_tokens", 4096)),
        "high_tool_budget_tokens": int(ctx.get_config("high_tool_budget_tokens", 2048)),
        "answer_reserve_tokens": int(ctx.get_config("answer_reserve_tokens", 1536)),
        "guard_greedy_temperature": bool(ctx.get_config("guard_greedy_temperature", True)),
        "reasoning_budget_message": str(
            ctx.get_config("reasoning_budget_message", DEFAULT_BUDGET_MESSAGE)
        ),
    }


def apply_inkling_budget_policy(
    request: dict[str, Any],
    *,
    model: str = "",
    base_url: str = "",
    api_mode: str = "",
    settings: dict[str, Any],
) -> dict[str, Any] | None:
    """Pure policy transform returning updated request dict, or None when no change applies."""
    if not settings.get("enabled", True):
        return None
    if api_mode and api_mode != "chat_completions":
        return None
    eff_model = str(model or request.get("model") or "")
    if not _is_inkling_route(eff_model, str(base_url or "")):
        return None

    effort = _extract_effort(request)
    if effort in DISABLED_EFFORTS:
        return None

    updated = dict(request)
    extra = dict(updated.get("extra_body") or {}) if isinstance(updated.get("extra_body"), dict) else {}
    changed = False
    reasons: list[str] = []

    # 1. Determine effort-tier thinking budget unless caller already set an explicit budget
    has_tools = bool(updated.get("tools"))
    if not _has_explicit_budget(updated):
        if effort in HIGH_EFFORTS:
            budget = (
                settings["high_tool_budget_tokens"]
                if has_tools
                else settings["high_budget_tokens"]
            )
        elif effort in MEDIUM_EFFORTS:
            budget = settings["medium_budget_tokens"]
        else:
            budget = settings["minimal_budget_tokens"]

        if budget >= 0:
            extra["reasoning_budget_tokens"] = budget
            if not extra.get("reasoning_budget_message"):
                extra["reasoning_budget_message"] = settings["reasoning_budget_message"]
            changed = True
            reasons.append(f"effort={effort},budget={budget}")
    else:
        raw_b = updated.get("reasoning_budget_tokens", extra.get("reasoning_budget_tokens"))
        budget = int(raw_b) if isinstance(raw_b, int) else -1

    # 2. Lift greedy temperature=0 to 0.6/0.95 on medium/high+ effort to prevent thought loops
    if settings.get("guard_greedy_temperature", True) and (effort in MEDIUM_EFFORTS or effort in HIGH_EFFORTS):
        temp = updated.get("temperature")
        if temp is not None and float(temp) == 0.0:
            updated["temperature"] = 0.6
            if updated.get("top_p") is None or float(updated["top_p"]) >= 1.0:
                updated["top_p"] = 0.95
            changed = True
            reasons.append("temp=0->0.6")

    # 3. Guarantee max_tokens headroom above reasoning_budget_tokens so answer phase never clips
    reserve = max(256, int(settings.get("answer_reserve_tokens", 1536)))
    if budget > 0:
        min_total = budget + reserve
        for tok_key in ("max_completion_tokens", "max_tokens"):
            cur_max = updated.get(tok_key)
            if isinstance(cur_max, int) and cur_max > 0 and cur_max < min_total:
                updated[tok_key] = min_total
                changed = True
                reasons.append(f"{tok_key}={cur_max}->{min_total}")
                break

    if not changed:
        return None

    if extra:
        updated["extra_body"] = extra
    return {
        "request": updated,
        "source": "baki-inkling-budget",
        "reason": ";".join(reasons),
    }


def register(ctx: Any) -> None:
    """Register the Inkling 2 Mini reasoning-budget middleware with Hermes."""

    def _middleware(**kw: Any) -> dict[str, Any] | None:
        request = kw.get("request")
        if not isinstance(request, dict):
            return None
        settings = _read_settings(ctx)
        return apply_inkling_budget_policy(
            request,
            model=str(kw.get("model") or ""),
            base_url=str(kw.get("base_url") or ""),
            api_mode=str(kw.get("api_mode") or ""),
            settings=settings,
        )

    ctx.register_middleware("llm_request", _middleware)
