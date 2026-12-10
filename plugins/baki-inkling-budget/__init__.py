"""BAKI Inkling 2 Mini automatic reasoning-budget, sampling, and coding-step guardrail plugin.

Empirical basis (BAKI V12–V15 evals, 2026-12-06..09):
- Single-pass native llama.cpp `reasoning_budget_tokens` + `temp=0.6` lifted
  IFEval `high` from 74.86% -> 91.87% strict (0 empty replies) and GPQA-Diamond
  `high` from 39.90% -> 73.23% (0% truncation) while strictly beating two-pass
  0.9 -> 0.6 sampling in accuracy, DSpark acceptance, and GPU energy.
- Greedy decoding (`temp=0.0`) at `high` effort triggers constraint-checking
  repetition loops; `temp=0.6, top_p=0.95` eliminates them.
- Track 1 & Track 2 (`SWE-bench Verified`, n=50 paired on BAKI): prefix-cache-safe
  step-budget visibility (`[Step k/40 | remaining: R]`) + two-stage unedited nudging
  (nudge@16, urgent@26) lifted single-pass `minimal 0.1` resolution from 30.0% (15/50)
  -> 56.0% (28/50, Track 1 S1) -> 62.0% (31/50, Track 2 S1-v2, +32 pp, p=0.000145,
  empty_patch 25 -> 2) and two-tier S1-v2+S4 to 72.0% (36/50) at 52.36 kJ/solve.

Hooks into Hermes' official `llm_request` middleware chain without modifying
Hermes core or immutable runtime binaries.
"""

from __future__ import annotations

import re
from typing import Any

DEFAULT_BUDGET_MESSAGE = (
    "\nOkay, I have thought enough. Let me give my final answer clearly now."
)

HIGH_EFFORTS = frozenset({"high", "xhigh", "max", "ultra"})
MEDIUM_EFFORTS = frozenset({"medium"})
LOW_EFFORTS = frozenset({"minimal", "low"})
DISABLED_EFFORTS = frozenset({"none", "off", "false"})

VALID_CODING_NUDGE_MODES = frozenset({"auto", "on", "off"})

# Exact coding edit/patch tool names (Hermes built-ins + common coding harnesses)
DIRECT_EDIT_TOOL_NAMES = frozenset(
    {
        "patch",
        "apply_patch",
        "apply_diff",
        "edit_file",
        "write_file",
        "create_file",
        "patch_file",
        "replace_file",
        "replace_file_content",
        "multi_replace_file_content",
        "write_to_file",
        "str_replace",
        "str_replace_editor",
        "file_edit",
        "file_write",
        "code_edit",
        "edit_code",
        "write_code",
        "multi_edit",
        "modify_file",
        "update_file",
        "save_file",
        "insert_lines",
    }
)
_EDIT_VERBS = frozenset({"edit", "write", "replace", "create", "modify", "insert", "update"})
_CODE_FILE_NOUNS = frozenset({"file", "files", "code", "source", "line", "lines", "content", "editor", "str"})

# Shell / terminal execution tools
SHELL_TOOL_NAMES = frozenset(
    {
        "terminal",
        "run_shell",
        "shell",
        "bash",
        "sh",
        "zsh",
        "exec",
        "run_command",
        "execute_command",
        "execute_code",
    }
)

# File / codebase inspection tools (paired with SHELL_TOOL_NAMES for auto coding detection)
FILE_INSPECT_TOOL_NAMES = frozenset(
    {
        "read_file",
        "view_file",
        "open_file",
        "cat_file",
        "file_read",
        "search_files",
        "search_code",
        "code_search",
        "grep",
        "grep_search",
        "ripgrep",
        "find_files",
        "find_by_name",
        "list_dir",
        "list_files",
        "glob",
    }
)
_INSPECT_VERBS = frozenset({"read", "view", "search", "find", "list", "open", "grep"})
_INSPECT_NOUNS = frozenset({"file", "files", "code", "dir", "directory", "repo", "symbol", "symbols"})

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def _tool_tokens(name: str) -> set[str]:
    return {tok for tok in _TOKEN_SPLIT_RE.split((name or "").strip().lower()) if tok}


def _is_edit_tool_name(name: str) -> bool:
    norm = (name or "").strip().lower()
    if not norm:
        return False
    if norm in DIRECT_EDIT_TOOL_NAMES:
        return True
    toks = _tool_tokens(norm)
    if "patch" in toks or "diff" in toks:
        return True
    return bool((toks & _EDIT_VERBS) and (toks & _CODE_FILE_NOUNS))


def _is_shell_tool_name(name: str) -> bool:
    norm = (name or "").strip().lower()
    if not norm:
        return False
    if norm in SHELL_TOOL_NAMES:
        return True
    toks = _tool_tokens(norm)
    return bool(toks & {"shell", "bash", "terminal"}) and not bool(
        toks & {"close", "read", "kill", "status"}
    )


def _is_file_inspect_tool_name(name: str) -> bool:
    norm = (name or "").strip().lower()
    if not norm:
        return False
    if norm in FILE_INSPECT_TOOL_NAMES:
        return True
    toks = _tool_tokens(norm)
    return bool((toks & _INSPECT_VERBS) and (toks & _INSPECT_NOUNS))


def _extract_tool_names(tools: Any) -> list[str]:
    if not isinstance(tools, list):
        return []
    out: list[str] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            out.append(fn["name"])
        elif isinstance(item.get("name"), str):
            out.append(item["name"])
    return out


def _has_coding_tools(tools: Any) -> bool:
    """Return True when attached tool schemas indicate an active coding/file-editing session.

    Matches when either:
      1. A direct file-edit / patch / write-file tool is present, OR
      2. A shell/terminal tool is paired with a file read/search/listing tool.
    Non-coding chats and non-coding tool suites (web search, calendar, memory, etc.) return False.
    """
    names = _extract_tool_names(tools)
    if not names:
        return False
    has_shell = False
    has_inspect = False
    for name in names:
        if _is_edit_tool_name(name):
            return True
        if _is_shell_tool_name(name):
            has_shell = True
        if _is_file_inspect_tool_name(name):
            has_inspect = True
    return has_shell and has_inspect


def _normalize_coding_nudge_mode(raw: Any) -> str | None:
    if isinstance(raw, bool):
        return "on" if raw else "off"
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in VALID_CODING_NUDGE_MODES:
            return val
        if val in ("true", "1", "yes", "enabled"):
            return "on"
        if val in ("false", "0", "no", "disabled"):
            return "off"
    return None


def _resolve_coding_nudge_mode(settings: dict[str, Any]) -> str:
    """Resolve effective coding step-nudge mode (`auto` | `on` | `off`).

    Precedence:
      1. Explicit `coding_step_nudge_mode` (`auto` | `on` | `off`), when valid.
      2. Legacy `coding_step_nudge_enabled` bool (for v0.2.0 backward compatibility).
      3. Default `"auto"`.
    """
    if "coding_step_nudge_mode" in settings and settings["coding_step_nudge_mode"] is not None:
        norm = _normalize_coding_nudge_mode(settings["coding_step_nudge_mode"])
        if norm is not None:
            return norm
    if "coding_step_nudge_enabled" in settings and settings["coding_step_nudge_enabled"] is not None:
        return "on" if bool(settings["coding_step_nudge_enabled"]) else "off"
    return "auto"


def _is_inkling_route(model: str, base_url: str) -> bool:
    m = (model or "").strip().lower()
    if "inkling" in m:
        return True
    u = (base_url or "").strip().lower()
    # Match local BAKI Inkling ports only when model alias is generic
    if (
        "127.0.0.1:8091" in u
        or "localhost:8091" in u
        or "127.0.0.1:18180" in u
        or "localhost:18180" in u
    ):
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
    raw_mode = ctx.get_config("coding_step_nudge_mode", None)
    raw_legacy = ctx.get_config("coding_step_nudge_enabled", None)
    norm_mode = _normalize_coding_nudge_mode(raw_mode)
    if norm_mode is not None:
        resolved_mode = norm_mode
    elif raw_legacy is not None:
        resolved_mode = "on" if bool(raw_legacy) else "off"
    else:
        resolved_mode = "auto"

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
        "coding_step_nudge_mode": resolved_mode,
        "coding_step_nudge_enabled": resolved_mode == "on",
        "coding_step_budget": int(ctx.get_config("coding_step_budget", 40)),
        "coding_step_nudge_after": int(ctx.get_config("coding_step_nudge_after", 16)),
        "coding_step_urgent_after": int(ctx.get_config("coding_step_urgent_after", 26)),
    }


def _apply_coding_step_nudge(
    messages: Any,
    *,
    step_budget: int,
    nudge_after: int,
    urgent_after: int = 26,
) -> tuple[list[dict[str, Any]], str] | None:
    """Append deterministic step-budget footers (+ two-stage edit nudge) across completed tool steps.

    Replays deterministically across each user turn's tool-call steps so consecutive LLM calls
    form a 100% byte-exact prefix extension (`out_{t+1}[:len(out_t)] == out_t`), preserving both
    attention KV caches and hybrid recurrent checkpoints in llama-server. Never mutates caller's
    messages list or dicts in place.
    """
    if not isinstance(messages, list) or not messages:
        return None

    budget = max(1, int(step_budget))
    eff_nudge = int(nudge_after)
    eff_urgent = int(urgent_after)

    new_messages: list[dict[str, Any]] | None = None
    step_idx = 0
    has_edited = False
    latest_tag: str | None = None
    any_modified = False

    n = len(messages)
    i = 0
    while i < n:
        m = messages[i]
        if not isinstance(m, dict):
            i += 1
            continue
        role = m.get("role")
        if role == "user":
            step_idx = 0
            has_edited = False
            i += 1
            continue
        if role == "assistant" and m.get("tool_calls"):
            step_idx += 1
            for tc in m.get("tool_calls") or []:
                fn_name = str(((tc or {}).get("function") or {}).get("name") or "")
                if _is_edit_tool_name(fn_name):
                    has_edited = True
            # Scan contiguous tool responses belonging to this assistant step
            j = i + 1
            last_tool_idx = -1
            while j < n and isinstance(messages[j], dict) and messages[j].get("role") == "tool":
                last_tool_idx = j
                j += 1
            if last_tool_idx >= 0:
                tmsg = messages[last_tool_idx]
                tcontent = tmsg.get("content")
                if isinstance(tcontent, str) and not (
                    "[Step " in tcontent and "remaining:" in tcontent
                ):
                    remaining = max(0, budget - step_idx)
                    footer = f"\n[Step {step_idx}/{budget} | remaining: {remaining}]"
                    tag = f"coding_step={step_idx}/{budget}"
                    if (not has_edited) and remaining > 0:
                        if eff_urgent > 0 and step_idx >= eff_urgent:
                            footer += (
                                f"\nURGENT: Only {remaining} steps remain and you still have NOT edited any file. "
                                "Apply your best minimal fix right now and run targeted tests."
                            )
                            tag += ",urgent_edit_nudge"
                        elif eff_nudge > 0 and step_idx >= eff_nudge:
                            footer += (
                                f"\nYou have not edited any file yet and have {remaining} steps remaining — "
                                "pinpoint the root cause, apply a minimal edit, and run tests."
                            )
                            tag += ",edit_nudge"
                    if new_messages is None:
                        new_messages = list(messages)
                    updated_tool = dict(tmsg)
                    updated_tool["content"] = tcontent + footer
                    new_messages[last_tool_idx] = updated_tool
                    any_modified = True
                    if last_tool_idx == n - 1:
                        latest_tag = tag
            i = j
            continue
        i += 1

    if not any_modified or new_messages is None:
        return None
    return new_messages, (latest_tag or "coding_step_prefix_sync")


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
    tools = updated.get("tools")
    has_tools = bool(tools)
    if not _has_explicit_budget(updated):
        if effort in HIGH_EFFORTS:
            budget = (
                settings.get("high_tool_budget_tokens", 2048)
                if has_tools
                else settings.get("high_budget_tokens", 4096)
            )
        elif effort in MEDIUM_EFFORTS:
            budget = settings.get("medium_budget_tokens", 2048)
        else:
            budget = settings.get("minimal_budget_tokens", 2048)

        if budget >= 0:
            extra["reasoning_budget_tokens"] = budget
            if not extra.get("reasoning_budget_message"):
                extra["reasoning_budget_message"] = settings.get(
                    "reasoning_budget_message", DEFAULT_BUDGET_MESSAGE
                )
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

    # 4. Prefix-cache-safe coding step-budget footer & two-stage edit nudge (v0.3.0 auto/on/off)
    nudge_mode = _resolve_coding_nudge_mode(settings)
    should_nudge = (
        (nudge_mode == "on" and has_tools)
        or (nudge_mode == "auto" and _has_coding_tools(tools))
    )
    if should_nudge:
        nudge_res = _apply_coding_step_nudge(
            updated.get("messages"),
            step_budget=int(settings.get("coding_step_budget", 40)),
            nudge_after=int(settings.get("coding_step_nudge_after", 16)),
            urgent_after=int(settings.get("coding_step_urgent_after", 26)),
        )
        if nudge_res is not None:
            updated["messages"], nudge_tag = nudge_res
            changed = True
            reasons.append(nudge_tag)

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
