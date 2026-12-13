"""BAKI Inkling 2 Mini automatic reasoning-budget, sampling, and coding-step guardrail plugin (v0.4.0).

Empirical basis (BAKI V12–V16 evals, 2026-12-06..10):
- Single-pass native llama.cpp `reasoning_budget_tokens` + `temp=0.6` lifted
  IFEval `high` from 74.86% -> 91.87% strict (0 empty replies) and GPQA-Diamond
  `high` from 39.90% -> 73.23% (0% truncation) while strictly beating two-pass
  0.9 -> 0.6 sampling in accuracy, DSpark acceptance, and GPU energy.
- Greedy decoding (`temp=0.0`) at `high` effort triggers constraint-checking
  repetition loops; `temp=0.6, top_p=0.95` eliminates them.
- Track 1–3 (`SWE-bench Verified`, n=50 paired on BAKI): prefix-cache-safe
  step-budget visibility (`[Step k/40 | remaining: R]`) + two-stage unedited nudging
  (nudge@16, urgent@26) lifted single-pass `minimal 0.1` resolution from 30.0% (15/50)
  -> 56.0% (28/50, Track 1 S1) -> 62.0% (31/50, Track 2 S1-v2, +32 pp, p=0.000145,
  empty_patch 25 -> 2) and two-tier escalation to 72%–80%+.
- v0.4.0 adds shell/terminal file-edit detection (avoiding false unedited nudges
  when edits occur via `sed -i`, `python -c`, `git apply`, `patch`, `tee`, or
  non-`/tmp/` redirections while preserving 100% KV prefix invariance) and opt-in
  adaptive coding effort escalation (`auto_escalate_coding_effort: false` default).

Hooks into Hermes' official `llm_request` middleware chain without modifying
Hermes core or immutable runtime binaries.
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlparse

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
_EDIT_VERBS = frozenset({"edit", "write", "replace", "create", "modify", "insert", "update", "apply"})
_READONLY_TOOL_VERBS = frozenset({"read", "view", "show", "get", "inspect", "list", "search", "review", "compare", "check"})
_CODE_FILE_NOUNS = frozenset({"file", "files", "code", "source", "line", "lines", "content", "editor", "str"})

APPROVED_INKLING_HOSTS = frozenset({"127.0.0.1", "localhost"})
APPROVED_INKLING_PORTS = frozenset({8091, 18180, 9119})
APPROVED_INKLING_MODELS = frozenset(
    {
        "inkling-2-mini",
        "inkling-2-mini-gsq-rco-iq3_s",
        "inkling-2-mini-ud-q3_k_xl",
        "local-inkling2",
    }
)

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

# Shell / terminal in-place file-edit detection patterns (v0.4.0)
_SHELL_SED_INPLACE_RE = re.compile(r"(?:^|[;&|(\s])sed\s+(?:[^\n;&|]*\s)?(?:-[a-zA-Z]*i|--in-place)\b")
_SHELL_PERL_INPLACE_RE = re.compile(r"(?:^|[;&|(\s])perl\s+(?:[^\n;&|]*\s)?-[a-zA-Z]*i")
_SHELL_GIT_APPLY_RE = re.compile(r"(?:^|[;&|(\s])git\s+apply\b")
_SHELL_GIT_APPLY_DRY_RE = re.compile(r"--(?:check|stat|numstat|summary)\b")
_SHELL_PATCH_RE = re.compile(r"(?:^|[;&|(\s])patch\s+(?:[^\n;&|]*\s)?-p\d*")
_SHELL_PATCH_DRY_RE = re.compile(r"--dry-run\b")
_SHELL_TEE_RE = re.compile(r"(?:^|[;&|(\s])tee\s+(?:-[a-zA-Z]+\s+)*([^\s;&|<>]+)")
_SHELL_PY_WRITE_RE = re.compile(
    r"(?:open\s*\([^)]*,\s*(?:mode\s*=\s*)?['\"][waxr+]*[wa+][waxr+b]*['\"]|\.write_text\s*\(|\.write_bytes\s*\()"
)
_SHELL_PY_OPEN_PATH_RE = re.compile(
    r"(?:open|Path)\s*\(\s*[rRbBuUfF]*['\"]([^'\"]+)['\"]"
)
# Match shell output redirection (`>` or `>>`) while ignoring fd redirects (`2>&1`, `>&2`, `1>&2`)
_SHELL_REDIRECT_RE = re.compile(r"(?:^|[^0-9>&])>>?\s*['\"]?([^\s;&|<>'\"`]+)")


def _is_scratch_or_null_path(path: str) -> bool:
    p = (path or "").strip().strip("'\"")
    if not p:
        return True
    if p.startswith("/dev/"):
        return True
    if p.startswith("/tmp/") or p == "/tmp" or p.startswith("$TMPDIR/") or p.startswith("${TMPDIR}"):
        return True
    if p.startswith("&"):  # fd target like >&1 / >&2
        return True
    return False


def _extract_shell_command_text(arguments: Any) -> str:
    if isinstance(arguments, dict):
        for k in ("command", "cmd", "script", "code"):
            v = arguments.get(k)
            if isinstance(v, str) and v.strip():
                return v
        return ""
    if isinstance(arguments, str):
        raw = arguments.strip()
        if not raw:
            return ""
        try:
            parsed = json.loads(raw)
        except Exception:
            return ""
        if isinstance(parsed, dict):
            for k in ("command", "cmd", "script", "code"):
                v = parsed.get(k)
                if isinstance(v, str) and v.strip():
                    return v
    return ""


def _is_shell_file_edit_command(cmd: str) -> bool:
    """Return True when a shell/terminal command performs a clear in-place file edit outside `/tmp/`."""
    if not cmd or not isinstance(cmd, str):
        return False

    # 1. `sed -i` / `perl -pi` (check if strictly targeting /tmp/ only)
    if _SHELL_SED_INPLACE_RE.search(cmd) or _SHELL_PERL_INPLACE_RE.search(cmd):
        # Extract last path-like token if simple single-command targeting /tmp/
        non_tmp_paths = [
            tok for tok in re.findall(r"(?:^|\s)([./a-zA-Z0-9_~-]+\.[a-zA-Z0-9_]+)", cmd)
            if not _is_scratch_or_null_path(tok)
        ]
        # If there are path-like tokens and ALL of them are /tmp/ scratch files, ignore
        all_paths = re.findall(r"(?:^|\s)((?:/tmp/|\$TMPDIR/)[^\s'\";&|]+)", cmd)
        if all_paths and not non_tmp_paths:
            return False
        return True

    # 2. `git apply` (unless --check / --stat)
    if _SHELL_GIT_APPLY_RE.search(cmd) and not _SHELL_GIT_APPLY_DRY_RE.search(cmd):
        return True

    # 3. `patch -p...` (unless --dry-run)
    if _SHELL_PATCH_RE.search(cmd) and not _SHELL_PATCH_DRY_RE.search(cmd):
        return True

    # 4. `tee <target>` outside /tmp/ and /dev/
    for m in _SHELL_TEE_RE.finditer(cmd):
        if not _is_scratch_or_null_path(m.group(1)):
            return True

    # 5. Python inline file writes (`open(..., 'w')`, `Path(...).write_text(...)`) outside /tmp/
    if _SHELL_PY_WRITE_RE.search(cmd):
        paths = _SHELL_PY_OPEN_PATH_RE.findall(cmd)
        if not paths:
            # Dynamic variable path (e.g., `open(path, 'w')`) in a repo edit snippet
            return True
        if any(not _is_scratch_or_null_path(p) for p in paths):
            return True

    # 6. Shell redirection `>` / `>>` to a non-/tmp/, non-/dev/ file
    # Strip quoted strings inside python -c / grep args so comparison `>` inside quotes isn't misread
    stripped = re.sub(r"'[^']*'", "''", cmd)
    stripped = re.sub(r'"[^"]*"', '""', stripped)
    for m in _SHELL_REDIRECT_RE.finditer(stripped):
        target = m.group(1)
        if not _is_scratch_or_null_path(target):
            return True

    return False


def _tool_call_edits_file(tc: Any) -> bool:
    if not isinstance(tc, dict):
        return False
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    fn_name = str(fn.get("name") or "")
    if _is_edit_tool_name(fn_name):
        return True
    if _is_shell_tool_name(fn_name):
        cmd = _extract_shell_command_text(fn.get("arguments"))
        if _is_shell_file_edit_command(cmd):
            return True
    return False


def _count_current_turn_tool_steps(messages: Any) -> int:
    """Count completed assistant tool-call steps since the latest user message."""
    if not isinstance(messages, list) or not messages:
        return 0
    step_idx = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "user":
            step_idx = 0
        elif role == "assistant" and m.get("tool_calls"):
            step_idx += 1
    return step_idx


def _tool_tokens(name: str) -> set[str]:
    return {tok for tok in _TOKEN_SPLIT_RE.split((name or "").strip().lower()) if tok}


def _is_edit_tool_name(name: str) -> bool:
    norm = (name or "").strip().lower()
    if not norm:
        return False
    if norm in DIRECT_EDIT_TOOL_NAMES:
        return True
    toks = _tool_tokens(norm)
    if toks & _READONLY_TOOL_VERBS:
        return False
    if ("patch" in toks or "diff" in toks) and bool(toks & _EDIT_VERBS):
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


def _is_inkling_route(model: str, base_url: str, *, settings: dict[str, Any] | None = None) -> bool:
    m = (model or "").strip().lower()
    if not m:
        return False
    cfg_models = (settings or {}).get("approved_models")
    allowed_models = (
        frozenset(str(x).strip().lower() for x in cfg_models if str(x).strip())
        if isinstance(cfg_models, (list, tuple, set, frozenset)) and cfg_models
        else APPROVED_INKLING_MODELS
    )
    if m not in allowed_models:
        return False

    u = (base_url or "").strip()
    if not u:
        return True

    parsed = urlparse(u if "://" in u else f"http://{u}")
    host = (parsed.hostname or "").strip().lower()
    try:
        port = parsed.port
    except ValueError:
        return False

    cfg_ports = (settings or {}).get("approved_ports")
    allowed_ports = (
        frozenset(int(x) for x in cfg_ports)
        if isinstance(cfg_ports, (list, tuple, set, frozenset)) and cfg_ports
        else APPROVED_INKLING_PORTS
    )
    return host in APPROVED_INKLING_HOSTS and port in allowed_ports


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
        "auto_escalate_coding_effort": bool(ctx.get_config("auto_escalate_coding_effort", False)),
        "auto_escalate_after_step": int(ctx.get_config("auto_escalate_after_step", 20)),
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
                if _tool_call_edits_file(tc):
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
    if not _is_inkling_route(eff_model, str(base_url or ""), settings=settings):
        return None

    effort = _extract_effort(request)
    if effort in DISABLED_EFFORTS:
        return None

    updated = dict(request)
    extra = dict(updated.get("extra_body") or {}) if isinstance(updated.get("extra_body"), dict) else {}
    changed = False
    reasons: list[str] = []

    # 1. Determine coding session status & optional opt-in adaptive effort escalation (v0.4.0)
    tools = updated.get("tools")
    has_tools = bool(tools)
    nudge_mode = _resolve_coding_nudge_mode(settings)
    should_nudge = (
        (nudge_mode == "on" and has_tools)
        or (nudge_mode == "auto" and _has_coding_tools(tools))
    )

    if (
        bool(settings.get("auto_escalate_coding_effort", False))
        and should_nudge
        and effort in LOW_EFFORTS
    ):
        esc_after = max(1, int(settings.get("auto_escalate_after_step", 20)))
        cur_steps = _count_current_turn_tool_steps(updated.get("messages"))
        if cur_steps >= esc_after:
            prev_effort = effort
            effort = "high"
            updated["reasoning_effort"] = "high"
            extra["reasoning_effort"] = "high"
            reasoning_obj = extra.get("reasoning")
            if isinstance(reasoning_obj, dict):
                updated_reasoning = dict(reasoning_obj)
                updated_reasoning["effort"] = "high"
                extra["reasoning"] = updated_reasoning
            changed = True
            reasons.append(f"auto_escalate={prev_effort}->high@step{cur_steps}")

    # 2. Determine effort-tier thinking budget unless caller already set an explicit budget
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

    # 3. Lift greedy temperature=0 to 0.6/0.95 on medium/high+ effort to prevent thought loops
    if settings.get("guard_greedy_temperature", True) and (effort in MEDIUM_EFFORTS or effort in HIGH_EFFORTS):
        temp = updated.get("temperature")
        if temp is not None and float(temp) == 0.0:
            updated["temperature"] = 0.6
            if updated.get("top_p") is None or float(updated["top_p"]) >= 1.0:
                updated["top_p"] = 0.95
            changed = True
            reasons.append("temp=0->0.6")

    # 4. Guarantee max_tokens headroom above reasoning_budget_tokens so answer phase never clips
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

    # 5. Prefix-cache-safe coding step-budget footer & two-stage edit nudge (v0.3.0/v0.4.0 auto/on/off)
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
