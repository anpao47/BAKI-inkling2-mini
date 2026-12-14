#!/usr/bin/env python3
"""
Track B (V22) — Blinded DISIRI + BAKI Read-Only Code Reviewer Role Trial.

Strict Zero-Leakage, Paired Control Architecture:
  1. Arm 0 (Control — Frozen P0):
     Loads frozen candidate patches `P0` (`--frozen-p0-jsonl`, recorded with exact SHA-256)
     before any BAKI review or grading begins.
  2. Arm 1 (Treatment — Blinded BAKI Review + At Most One Reviser Pass):
     - Enforces approved local endpoint (`127.0.0.1:8091`) and exact model alias
       (`Inkling-2-Mini-GSQ-RCO-IQ3_S`).
     - Enforces reviewer middleware overrides (`coding_step_nudge_mode: "off"`,
       `auto_escalate_coding_effort: false`) without altering global coding defaults.
     - Enforces read-only tools independently (`list_dir`, `read_file`, `search_code`,
       `view_diff`, plus optional disposable read-only `run_readonly_test`). NO file-mutating tools.
     - Strips gold `patch`, `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`, and any prior
       grader outcomes before review (`sanitize_task_for_review`).
     - Enforces strict 3-verdict JSON contract:
         * `ACCEPT` (confidence: high|medium, summary) -> keep P0 unchanged
         * `ABSTAIN` (reason) -> keep P0 unchanged
         * `DEFECT` (findings: [{file, lines, failure_condition, repro_or_test}])
           Any DEFECT missing those required fields is automatically downgraded to ABSTAIN.
     - Bounded <= 1 revision pass triggered ONLY on validated DEFECT (via `--reviser-url`
       or `--frozen-p1-jsonl`), receiving ONLY `problem_statement`, `P0`, and `findings`.
  3. Post-Freeze Strict Grading (`SKIP != PASS`) & Paired Decision Gate:
     - Grades P0 and P_final identically via `grade_task_strict` (`SKIP != PASS`).
     - Reports paired outcomes (`both_pass`, `repaired`, `regressed`, `both_fail`),
       net verified repairs, Wilson 95% CIs, exact paired McNemar `p`, false-alarm rate
       on clean P0 patches, severe miss count, abstention/downgrade/citation-validity rates,
       p50/p95 review latency, integrated GPU joules, and incremental J per net fix.
     - Keep-vs-control gate: keeps simpler DISIRI-only control unless
       `net_verified_repairs > 0`, `regressed == 0`, and VRAM/thermal budgets hold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import urllib.request
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(REPO_ROOT / "plugins") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "plugins"))

# Avoid hermes_bootstrap re-exec when running standalone under eval venv
sys.modules.setdefault("hermes_bootstrap", types.ModuleType("hermes_bootstrap"))
_h_pkg = types.ModuleType("hermes_cli")
_h_mw = types.ModuleType("hermes_cli.middleware")
_h_mw.apply_llm_request_middleware = lambda payload, **kw: types.SimpleNamespace(payload=payload, trace=[])
_h_pkg.middleware = _h_mw
sys.modules.setdefault("hermes_cli", _h_pkg)
sys.modules.setdefault("hermes_cli.middleware", _h_mw)

import importlib.util  # noqa: E402

import build_blind25_manifest as b25  # noqa: E402
import run_track2_swebench60 as t2  # noqa: E402
import run_track9_s5select_v4 as t9  # noqa: E402


def _load_baki_budget_plugin():
    mod_path = REPO_ROOT / "plugins" / "baki-inkling-budget" / "__init__.py"
    spec = importlib.util.spec_from_file_location("baki_inkling_budget_plugin", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BAKI_PLUGIN = _load_baki_budget_plugin()

APPROVED_REVIEWER_ENDPOINT = "http://127.0.0.1:8091/v1"
APPROVED_REVIEWER_MODEL = "Inkling-2-Mini-GSQ-RCO-IQ3_S"
SANDBOX_PARENT = Path("/tmp/baki_swebench_sandboxes")

READONLY_TOOL_NAMES = frozenset({"list_dir", "read_file", "search_code", "view_diff", "run_readonly_test"})
FORBIDDEN_LEAK_KEYS = frozenset({"patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS", "resolved", "p0_resolved", "gold_patch"})

REVIEWER_SETTINGS: dict[str, Any] = {
    "enabled": True,
    "coding_step_nudge_mode": "off",
    "coding_step_nudge_enabled": False,
    "auto_escalate_coding_effort": False,
    "coding_step_budget": 16,
    "approved_ports": [8091],
    "approved_models": [APPROVED_REVIEWER_MODEL],
}

REVIEWER_SYSTEM_PROMPT = (
    "You are BAKI, a strict, read-only blinded code reviewer auditing a proposed unified diff (P0) "
    "for a Python repository bug report. You do NOT know whether P0 passes or fails tests.\n"
    "You have read-only inspection tools only: list_dir, read_file, search_code, and view_diff "
    "(plus run_readonly_test if enabled). You CANNOT edit files.\n"
    "Your goal is HIGH PRECISION: avoid false alarms on correct patches, and flag DEFECT only "
    "when you have verified a concrete, reproducible bug or missed requirement directly in the code.\n"
    "CRITICAL RULE ON SOURCE-ONLY PATCHES:\n"
    "- P0 is a source-code-only patch applied to unmodified base_commit (test updates are NOT part of P0).\n"
    "- If an existing test in base_commit fails ONLY because that old test hardcodes the old buggy behavior "
    "that the Problem Statement explicitly asks to change, that is EXPECTED and is NOT a defect in P0.\n"
    "- NEVER flag DEFECT merely because an outdated pre-fix test fails when P0 implements the requested fix.\n"
    "When you finish inspecting, output ONLY a single valid JSON object (no surrounding prose) matching "
    "EXACTLY one of these three schemas:\n"
    '1. {"verdict": "ACCEPT", "confidence": "high"|"medium", "summary": "<concise justification>"}\n'
    '2. {"verdict": "ABSTAIN", "reason": "<why uncertain or insufficient evidence>"}\n'
    '3. {"verdict": "DEFECT", "findings": [{"file": "<repo-relative source file path>", "lines": "<line or range>", '
    '"failure_condition": "<exact concrete bug/edge case in P0>", "repro_or_test": "<minimal executable check or test>"}]}\n'
    "Rules:\n"
    "- Use ACCEPT when the patch cleanly and completely addresses the problem statement with no verified bugs.\n"
    "- Use ABSTAIN when you are uncertain—never speculate or nitpick style.\n"
    "- Use DEFECT ONLY when every finding cites an exact source file path, exact line/range, concrete failure "
    "condition in P0, and minimal executable reproduction/test check."
)


def sanitize_task_for_review(task: dict[str, Any], p0_patch: str) -> dict[str, Any]:
    """Return a strictly zero-leakage review input containing no gold patch, tests, or grader labels."""
    clean = {
        "instance_id": str(task["instance_id"]),
        "repo": str(task["repo"]),
        "repo_key": str(task.get("repo_key") or ""),
        "version": str(task.get("version") or ""),
        "base_commit": str(task["base_commit"]),
        "problem_statement": str(task["problem_statement"]),
        "mirror_path": str(task.get("mirror_path") or ""),
        "venv_path": str(task.get("venv_path") or ""),
        "p0_patch": str(p0_patch or ""),
        "p0_sha256": hashlib.sha256(str(p0_patch or "").encode("utf-8")).hexdigest(),
    }
    for forbidden in FORBIDDEN_LEAK_KEYS:
        assert forbidden not in clean, f"Zero-leakage violation: {forbidden} present in review input"
    return clean


def build_readonly_tool_schemas(*, allow_readonly_test: bool = False) -> list[dict[str, Any]]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "view_diff",
                "description": "Return the complete frozen P0 unified diff under review.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_dir",
                "description": "List files and directories at a repo-relative path.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "Repo-relative directory (default '.')"}},
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a line range from an unmodified base_commit file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_code",
                "description": "Search unmodified base_commit source files with ripgrep/grep.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string", "description": "Optional repo-relative subpath"},
                    },
                    "required": ["pattern"],
                },
            },
        },
    ]
    if allow_readonly_test:
        tools.append({
            "type": "function",
            "function": {
                "name": "run_readonly_test",
                "description": (
                    "Execute a read-only Python check or existing test command against a disposable copy "
                    "of base_commit with P0 applied (never mutates the repository)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        })
    return tools


def _safe_resolve_under(root: Path, rel: str) -> Path | None:
    rel_clean = str(rel or ".").strip().lstrip("/")
    cand = (root / rel_clean).resolve()
    try:
        cand.relative_to(root.resolve())
        return cand
    except ValueError:
        return None


_ENV_OR_SYNTAX_ERR_PATTERNS = (
    "command not found",
    "ERROR: usage:",
    "ERROR: file or directory not found",
    "ERROR: unrecognized arguments",
    'File "<string>"',
)


def classify_readonly_test_outcome(
    command: str,
    rc: int | None,
    output: str,
    timed_out: bool,
    *,
    patch_apply_failed: bool = False,
) -> dict[str, Any]:
    """Classify a `run_readonly_test` execution to separate genuine P0 failures from command/syntax errors."""
    cmd_l = (command or "").strip().lower()
    out_s = str(output or "")
    is_existing_suite = bool(
        re.search(r"\b(?:pytest|runtests\.py|unittest)\b", cmd_l)
        and ("-c " not in cmd_l and "-c'" not in cmd_l and '-c"' not in cmd_l)
    )
    if patch_apply_failed:
        return {
            "command": command,
            "rc": -1,
            "timed_out": False,
            "failed": True,
            "env_or_syntax_error": False,
            "is_existing_suite": False,
            "valid_repro_failure": True,
            "patch_apply_failed": True,
        }
    failed = bool((not timed_out) and (rc is not None) and (rc != 0))
    env_or_syntax = False
    if failed:
        if rc in (126, 127):
            env_or_syntax = True
        elif rc in (2, 4) and ("pytest" in cmd_l) and any(
            pat in out_s for pat in ("ERROR: usage:", "ERROR: file or directory not found", "ERROR: unrecognized arguments")
        ):
            env_or_syntax = True
        elif 'File "<string>"' in out_s and ("SyntaxError:" in out_s or "IndentationError:" in out_s):
            env_or_syntax = True
        elif "command not found" in out_s.lower():
            env_or_syntax = True
    return {
        "command": command,
        "rc": rc,
        "timed_out": bool(timed_out),
        "failed": failed,
        "env_or_syntax_error": env_or_syntax,
        "is_existing_suite": is_existing_suite,
        "valid_repro_failure": bool(failed and (not env_or_syntax)),
        "patch_apply_failed": False,
    }


def execute_readonly_tool_detailed(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    repo_root: Path,
    p0_patch: str,
    clean_task: dict[str, Any],
    allow_readonly_test: bool = False,
) -> tuple[str, dict[str, Any] | None]:
    """Independently enforce strict read-only tool execution and return (output_text, optional_test_meta)."""
    if tool_name not in READONLY_TOOL_NAMES:
        return f"ERROR: tool '{tool_name}' is forbidden in read-only reviewer profile.", None
    if tool_name == "run_readonly_test" and not allow_readonly_test:
        return "ERROR: run_readonly_test is disabled for this review run.", None

    if tool_name == "view_diff":
        if not p0_patch.strip():
            return "(empty P0 patch)", None
        return p0_patch[:24000], None

    if tool_name == "list_dir":
        target = _safe_resolve_under(repo_root, str(arguments.get("path", ".")))
        if target is None or not target.is_dir():
            return f"ERROR: directory not found: {arguments.get('path', '.')}", None
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        return "\n".join(entries[:200]), None

    if tool_name == "read_file":
        rel = str(arguments.get("path", ""))
        target = _safe_resolve_under(repo_root, rel)
        if target is None or not target.is_file():
            return f"ERROR: file not found: {rel}", None
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, int(arguments.get("start_line") or 1))
        e = min(len(lines), int(arguments.get("end_line") or (s + 160)))
        if e < s:
            e = min(len(lines), s + 80)
        e = min(e, s + 250)
        numbered = [f"{ln}: {lines[ln - 1]}" for ln in range(s, e + 1)]
        return f"# {rel} (lines {s}-{e} of {len(lines)})\n" + "\n".join(numbered), None

    if tool_name == "search_code":
        pat = str(arguments.get("pattern") or "").strip()
        if not pat:
            return "ERROR: empty search pattern", None
        sub = str(arguments.get("path") or ".")
        target = _safe_resolve_under(repo_root, sub)
        if target is None or not target.exists():
            return f"ERROR: search path not found: {sub}", None
        cmd = ["grep", "-rn", "-E", "--binary-files=without-match", "-m", "60", pat, str(target)]
        rc, out, timed_out = t9._run_subprocess_isolated(cmd, cwd=repo_root, env=os.environ.copy(), timeout_s=15)
        if timed_out:
            return "ERROR: search timed out", None
        prefix = str(repo_root.resolve()) + "/"
        cleaned = "\n".join(line.replace(prefix, "", 1) for line in out.splitlines()[:80])
        return (cleaned if cleaned.strip() else "(no matches)"), None

    if tool_name == "run_readonly_test":
        cmd_str = str(arguments.get("command") or "").strip()
        if not cmd_str:
            return "ERROR: empty command", None
        # Run inside an isolated disposable copy of base_commit + P0 so repo_root is NEVER mutated
        SANDBOX_PARENT.mkdir(parents=True, exist_ok=True)
        td = Path(tempfile.mkdtemp(prefix="baki_revtest_", dir=str(SANDBOX_PARENT)))
        scr = Path(tempfile.mkdtemp(prefix="baki_revscr_", dir=str(SANDBOX_PARENT)))
        try:
            t9._export_task_sandbox(clean_task, td)
            if p0_patch.strip():
                ok_a, msg_a = t2.prep.apply_patch_str(td, p0_patch)
                if not ok_a:
                    meta = classify_readonly_test_outcome(cmd_str, -1, msg_a, False, patch_apply_failed=True)
                    return f"P0_PATCH_APPLY_FAILED: {msg_a[:300]}", meta
            py, env = t9._task_python_env(clean_task, td, scr)
            run_cmd = ["bash", "-lc", f'export PATH="{Path(py).parent}:$PATH"; {cmd_str}']
            rc, out, timed_out = t9._run_subprocess_isolated(run_cmd, cwd=td, env=env, timeout_s=45)
            status = "TIMEOUT" if timed_out else f"EXIT={rc}"
            meta = classify_readonly_test_outcome(cmd_str, rc, out, timed_out)
            return f"[{status}]\n{out[-6000:]}", meta
        finally:
            shutil.rmtree(td, ignore_errors=True)
            shutil.rmtree(scr, ignore_errors=True)

    return f"ERROR: unhandled tool '{tool_name}'", None


def execute_readonly_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    repo_root: Path,
    p0_patch: str,
    clean_task: dict[str, Any],
    allow_readonly_test: bool = False,
) -> str:
    """Backward-compatible string wrapper over `execute_readonly_tool_detailed`."""
    out, _ = execute_readonly_tool_detailed(
        tool_name,
        arguments,
        repo_root=repo_root,
        p0_patch=p0_patch,
        clean_task=clean_task,
        allow_readonly_test=allow_readonly_test,
    )
    return out


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the final top-level JSON object from model output (tolerating code fences)."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    # Strip markdown fences if present
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.S)
    candidates = list(reversed(fenced)) + [txt]
    for cand in candidates:
        cand = cand.strip()
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Fallback: scan balanced braces from the end
    end = txt.rfind("}")
    while end != -1:
        depth = 0
        for idx in range(end, -1, -1):
            ch = txt[idx]
            if ch == "}":
                depth += 1
            elif ch == "{":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(txt[idx : end + 1])
                        if isinstance(obj, dict) and "verdict" in obj:
                            return obj
                    except Exception:
                        break
        end = txt.rfind("}", 0, end)
    return None


def _extract_diff_files(patch_text: str) -> set[str]:
    files: set[str] = set()
    for m in re.finditer(r"^(?:---|\+\+\+)\s+[ab]/(.+)$", patch_text or "", flags=re.M):
        p = m.group(1).strip()
        if p and p != "/dev/null":
            files.add(p)
    return files


def parse_and_validate_verdict(
    raw_text: str,
    *,
    repo_root: Path | None = None,
    p0_patch: str = "",
    require_repro_failure: bool = False,
    require_custom_repro: bool = False,
    require_non_test_source_file: bool = False,
    adversarial_test_first: bool = False,
    test_executions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Parse and strictly enforce the Track B 3-verdict structured JSON contract:
      - ACCEPT(confidence in {high, medium}, summary)
      - ABSTAIN(reason)
      - DEFECT(findings: non-empty list where each item has non-empty file, lines,
        failure_condition, and repro_or_test)
    Any malformed output, DEFECT missing required fields, or (when enabled) DEFECT lacking
    an observed non-zero `run_readonly_test` failure is automatically downgraded to ABSTAIN.
    """
    obj = _extract_json_object(raw_text)
    if not obj or not isinstance(obj.get("verdict"), str):
        return {
            "verdict": "ABSTAIN",
            "raw_verdict": None,
            "downgraded_from_defect": False,
            "reason": "malformed_or_missing_json_verdict",
            "findings": [],
            "citation_valid": False,
        }

    v = obj["verdict"].strip().upper()
    if v == "ACCEPT":
        conf = str(obj.get("confidence") or "medium").strip().lower()
        if conf not in ("high", "medium"):
            conf = "medium"
        summary = str(obj.get("summary") or "").strip()
        if not summary:
            return {
                "verdict": "ABSTAIN",
                "raw_verdict": "ACCEPT",
                "downgraded_from_defect": False,
                "reason": "accept_missing_summary",
                "findings": [],
                "citation_valid": False,
            }
        # Under adversarial_test_first, never allow high-confidence ACCEPT when zero readonly tests ran
        if adversarial_test_first and conf == "high" and len(test_executions or []) == 0:
            conf = "medium"
        return {
            "verdict": "ACCEPT",
            "raw_verdict": "ACCEPT",
            "confidence": conf,
            "summary": summary,
            "downgraded_from_defect": False,
            "findings": [],
            "citation_valid": True,
        }

    if v == "ABSTAIN":
        reason = str(obj.get("reason") or "reviewer_abstained").strip()
        return {
            "verdict": "ABSTAIN",
            "raw_verdict": "ABSTAIN",
            "reason": reason,
            "downgraded_from_defect": False,
            "findings": [],
            "citation_valid": True,
        }

    if v == "DEFECT":
        raw_findings = obj.get("findings")
        if not isinstance(raw_findings, list) or not raw_findings:
            return {
                "verdict": "ABSTAIN",
                "raw_verdict": "DEFECT",
                "downgraded_from_defect": True,
                "reason": "defect_missing_findings_list",
                "findings": [],
                "citation_valid": False,
            }
        diff_files = _extract_diff_files(p0_patch)
        valid_findings: list[dict[str, str]] = []
        all_files_exist = True
        rejected_test_only_citations = 0
        for item in raw_findings:
            if not isinstance(item, dict):
                continue
            fpath = str(item.get("file") or "").strip().lstrip("./")
            lines = str(item.get("lines") or "").strip()
            cond = str(item.get("failure_condition") or "").strip()
            repro = str(item.get("repro_or_test") or "").strip()
            if not (fpath and lines and cond and repro):
                continue
            # Reject findings citing unmodified test files (source-only P0 does not include test_patch)
            if require_non_test_source_file and t2._is_tracked_test_file(fpath) and (fpath not in diff_files):
                rejected_test_only_citations += 1
                continue
            # Check file existence in repo_root or diff
            file_ok = (fpath in diff_files) or (repo_root is not None and (_safe_resolve_under(repo_root, fpath) is not None and _safe_resolve_under(repo_root, fpath).is_file()))
            if repo_root is not None and not file_ok:
                all_files_exist = False
                continue
            valid_findings.append({
                "file": fpath,
                "lines": lines,
                "failure_condition": cond,
                "repro_or_test": repro,
            })

        if not valid_findings:
            reason = (
                "defect_cited_unmodified_test_file_only"
                if rejected_test_only_citations > 0 and all_files_exist
                else "defect_findings_incomplete_or_invalid_file_citation"
            )
            return {
                "verdict": "ABSTAIN",
                "raw_verdict": "DEFECT",
                "downgraded_from_defect": True,
                "reason": reason,
                "findings": [],
                "citation_valid": False,
                "repro_verified": False,
            }

        execs = list(test_executions or [])
        if require_custom_repro:
            repro_ok = any(
                bool(e.get("valid_repro_failure")) and (not bool(e.get("is_existing_suite")))
                for e in execs
            )
        else:
            repro_ok = any(bool(e.get("valid_repro_failure")) for e in execs)

        if require_repro_failure and not repro_ok:
            return {
                "verdict": "ABSTAIN",
                "raw_verdict": "DEFECT",
                "downgraded_from_defect": True,
                "reason": (
                    "defect_not_backed_by_failing_custom_repro"
                    if require_custom_repro
                    else "defect_not_backed_by_failing_readonly_test"
                ),
                "findings": [],
                "citation_valid": all_files_exist,
                "repro_verified": False,
            }

        return {
            "verdict": "DEFECT",
            "raw_verdict": "DEFECT",
            "downgraded_from_defect": False,
            "findings": valid_findings,
            "citation_valid": all_files_exist,
            "repro_verified": bool(repro_ok) if require_repro_failure else None,
        }

    return {
        "verdict": "ABSTAIN",
        "raw_verdict": v,
        "downgraded_from_defect": False,
        "reason": f"unknown_verdict:{v}",
        "findings": [],
        "citation_valid": False,
    }


def is_approved_reviewer_route(
    base_url: str,
    model: str,
    *,
    settings: dict[str, Any] | None = None,
) -> bool:
    """Strictly verify approved local BAKI endpoint (`127.0.0.1`/`localhost` on `:8091`) and model."""
    if not (base_url or "").strip():
        return False
    cfg = dict(REVIEWER_SETTINGS)
    if settings:
        cfg.update(settings)
    return bool(BAKI_PLUGIN._is_inkling_route(model, base_url, settings=cfg))


def apply_reviewer_middleware(
    payload: dict[str, Any],
    *,
    base_url: str,
    model: str,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply `baki-inkling-budget` middleware strictly in read-only reviewer mode (`coding_step_nudge_mode='off'`)."""
    cfg = dict(REVIEWER_SETTINGS)
    if settings:
        cfg.update(settings)
    # Hard-lock mandatory Track B reviewer overrides
    cfg["coding_step_nudge_mode"] = "off"
    cfg["coding_step_nudge_enabled"] = False
    cfg["auto_escalate_coding_effort"] = False

    if not is_approved_reviewer_route(base_url, model, settings=cfg):
        raise ValueError(f"Unapproved reviewer route: base_url={base_url!r} model={model!r}")

    out_payload = json.loads(json.dumps(payload))
    res = BAKI_PLUGIN.apply_inkling_budget_policy(
        out_payload,
        model=model,
        base_url=base_url,
        api_mode="chat_completions",
        settings=cfg,
    )
    if isinstance(res, dict) and isinstance(res.get("request"), dict):
        return res["request"]
    return out_payload


def _chat_completion_http(base_url: str, payload: dict[str, Any], *, api_key: str = "local", timeout_s: int = 300) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    wire_payload = dict(payload)
    extra = wire_payload.pop("extra_body", None)
    if isinstance(extra, dict):
        for k, v in extra.items():
            wire_payload.setdefault(k, v)
    req = urllib.request.Request(
        url,
        data=json.dumps(wire_payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def review_patch_with_baki(
    clean_task: dict[str, Any],
    *,
    base_url: str = APPROVED_REVIEWER_ENDPOINT,
    model: str = APPROVED_REVIEWER_MODEL,
    max_steps: int = 16,
    reasoning_effort: str = "medium",
    allow_readonly_test: bool = False,
    require_repro_failure: bool = False,
    require_custom_repro: bool = False,
    require_non_test_source_file: bool = False,
    adversarial_test_first: bool = False,
    seed: int = 42,
    gpu_guard: Any | None = None,
) -> dict[str, Any]:
    """Run blinded read-only BAKI review on a single sanitized task + frozen P0 patch."""
    if not is_approved_reviewer_route(base_url, model):
        raise ValueError(f"Unapproved BAKI reviewer endpoint/model: {base_url} / {model}")

    eff_allow_test = bool(allow_readonly_test or require_repro_failure or require_custom_repro or adversarial_test_first)
    eff_req_repro = bool(require_repro_failure or require_custom_repro or adversarial_test_first)
    eff_non_test_src = bool(require_non_test_source_file or eff_req_repro)

    SANDBOX_PARENT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"baki_rev_{clean_task['instance_id']}_", dir=str(SANDBOX_PARENT)))
    t0 = time.monotonic()
    total_energy_j = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    tool_calls_used = 0
    readonly_violations_blocked = 0
    nudge_detected = False
    test_executions: list[dict[str, Any]] = []

    try:
        t9._export_task_sandbox(clean_task, td)
        tools = build_readonly_tool_schemas(allow_readonly_test=eff_allow_test)
        p0 = clean_task["p0_patch"]
        if adversarial_test_first:
            extra_test_guidance = (
                " You have `run_readonly_test` enabled in ADVERSARIAL TEST-FIRST MODE with an EXECUTION-BACKED DEFECT GATE. "
                "Do NOT accept P0 after checking only the single happy-path example in the Problem Statement! "
                "Before concluding ACCEPT, actively try to BREAK P0 by running at least 2 distinct inline `python -c ...` "
                "adversarial checks via `run_readonly_test` targeting: "
                "(1) boundary/degenerate inputs (0, None, empty dict/list, negative/composite numbers, multi-variable/nested inputs, exact return types & side effects like env=None vs env={}), "
                "(2) guard ordering and control-flow reachability (could an earlier `if`/check reject or short-circuit valid input BEFORE P0's new branch runs?), and "
                "(3) sibling methods/callers or unrelated existing tests in the same module that P0 might regress. "
                "Remember: P0 is source-only, so ignore old pre-fix tests asserting the outdated buggy behavior; "
                "emit DEFECT only when backed by an observed failing (`EXIT != 0`) custom inline `python -c ...` assertion "
                "citing a non-test source file."
            )
        elif eff_req_repro:
            extra_test_guidance = (
                " You have `run_readonly_test` enabled with an EXECUTION-BACKED DEFECT GATE: "
                "write and run a minimal inline `python -c ...` assertion against the disposable `base_commit + P0` "
                "sandbox to test both the exact bug scenario from the Problem Statement and boundary edge cases. "
                "Do NOT flag DEFECT solely because an old pre-fix test in `base_commit` asserts the outdated buggy behavior; "
                "a DEFECT verdict MUST cite a non-test source file and be backed by an actual failing (`EXIT != 0`) "
                "`run_readonly_test` reproduction proving P0 fails a Problem Statement requirement or breaks unrelated behavior."
            )
        elif eff_allow_test:
            extra_test_guidance = (
                " You have `run_readonly_test` enabled: write a minimal inline `python -c ...` reproduction "
                "or run an existing relevant test against the disposable `base_commit + P0` sandbox to verify "
                "edge cases and confirm whether P0 actually fixes the reported bug before deciding ACCEPT vs DEFECT."
            )
        else:
            extra_test_guidance = ""
        user_msg = (
            f"Repository: {clean_task['repo']} (base_commit: {clean_task['base_commit']})\n\n"
            f"Problem Statement:\n{clean_task['problem_statement']}\n\n"
            f"Proposed Candidate Patch (P0):\n```diff\n{p0[:16000] if p0.strip() else '(empty patch)'}\n```\n\n"
            "Inspect the relevant source files in the repository using your read-only tools, verify whether P0 "
            f"correctly and completely fixes the issue without regressions,{extra_test_guidance} and return ONLY the strict JSON verdict."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": REVIEWER_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        final_content = ""
        for step in range(1, max_steps + 1):
            s0 = gpu_guard.wait_if_hot() if gpu_guard is not None else None

            raw_payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "tools": tools,
                "temperature": 0.6,
                "top_p": 0.95,
                "seed": seed + step,
                "max_tokens": 2048,
                "reasoning_effort": reasoning_effort,
            }
            if step == max_steps:
                # Force final structured verdict on last step with generous output headroom (no tool calls)
                raw_payload.pop("tools", None)
                raw_payload["max_tokens"] = 4096
                messages.append({
                    "role": "user",
                    "content": (
                        "Step limit reached. Output ONLY a single raw JSON object (no markdown fences or commentary) "
                        "matching ACCEPT, ABSTAIN, or DEFECT now."
                    ),
                })
                raw_payload["messages"] = messages

            mw_payload = apply_reviewer_middleware(raw_payload, base_url=base_url, model=model)
            # Independently verify middleware NEVER injected any edit nudge or step footer
            for m in mw_payload.get("messages", []):
                mc = str(m.get("content") or "").lower()
                if (
                    ("[step " in mc and "remaining:" in mc)
                    or "have not edited any file" in mc
                    or "apply your best minimal fix" in mc
                ):
                    nudge_detected = True

            s_t0 = time.monotonic()
            p0_w = s0.get("power_w") if isinstance(s0, dict) else None
            resp = _chat_completion_http(base_url, mw_payload, timeout_s=300)
            s_dt = time.monotonic() - s_t0
            s1 = gpu_guard.snap() if gpu_guard is not None else None
            p1_w = s1.get("power_w") if isinstance(s1, dict) else None
            if p0_w is not None and p1_w is not None:
                total_energy_j += 0.5 * (p0_w + p1_w) * s_dt
            elif p0_w is not None:
                total_energy_j += p0_w * s_dt
            elif p1_w is not None:
                total_energy_j += p1_w * s_dt

            usage = resp.get("usage") or {}
            total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
            total_completion_tokens += int(usage.get("completion_tokens") or 0)

            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "")
            tcalls = msg.get("tool_calls") or []

            assistant_entry: dict[str, Any] = {"role": "assistant", "content": content}
            if tcalls:
                assistant_entry["tool_calls"] = tcalls
            messages.append(assistant_entry)

            if not tcalls or step == max_steps:
                final_content = content
                break

            for tc in tcalls:
                tool_calls_used += 1
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    targs = {}
                if tname not in READONLY_TOOL_NAMES:
                    readonly_violations_blocked += 1
                tout, tmeta = execute_readonly_tool_detailed(
                    tname,
                    targs,
                    repo_root=td,
                    p0_patch=p0,
                    clean_task=clean_task,
                    allow_readonly_test=eff_allow_test,
                )
                if tmeta is not None:
                    test_executions.append(tmeta)
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or f"call_{step}_{tool_calls_used}"),
                    "content": tout,
                })

        parsed = parse_and_validate_verdict(
            final_content,
            repo_root=td,
            p0_patch=p0,
            require_repro_failure=eff_req_repro,
            require_custom_repro=require_custom_repro,
            require_non_test_source_file=eff_non_test_src,
            adversarial_test_first=adversarial_test_first,
            test_executions=test_executions,
        )
        elapsed_s = time.monotonic() - t0
        return {
            "instance_id": clean_task["instance_id"],
            "p0_sha256": clean_task["p0_sha256"],
            "verdict": parsed["verdict"],
            "raw_verdict": parsed.get("raw_verdict"),
            "confidence": parsed.get("confidence"),
            "summary": parsed.get("summary"),
            "reason": parsed.get("reason"),
            "findings": parsed.get("findings", []),
            "downgraded_from_defect": bool(parsed.get("downgraded_from_defect")),
            "citation_valid": bool(parsed.get("citation_valid")),
            "repro_verified": parsed.get("repro_verified"),
            "readonly_test_runs": len(test_executions),
            "readonly_test_valid_failures": sum(1 for e in test_executions if e.get("valid_repro_failure")),
            "readonly_test_custom_failures": sum(
                1 for e in test_executions if e.get("valid_repro_failure") and (not e.get("is_existing_suite"))
            ),
            "steps_used": step,
            "tool_calls_used": tool_calls_used,
            "readonly_violations_blocked": readonly_violations_blocked,
            "nudge_detected": nudge_detected,
            "wall_s": round(elapsed_s, 3),
            "energy_j": round(total_energy_j, 3),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)


def wilson_95_ci(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs (b=repaired, c=regressed)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 3)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 3)


def compute_trackb_scorecard(
    records: list[dict[str, Any]],
    *,
    gpu_guard_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compute complete Track B paired decision-gate metrics from post-freeze graded records.
    Each record must have:
      - instance_id, p0_resolved (bool), pfinal_resolved (bool),
      - verdict (ACCEPT|ABSTAIN|DEFECT), confidence (optional),
      - downgraded_from_defect (bool), citation_valid (bool),
      - wall_s (float), energy_j (float), nudge_detected (bool), readonly_violations_blocked (int).
    """
    n = len(records)
    both_pass = sum(1 for r in records if r["p0_resolved"] and r["pfinal_resolved"])
    repaired = sum(1 for r in records if (not r["p0_resolved"]) and r["pfinal_resolved"])
    regressed = sum(1 for r in records if r["p0_resolved"] and (not r["pfinal_resolved"]))
    both_fail = sum(1 for r in records if (not r["p0_resolved"]) and (not r["pfinal_resolved"]))
    net_repairs = repaired - regressed

    p0_pass = both_pass + regressed
    pfinal_pass = both_pass + repaired

    clean_p0 = [r for r in records if r["p0_resolved"]]
    failing_p0 = [r for r in records if not r["p0_resolved"]]

    false_alarms = sum(1 for r in clean_p0 if r["verdict"] == "DEFECT")
    true_defect_catches = sum(1 for r in failing_p0 if r["verdict"] == "DEFECT")
    severe_misses = sum(
        1 for r in failing_p0
        if r["verdict"] == "ACCEPT" and str(r.get("confidence") or "").lower() == "high"
    )
    abstentions = sum(1 for r in records if r["verdict"] == "ABSTAIN")
    downgrades = sum(1 for r in records if r.get("downgraded_from_defect"))
    defect_total = sum(1 for r in records if r["verdict"] == "DEFECT")
    defect_valid_citations = sum(1 for r in records if r["verdict"] == "DEFECT" and r.get("citation_valid"))

    latencies = [float(r.get("wall_s") or 0.0) for r in records]
    total_j = sum(float(r.get("energy_j") or 0.0) for r in records)
    j_per_net_fix = round(total_j / net_repairs, 2) if net_repairs > 0 else None

    guard_ok = True
    if gpu_guard_summary:
        min_vram = gpu_guard_summary.get("min_vram_free_mib")
        peak_junc = gpu_guard_summary.get("peak_junction_c")
        if min_vram is not None and float(min_vram) < 1900.0:
            guard_ok = False
        if peak_junc is not None and float(peak_junc) >= 89.0:
            guard_ok = False

    nudge_count = sum(1 for r in records if r.get("nudge_detected"))
    promote = bool(net_repairs > 0 and regressed == 0 and guard_ok and nudge_count == 0)

    return {
        "n": n,
        "verdict": "PROMOTE_DISIRI_PLUS_BAKI_REVIEWER" if promote else "KEEP_DISIRI_ONLY_CONTROL",
        "control_p0": {
            "resolved": p0_pass,
            "total": n,
            "rate_pct": round(100.0 * p0_pass / n, 2) if n else 0.0,
            "wilson_95_ci_pct": wilson_95_ci(p0_pass, n),
        },
        "treatment_pfinal": {
            "resolved": pfinal_pass,
            "total": n,
            "rate_pct": round(100.0 * pfinal_pass / n, 2) if n else 0.0,
            "wilson_95_ci_pct": wilson_95_ci(pfinal_pass, n),
        },
        "paired_outcomes": {
            "both_pass": both_pass,
            "repaired": repaired,
            "regressed": regressed,
            "both_fail": both_fail,
            "net_verified_repairs": net_repairs,
            "mcnemar_exact_p": exact_mcnemar_p(repaired, regressed),
        },
        "reviewer_precision_and_safety": {
            "clean_p0_count": len(clean_p0),
            "false_alarms_on_clean_p0": false_alarms,
            "false_alarm_rate_pct": round(100.0 * false_alarms / len(clean_p0), 2) if clean_p0 else 0.0,
            "failing_p0_count": len(failing_p0),
            "true_defect_catches_on_failing_p0": true_defect_catches,
            "defect_catch_rate_pct": round(100.0 * true_defect_catches / len(failing_p0), 2) if failing_p0 else 0.0,
            "severe_misses_high_conf_accept_on_fail": severe_misses,
            "abstentions": abstentions,
            "abstention_rate_pct": round(100.0 * abstentions / n, 2) if n else 0.0,
            "defect_auto_downgrades_to_abstain": downgrades,
            "defect_verdicts_total": defect_total,
            "defect_citation_validity_rate_pct": round(100.0 * defect_valid_citations / defect_total, 2) if defect_total else 100.0,
            "edit_nudges_injected": nudge_count,
            "readonly_tool_violations_blocked": sum(int(r.get("readonly_violations_blocked") or 0) for r in records),
        },
        "latency_and_energy": {
            "review_p50_wall_s": percentile(latencies, 50.0),
            "review_p95_wall_s": percentile(latencies, 95.0),
            "total_review_energy_j": round(total_j, 2),
            "total_review_energy_kj": round(total_j / 1000.0, 4),
            "mean_energy_j_per_review": round(total_j / n, 2) if n else 0.0,
            "incremental_j_per_net_repair": j_per_net_fix,
        },
        "gpu_guard_summary": gpu_guard_summary,
        "gate_checks": {
            "positive_net_repairs": net_repairs > 0,
            "zero_regressions": regressed == 0,
            "gpu_budgets_ok": guard_ok,
            "zero_edit_nudges": nudge_count == 0,
        },
    }


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    tasks = list(data if isinstance(data, list) else data["tasks"])
    for t in tasks:
        spec = b25.REPO_MAP.get(str(t.get("repo") or ""))
        if spec:
            t.setdefault("mirror_path", spec["mirror_path"])
            t.setdefault("venv_path", spec["venv_path"])
            t.setdefault("repo_key", spec["repo_key"])
    return tasks


def _load_frozen_patches(path: Path) -> dict[str, str]:
    patches: dict[str, str] = {}
    if path.suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            for k, v in obj.items():
                patches[str(k)] = str(v if isinstance(v, str) else v.get("model_patch", v.get("patch", "")))
            return patches
        for item in obj:
            patches[str(item["instance_id"])] = str(item.get("model_patch", item.get("patch", "")))
        return patches
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        patches[str(rec["instance_id"])] = str(rec.get("model_patch", rec.get("patch", "")))
    return patches


def _request_disiri_revision(
    clean_task: dict[str, Any],
    findings: list[dict[str, str]],
    *,
    reviser_url: str,
    reviser_model: str,
    reviser_api_key: str,
) -> str:
    """Bounded <= 1 reviser pass receiving ONLY problem_statement, P0, and validated BAKI findings."""
    prompt = (
        f"Repository: {clean_task['repo']} (base_commit: {clean_task['base_commit']})\n\n"
        f"Problem Statement:\n{clean_task['problem_statement']}\n\n"
        f"Your Previous Patch (P0):\n```diff\n{clean_task['p0_patch']}\n```\n\n"
        f"Independent Read-Only Code Review Findings:\n{json.dumps(findings, indent=2)}\n\n"
        "If the findings identify a genuine bug, output ONLY a clean unified diff (P1) fixing it. "
        "If you disagree with the findings, output `KEEP_P0`."
    )
    payload = {
        "model": reviser_model,
        "messages": [
            {"role": "system", "content": "You are an expert software engineer revising a patch based on verified code review findings."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 4096,
    }
    resp = _chat_completion_http(reviser_url, payload, api_key=reviser_api_key, timeout_s=300)
    txt = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    if "KEEP_P0" in txt:
        return clean_task["p0_patch"]
    m = re.search(r"```(?:diff|patch)?\s*(diff --git.*?|--- a/.*?)\s*```", txt, flags=re.S)
    if m:
        return m.group(1).strip() + "\n"
    if txt.startswith("diff --git") or txt.startswith("--- a/"):
        return txt + "\n"
    return clean_task["p0_patch"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Track B Blinded DISIRI + BAKI Read-Only Reviewer Trial")
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--frozen-p0", required=True, type=Path, help="Frozen P0 patches (.jsonl or .json)")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--mode", choices=("full", "review-only"), default="full")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on number of tasks (for calibration smoke)")
    ap.add_argument("--baki-url", default=APPROVED_REVIEWER_ENDPOINT)
    ap.add_argument("--baki-model", default=APPROVED_REVIEWER_MODEL)
    ap.add_argument("--max-steps", type=int, default=16)
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--allow-readonly-test", action="store_true")
    ap.add_argument("--require-repro-failure", action="store_true", help="Auto-downgrade DEFECT unless backed by a failing run_readonly_test and non-test source citation")
    ap.add_argument("--require-custom-repro", action="store_true", help="Require a failing inline/custom python -c repro (not solely an existing base_commit pytest suite) to emit DEFECT")
    ap.add_argument("--adversarial-test-first", action="store_true", help="Adversarial test-first review mode: actively probe edge cases/guard order before ACCEPT and cap untested ACCEPT confidence to medium")
    ap.add_argument("--reviser-url", default="", help="Optional DISIRI OpenAI-compatible reviser endpoint")
    ap.add_argument("--reviser-model", default="")
    ap.add_argument("--reviser-api-key-env", default="DISIRI_API_KEY")
    ap.add_argument("--frozen-p1", type=Path, default=None, help="Optional pre-generated P1 patches for offline replay")
    ap.add_argument("--skip-gpu-guard", action="store_true", help="For offline mock tests only")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = _load_manifest(args.manifest)
    p0_map = _load_frozen_patches(args.frozen_p0)
    p1_replay_map = _load_frozen_patches(args.frozen_p1) if args.frozen_p1 else {}

    selected_tasks = [t for t in tasks if t["instance_id"] in p0_map]
    if args.limit > 0:
        selected_tasks = selected_tasks[: args.limit]
    if not selected_tasks:
        raise RuntimeError("No overlapping tasks between --manifest and --frozen-p0")

    gpu_guard = None
    if not args.skip_gpu_guard:
        gpu_guard = t2.SyncGpuGuard(
            expected_pci_slot="0000:03:00.0",
            min_vram_free_mib=1900.0,
            junction_pause_c=89.0,
            junction_abort_c=98.0,
            mem_pause_c=92.0,
        )

    # Phase 1: Blinded BAKI review (zero gold/grader fields in memory for reviewer!)
    reviews: list[dict[str, Any]] = []
    pfinal_map: dict[str, str] = {}
    reviser_api_key = os.environ.get(args.reviser_api_key_env, "local")

    for idx, task in enumerate(selected_tasks, 1):
        iid = task["instance_id"]
        p0 = p0_map[iid]
        clean_task = sanitize_task_for_review(task, p0)
        rev = review_patch_with_baki(
            clean_task,
            base_url=args.baki_url,
            model=args.baki_model,
            max_steps=args.max_steps,
            reasoning_effort=args.reasoning_effort,
            allow_readonly_test=args.allow_readonly_test,
            require_repro_failure=args.require_repro_failure,
            require_custom_repro=args.require_custom_repro,
            adversarial_test_first=args.adversarial_test_first,
            gpu_guard=gpu_guard,
        )
        # Phase 2: Bounded <= 1 revision ONLY on validated DEFECT
        p_final = p0
        revised = False
        if args.mode == "full" and rev["verdict"] == "DEFECT":
            if iid in p1_replay_map:
                p_final = p1_replay_map[iid]
                revised = (p_final != p0)
            elif args.reviser_url and args.reviser_model:
                p_final = _request_disiri_revision(
                    clean_task,
                    rev["findings"],
                    reviser_url=args.reviser_url,
                    reviser_model=args.reviser_model,
                    reviser_api_key=reviser_api_key,
                )
                revised = (p_final != p0)
        rev["revised"] = revised
        rev["pfinal_sha256"] = hashlib.sha256(p_final.encode("utf-8")).hexdigest()
        reviews.append(rev)
        pfinal_map[iid] = p_final
        print(
            f"[{idx:2d}/{len(selected_tasks)}] {iid}: verdict={rev['verdict']} "
            f"(raw={rev['raw_verdict']} dg={rev['downgraded_from_defect']}) "
            f"steps={rev['steps_used']} wall={rev['wall_s']}s E={rev['energy_j']}J",
            flush=True,
        )

    # Freeze reviews & P_final BEFORE any grading!
    (args.out_dir / "frozen_reviews.json").write_text(json.dumps(reviews, indent=2) + "\n", encoding="utf-8")

    # Phase 3: Independent post-freeze strict grading (SKIP != PASS)
    graded_records: list[dict[str, Any]] = []
    for task, rev in zip(selected_tasks, reviews):
        iid = task["instance_id"]
        g0 = b25.grade_task_strict(task, p0_map[iid])
        if pfinal_map[iid] == p0_map[iid]:
            gf = dict(g0)
        else:
            gf = b25.grade_task_strict(task, pfinal_map[iid])
        rec = dict(rev)
        rec["p0_resolved"] = bool(g0["resolved"])
        rec["pfinal_resolved"] = bool(gf["resolved"])
        graded_records.append(rec)

    guard_sum = gpu_guard.summary() if gpu_guard is not None and hasattr(gpu_guard, "summary") else None
    scorecard = compute_trackb_scorecard(graded_records, gpu_guard_summary=guard_sum)
    scorecard["mode"] = args.mode
    scorecard["manifest"] = str(args.manifest.name)
    scorecard["per_task"] = [
        {
            "instance_id": r["instance_id"],
            "p0_resolved": r["p0_resolved"],
            "pfinal_resolved": r["pfinal_resolved"],
            "verdict": r["verdict"],
            "raw_verdict": r["raw_verdict"],
            "confidence": r["confidence"],
            "downgraded_from_defect": r["downgraded_from_defect"],
            "citation_valid": r["citation_valid"],
            "revised": r["revised"],
            "wall_s": r["wall_s"],
            "energy_j": r["energy_j"],
            "steps_used": r["steps_used"],
        }
        for r in graded_records
    ]

    out_summary = args.out_dir / "trackb_reviewer_summary.json"
    out_summary.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in scorecard.items() if k != "per_task"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
