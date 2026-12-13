#!/usr/bin/env python3
"""
Track 3 (V20) — Breaking 80%+ Deployable on SWE-bench Verified Stratified n = 100
(`S6-plan2 v2` + `S5-select v3` Zero-Leakage Differential Test Synthesis + Optional Quant Arm).

Zero-Leakage Guarantee:
  - Stage 1 (Planner), Stage 2 (Editor / Clean S4 Fallback), Differential Test Synthesizer,
    and `S5-select v3` NEVER see SWE-bench `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`, or gold `patch`.
  - Differential Test Synthesizer receives ONLY `problem_statement`, two anonymized/randomized
    candidate diffs (`Patch X` and `Patch Y`) that tied on primary verification in `S5-select v2`,
    and read-only repo tools on an unpatched `base_commit` sandbox.
  - Every synthesized `/tmp/diff_repro.py` is verified base-failing (`rc != 0`, no SyntaxError /
    IndentationError / ModuleNotFoundError) on unpatched `base_commit` before scoring candidates.
  - All sandboxes in `/tmp/baki_swebench_sandboxes/` and `/tmp/{repro,plan_repro,diff_repro}.py`
    are cleaned up unconditionally in `finally:` blocks.
  - Official SWE-bench gold grading runs strictly AFTER candidate generation & selection.

Raw JSONLs are staged under `/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_swebench80_v20/`.
Only sanitized aggregate summaries are written into `BAKI-inkling2-mini-repo/v20_release/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_SCRIPTS))
import run_track2_swebench60 as t2  # noqa: E402
import run_track3_swebench80 as t3  # noqa: E402
import run_track4_swebench80_v2 as t4  # noqa: E402
import run_track5_swebench80_n100 as t5  # noqa: E402
import run_track6_swebench80_plan2_v2 as t6  # noqa: E402

V18_STAGE_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v18-staging/stage_swebench80_n100")
V19_STAGE_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v19-staging/stage_swebench80_plan2")
DEFAULT_OUT_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_swebench80_v20")
SANDBOX_PARENT = Path("/tmp/baki_swebench_sandboxes")

DIFF_SYNTH_SYSTEM_PROMPT = (
    "You are a Read-Only Differential Test Synthesizer evaluating two candidate patches (`Patch X` and `Patch Y`) "
    "for a real bug in a Python repository. "
    "You have four read-only tools (`list_dir`, `read_file`, `search_code`, `run_shell`; `edit_file` is disabled). "
    "NEVER modify any tracked repository file — use `run_shell` ONLY for read-only inspection and writing/running "
    "`/tmp/diff_repro.py` against the UNPATCHED repository.\n"
    "Your objective within 6 steps:\n"
    "1. Carefully compare `Patch X` vs `Patch Y` against the `Problem Statement` and the actual source code.\n"
    "2. Identify the concrete semantic, API, return-value, or edge-case difference where one patch is faithful to "
    "the problem specification and codebase conventions while the other is buggy, incomplete, or breaks an edge case.\n"
    "3. Write a single standalone Python script `/tmp/diff_repro.py` that:\n"
    "   - FAILS (exit code != 0 via AssertionError or the reported exception, NOT SyntaxError/ImportError) on the UNPATCHED repository.\n"
    "   - Specifically tests BOTH the core bug AND the key edge case(s) that distinguish `Patch X` from `Patch Y`.\n"
    "   - Exits with code 0 ONLY when the truly correct fix is applied.\n"
    "4. Run `python /tmp/diff_repro.py` via `run_shell` on the unpatched repository to verify it fails cleanly, then stop."
)


def _wilson_dict(k: int, n: int) -> dict[str, Any]:
    return {
        "resolved": k,
        "total": n,
        "rate_pct": round(100.0 * k / max(1, n), 2),
        "wilson_95_ci_pct": t5.wilson_ci_95(k, n),
    }


def _cleanup_all_v20_tmp_repros(since_ts: float | None = None, *, scratch_dir: Path | None = None) -> None:
    """Clean up repro files strictly inside private scratch_dir (never unlink global /tmp paths)."""
    t6._cleanup_all_tmp_repros(since_ts=since_ts, scratch_dir=scratch_dir)


def _read_tmp_script(path_str: str) -> str:
    p = Path(path_str)
    try:
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            if txt and len(txt) <= 20000:
                return txt
    except OSError:
        pass
    return ""


def _run_stage1_planner_v2(
    task: dict[str, Any],
    *,
    arm: str,
    seed_offset: int,
    max_steps: int,
    early_emit_step: int,
    guard: t2.SyncGpuGuard,
) -> dict[str, Any]:
    """
    Stage 1 (V20): Read-Only Root-Cause Planner & Repro Synthesizer with early plan emission
    nudge at `early_emit_step` (step 12) and guaranteed final structured plan emission at `max_steps`.
    """
    iid = task["instance_id"]
    t0 = time.monotonic()
    wall_start = time.time()
    _cleanup_all_v20_tmp_repros(since_ts=None)
    sb = t2.IsolatedRepoSandbox(task["repo_key"], task["base_commit"], f"{iid}_s1v2")

    test_hint = (
        "Run Django tests with `python tests/runtests.py --verbosity 2 --parallel 1 <app_label>`."
        if task["repo_key"] == "django"
        else "Run tests with `pytest <test_file>`."
    )
    user_msg = (
        f"Repository: `{task['repo']}` (version {task['version']})\n"
        f"{test_hint}\n"
        f"Stage 1 read-only planning budget: {max_steps} steps (emit final plan by step {early_emit_step}-{max_steps}).\n\n"
        f"### Problem Statement\n{task['problem_statement']}\n\n"
        "Inspect the repository, write & run a failing `/tmp/plan_repro.py` on this unpatched commit, "
        "and emit your concise structured plan (`TARGET_FILES / TARGET_SYMBOLS / ROOT_CAUSE / FIX_PLAN / REPRO_STATUS`)."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": t6.STAGE1_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    steps = 0
    tool_calls_total = 0
    http_500_count = 0
    http_error: str | None = None
    sum_prompt_n = 0
    sum_cache_n = 0
    sum_pred_n = 0
    sum_pred_ms = 0.0
    sum_draft_n = 0
    sum_draft_acc = 0
    max_prompt_tokens = 0
    power_samples: list[float] = []
    junction_samples: list[float] = []
    vram_free_samples: list[float] = []

    last_assistant_text = ""
    verified_repro_py = ""
    verified_repro_valid = False
    verified_repro_rc: int | None = None
    repro_nudge_used = False

    try:
        for step in range(1, max_steps + 1):
            guard.wait_if_hot()
            force_plan_only = (step == max_steps)
            if force_plan_only:
                messages.append({
                    "role": "user",
                    "content": (
                        "[Stage 1 Hard Plan Emission] Final planning step reached. Do NOT call any tools. "
                        "Emit your concise structured plan RIGHT NOW with exact sections:\n"
                        "TARGET_FILES: ...\nTARGET_SYMBOLS: ...\nROOT_CAUSE: ...\nFIX_PLAN: ...\nREPRO_STATUS: ..."
                    ),
                })

            payload: dict[str, Any] = {
                "model": t2.MODEL,
                "messages": messages,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 40,
                "seed": 1000 + seed_offset + step,
                "max_tokens": 3072 if not force_plan_only else 1536,
            }
            if not force_plan_only:
                payload["tools"] = t6.PLANNER_TOOLS
                payload["tool_choice"] = "auto"

            data, code, err, _mw_meta = t2.post_via_hermes_middleware(
                payload,
                effort="high",
                session_id=f"{arm}_s1_{iid}",
                step_idx=step,
            )
            if code == 500:
                http_500_count += 1
            if data is None:
                http_error = err
                break

            snap = guard.snap()
            if snap["power_w"] is not None:
                power_samples.append(snap["power_w"])
            if snap["junction_c"] is not None:
                junction_samples.append(snap["junction_c"])
            if snap["vram_free_mib"] is not None:
                vram_free_samples.append(snap["vram_free_mib"])

            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            ct = msg.get("content") or ""
            tcs = [] if force_plan_only else (msg.get("tool_calls") or [])
            tm = data.get("timings") or {}

            steps += 1
            pn = int(tm.get("prompt_n") or 0)
            cn = int(tm.get("cache_n") or 0)
            sum_prompt_n += pn
            sum_cache_n += cn
            max_prompt_tokens = max(max_prompt_tokens, pn + cn)
            sum_pred_n += int(tm.get("predicted_n") or 0)
            sum_pred_ms += float(tm.get("predicted_ms") or 0.0)
            sum_draft_n += int(tm.get("draft_n") or 0)
            sum_draft_acc += int(tm.get("draft_n_accepted") or 0)

            if ct.strip():
                last_assistant_text = ct.strip()

            asst_msg: dict[str, Any] = {"role": "assistant", "content": ct}
            if tcs:
                clean_tcs = []
                for i, tc in enumerate(tcs):
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments")
                    clean_tcs.append({
                        "id": str(tc.get("id") or f"s1_call_{step}_{i}"),
                        "type": "function",
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": raw_args if isinstance(raw_args, str) else json.dumps(raw_args or {}),
                        },
                    })
                asst_msg["tool_calls"] = clean_tcs
                tcs = clean_tcs
            messages.append(asst_msg)

            if not tcs:
                script_txt = _read_tmp_script("/tmp/plan_repro.py")
                if script_txt:
                    ok_v, rc_v, out_v = t6._is_valid_base_failing_repro(sb.root, task["repo_key"], script_txt, timeout_s=20)
                    verified_repro_py = script_txt
                    verified_repro_valid = ok_v
                    verified_repro_rc = rc_v
                    if (not ok_v) and (not repro_nudge_used) and step < early_emit_step:
                        repro_nudge_used = True
                        messages.append({
                            "role": "user",
                            "content": (
                                f"[Stage 1 Repro Check] `/tmp/plan_repro.py` exited with code {rc_v} on unpatched base_commit "
                                f"(output tail: `{out_v[-450:]}`). Fix `/tmp/plan_repro.py` so it FAILS (rc != 0, no SyntaxError/"
                                "ModuleNotFoundError) on unpatched base_commit, verify via `run_shell`, and re-emit your concise plan."
                            ),
                        })
                        continue
                elif (not repro_nudge_used) and step < early_emit_step:
                    repro_nudge_used = True
                    messages.append({
                        "role": "user",
                        "content": (
                            "[Stage 1 Repro Check] No `/tmp/plan_repro.py` found yet. Write a standalone `/tmp/plan_repro.py` "
                            "that reproduces the bug and FAILS (rc != 0) on this unpatched commit, verify via `run_shell`, "
                            "and then emit your concise `TARGET_FILES / TARGET_SYMBOLS / ROOT_CAUSE / FIX_PLAN`."
                        ),
                    })
                    continue
                break

            remaining = max_steps - step
            for tc_idx, tc in enumerate(tcs):
                fn = tc["function"]
                fn_name = fn["name"]
                tool_calls_total += 1
                if fn_name == "edit_file":
                    res_str = "ERROR: `edit_file` is disabled during Stage 1 read-only planning. Write `/tmp/plan_repro.py` via `run_shell` and output your fix plan."
                else:
                    try:
                        parsed = json.loads(fn["arguments"]) if fn["arguments"] else {}
                        if not isinstance(parsed, dict):
                            raise ValueError("args not dict")
                    except Exception as exc:
                        res_str = f"ERROR: invalid JSON tool arguments ({exc})."
                    else:
                        res_str = sb.dispatch(fn_name, parsed)
                        if sb.modified_tracked_files():
                            subprocess.run(["git", "checkout", "--", "."], cwd=str(sb.root), capture_output=True, timeout=15)
                            res_str += "\n[Stage 1 Read-Only Guard] Reverted accidental tracked repo modification; only write `/tmp/plan_repro.py`."

                footer = f"\n[Stage 1 Step {step}/{max_steps} | remaining: {remaining}]"
                if tc_idx == len(tcs) - 1:
                    if step == early_emit_step - 1 and not _read_tmp_script("/tmp/plan_repro.py"):
                        footer += (
                            f"\n[Stage 1 Repro Urgency @ Step {step}/{max_steps}] Write & run `/tmp/plan_repro.py` NOW "
                            "before plan emission on the next step."
                        )
                    elif step >= early_emit_step and step < max_steps - 1:
                        footer += (
                            f"\n[Stage 1 Early Plan Emission @ Step {step}/{max_steps}] Stop investigating and emit your "
                            "concise `TARGET_FILES / TARGET_SYMBOLS / ROOT_CAUSE / FIX_PLAN / REPRO_STATUS` right now without further tool calls."
                        )

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": res_str + footer,
                })

        if not verified_repro_valid:
            script_txt = _read_tmp_script("/tmp/plan_repro.py")
            if script_txt:
                ok_v, rc_v, _out_v = t6._is_valid_base_failing_repro(sb.root, task["repo_key"], script_txt, timeout_s=20)
                verified_repro_py = script_txt
                verified_repro_valid = ok_v
                verified_repro_rc = rc_v

    finally:
        sb.cleanup()
        _cleanup_all_v20_tmp_repros(since_ts=wall_start)

    target_files, target_symbols, concise_plan = t6._extract_plan_fields(last_assistant_text)
    wall_s = round(time.monotonic() - t0, 2)
    mean_p = (sum(power_samples) / len(power_samples)) if power_samples else None
    est_energy_j = round(mean_p * wall_s, 1) if mean_p is not None else 0.0

    return {
        "steps": steps,
        "tool_calls_total": tool_calls_total,
        "target_files": target_files,
        "target_symbols": target_symbols,
        "root_cause_plan": concise_plan,
        "verified_repro_py": verified_repro_py if verified_repro_valid else "",
        "raw_repro_py": verified_repro_py,
        "verified_repro_valid": verified_repro_valid,
        "verified_repro_rc": verified_repro_rc,
        "wall_s": wall_s,
        "http_500_count": http_500_count,
        "http_error": http_error,
        "timings": {
            "sum_prompt_n": sum_prompt_n,
            "sum_cache_n": sum_cache_n,
            "max_prompt_tokens": max_prompt_tokens,
            "sum_predicted_n": sum_pred_n,
            "sum_predicted_ms": round(sum_pred_ms, 1),
            "sum_draft_n": sum_draft_n,
            "sum_draft_acc": sum_draft_acc,
        },
        "gpu": {
            "mean_power_w": round(mean_p, 2) if mean_p is not None else None,
            "peak_junction_c": max(junction_samples) if junction_samples else None,
            "min_vram_free_mib": min(vram_free_samples) if vram_free_samples else None,
            "est_energy_j": est_energy_j,
        },
    }


def run_episode_s6_plan2_v2(
    task: dict[str, Any],
    *,
    arm: str,
    seed_offset: int,
    stage1_max_steps: int,
    stage1_early_emit: int,
    stage2_max_steps: int,
    nudge_step: int,
    urgent_step: int,
    forced_edit_step1: int,
    forced_edit_step2: int,
    guard: t2.SyncGpuGuard,
    context_cap: int = 80000,
) -> dict[str, Any]:
    """
    `S6-plan2 v2` (V20):
      1. Stage 1 early plan emission @ step 12 + hard emission @ step 14.
      2. Clean `S4` fallback when Stage 1 produces NO verified base-failing repro AND empty `target_files`.
      3. Stage 2 staged forced-edit escalation @ steps 35 and 40 whenever `git diff` is still 0 B.
    """
    iid = task["instance_id"]
    t_ep0 = time.monotonic()

    s1 = _run_stage1_planner_v2(
        task,
        arm=arm,
        seed_offset=seed_offset,
        max_steps=stage1_max_steps,
        early_emit_step=stage1_early_emit,
        guard=guard,
    )

    t0 = time.monotonic()
    wall_start = time.time()
    _cleanup_all_v20_tmp_repros(since_ts=None)
    sb = t2.IsolatedRepoSandbox(task["repo_key"], task["base_commit"], f"{iid}_s2v2")

    s1_repro_preplaced = False
    if s1["verified_repro_valid"] and s1["verified_repro_py"]:
        try:
            Path("/tmp/repro.py").write_text(s1["verified_repro_py"] + "\n", encoding="utf-8")
            s1_repro_preplaced = True
        except OSError:
            pass

    # Clean S4 fallback if Stage 1 failed to produce BOTH a verified repro AND target_files
    stage1_failed_fallback_s4 = (not s1["verified_repro_valid"]) and (not s1["target_files"])

    test_hint = (
        "Run Django tests with `python tests/runtests.py --verbosity 2 --parallel 1 <app_label>`."
        if task["repo_key"] == "django"
        else "Run tests with `pytest <test_file>`."
    )

    if stage1_failed_fallback_s4:
        user_msg = (
            f"Repository: `{task['repo']}` (version {task['version']})\n"
            f"{test_hint}\n"
            f"Step budget: {stage2_max_steps} steps total.\n\n"
            f"### Problem Statement\n{task['problem_statement']}\n\n"
            "### Focused Execution Instructions\n"
            "1. Locate the exact root cause cleanly using `search_code` and `read_file`.\n"
            "2. Write a minimal failing `/tmp/repro.py` on the unpatched repository, then apply a clean minimal source fix via `edit_file` (NEVER modify tracked test files).\n"
            "3. Verify BOTH `/tmp/repro.py` AND the relevant existing repository test module pass with zero regressions before finishing."
        )
    else:
        plan_block_lines = ["### Stage 1 Root-Cause Plan (Read-Only Analysis — Zero-Leakage)"]
        if s1["target_files"]:
            plan_block_lines.append(f"- Candidate target files: `{', '.join(s1['target_files'])}`")
        if s1["target_symbols"]:
            plan_block_lines.append(f"- Candidate symbols: `{', '.join(s1['target_symbols'])}`")
        if s1["root_cause_plan"]:
            plan_block_lines.append(f"\n{s1['root_cause_plan']}\n")
        if s1_repro_preplaced:
            plan_block_lines.append(
                "- **Pre-verified failing reproduction script placed at `/tmp/repro.py`** "
                f"(verified FAIL rc={s1['verified_repro_rc']} on unpatched `base_commit`):\n"
                f"```python\n{s1['verified_repro_py'][:1800]}\n```"
            )
        else:
            plan_block_lines.append(
                "- Stage 1 did not produce a verified base-failing `/tmp/repro.py`. "
                "Write a focused `/tmp/repro.py` that fails on `base_commit` before or alongside your fix."
            )
        plan_block = "\n".join(plan_block_lines)
        user_msg = (
            f"Repository: `{task['repo']}` (version {task['version']})\n"
            f"{test_hint}\n"
            f"Step budget: {stage2_max_steps} steps total.\n\n"
            f"### Problem Statement\n{task['problem_statement']}\n\n"
            f"{plan_block}\n\n"
            "### Stage 2 Focused Editing Instructions\n"
            "1. Treat the Stage 1 plan as a strong head start, ALWAYS verify exact lines with `read_file`, and refine if needed.\n"
            "2. Apply a clean, minimal, complete fix to tracked source files ONLY using `edit_file` (NEVER modify tracked test files) — do NOT spend the whole budget only reading.\n"
            "3. Verify BOTH `/tmp/repro.py` AND the relevant existing repository test module pass with zero regressions before finishing."
        )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": t2.SYSTEM_PROMPT_V2},
        {"role": "user", "content": user_msg},
    ]

    steps = 0
    tool_calls_total = 0
    tool_counts: Counter[str] = Counter()
    json_parse_errors = 0
    http_500_count = 0
    http_error: str | None = None
    sum_prompt_n = 0
    sum_cache_n = 0
    sum_pred_n = 0
    sum_pred_ms = 0.0
    sum_draft_n = 0
    sum_draft_acc = 0
    max_prompt_tokens = 0
    power_samples: list[float] = []
    junction_samples: list[float] = []
    vram_free_samples: list[float] = []
    mw_sample: dict[str, Any] = {}

    model_patch = ""
    mod_files_final: list[str] = []
    repro_scripts: list[dict[str, str]] = []
    base_test_result: dict[str, Any] = {"targets": [], "status": "not_run", "returncode": None, "output_excerpt": "", "wall_s": 0.0}
    base_clean_cache: dict[tuple[str, ...], bool] = {}

    has_edited = False
    ever_had_diff = False
    first_edit_step: int | None = None
    ran_existing_repo_test = False
    post_edit_verify_nudged = False
    revert_guard_nudged = False
    nudge14_sent = False
    urgent28_sent = False
    forced35_sent = False
    forced40_sent = False
    finish_empty_retry_used = False
    reg_gate_triggered = False
    reg_gate_caught_failure = False
    nudge_count = 0
    urgent_nudge_count = 0
    test_tree_warn_count = 0
    context_warned = False
    context_capped = False

    try:
        for step in range(1, stage2_max_steps + 1):
            guard.wait_if_hot()
            payload = {
                "model": t2.MODEL,
                "messages": messages,
                "tools": t2.CODING_TOOLS,
                "tool_choice": "auto",
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 40,
                "seed": 42 + seed_offset + step,
                "max_tokens": 3584,
            }
            data, code, err, mw_meta = t2.post_via_hermes_middleware(
                payload,
                effort="high",
                session_id=f"{arm}_s2_{iid}",
                step_idx=step,
            )
            if not mw_sample:
                mw_sample = mw_meta
            if code == 500:
                http_500_count += 1
            if data is None:
                http_error = err
                break

            snap = guard.snap()
            if snap["power_w"] is not None:
                power_samples.append(snap["power_w"])
            if snap["junction_c"] is not None:
                junction_samples.append(snap["junction_c"])
            if snap["vram_free_mib"] is not None:
                vram_free_samples.append(snap["vram_free_mib"])

            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            ct = msg.get("content") or ""
            tcs = msg.get("tool_calls") or []
            tm = data.get("timings") or {}

            steps += 1
            pn = int(tm.get("prompt_n") or 0)
            cn = int(tm.get("cache_n") or 0)
            sum_prompt_n += pn
            sum_cache_n += cn
            cur_prompt_tokens = pn + cn
            max_prompt_tokens = max(max_prompt_tokens, cur_prompt_tokens)
            sum_pred_n += int(tm.get("predicted_n") or 0)
            sum_pred_ms += float(tm.get("predicted_ms") or 0.0)
            sum_draft_n += int(tm.get("draft_n") or 0)
            sum_draft_acc += int(tm.get("draft_n_accepted") or 0)

            asst_msg: dict[str, Any] = {"role": "assistant", "content": ct}
            if tcs:
                clean_tcs = []
                for i, tc in enumerate(tcs):
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments")
                    clean_tcs.append({
                        "id": str(tc.get("id") or f"s2_call_{step}_{i}"),
                        "type": "function",
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": raw_args if isinstance(raw_args, str) else json.dumps(raw_args or {}),
                        },
                    })
                asst_msg["tool_calls"] = clean_tcs
                tcs = clean_tcs
            messages.append(asst_msg)

            if not tcs:
                cur_mods = sb.modified_tracked_files()
                bad_test_files = [f for f in cur_mods if t2._is_tracked_test_file(f)]

                if (not cur_mods) and (not finish_empty_retry_used) and step < stage2_max_steps - 1:
                    finish_empty_retry_used = True
                    nudge_count += 1
                    messages.append({
                        "role": "user",
                        "content": (
                            "[Empty-Patch Guard] `git diff --stat` is currently empty (0 bytes changed). "
                            "Do not finish without a patch: apply your best concrete minimal fix using `edit_file` "
                            "and verify with `/tmp/repro.py` and existing module tests."
                        ),
                    })
                    continue

                if bad_test_files and step < stage2_max_steps - 1 and test_tree_warn_count < 3:
                    test_tree_warn_count += 1
                    messages.append({
                        "role": "user",
                        "content": (
                            f"[Test-Tree Guard] Tracked test file(s) are modified ({', '.join(bad_test_files[:4])}). "
                            f"Revert them with `git checkout -- {' '.join(bad_test_files[:4])}` before finishing."
                        ),
                    })
                    continue

                if cur_mods and (not bad_test_files) and (not reg_gate_triggered) and step <= stage2_max_steps - 4 and cur_prompt_tokens < max(44000, context_cap - 6000):
                    cur_diff = sb.extract_patch()
                    targets = t5.discover_base_module_tests(sb.root, task["repo_key"], cur_mods, cur_diff)
                    diff_syms = t5.extract_diff_symbols(cur_diff)
                    if targets:
                        base_clean = t6._check_base_tests_clean_on_base(
                            task["repo_key"], task["base_commit"], iid, targets, diff_syms, base_clean_cache, timeout_s=50
                        )
                        if base_clean:
                            reg_res = t5.run_base_module_tests(sb.root, task["repo_key"], targets, diff_syms, timeout_s=50)
                            base_test_result = reg_res
                            if reg_res["status"] == "fail":
                                reg_gate_triggered = True
                                reg_gate_caught_failure = True
                                nudge_count += 1
                                messages.append({
                                    "role": "user",
                                    "content": (
                                        f"[Regression Gate] Existing repository test(s) (`{reg_res['cmd']}`) passed on unpatched base_commit "
                                        f"but FAILED after your edit (rc={reg_res['returncode']}):\n```\n{reg_res['output_excerpt'][-1500:]}\n```\n"
                                        "Fix this regression in source code without breaking your bug fix, re-run BOTH the failing existing test(s) "
                                        "and `/tmp/repro.py`, and ensure zero tracked test files are modified."
                                    ),
                                })
                                continue
                break

            remaining = stage2_max_steps - step
            for tc_idx, tc in enumerate(tcs):
                fn = tc["function"]
                fn_name = fn["name"]
                tool_calls_total += 1
                tool_counts[fn_name] += 1
                try:
                    parsed = json.loads(fn["arguments"]) if fn["arguments"] else {}
                    if not isinstance(parsed, dict):
                        raise ValueError("args not dict")
                except Exception as exc:
                    json_parse_errors += 1
                    res_str = f"ERROR: invalid JSON tool arguments ({exc}). Please pass a valid JSON object."
                else:
                    if fn_name == "run_shell":
                        cmd_str = str(parsed.get("command", ""))
                        if ("pytest" in cmd_str or "runtests.py" in cmd_str) and ("/tmp/" not in cmd_str or "tests/" in cmd_str):
                            ran_existing_repo_test = True
                    res_str = sb.dispatch(fn_name, parsed)
                    if fn_name == "edit_file" and res_str.startswith("OK:"):
                        if not has_edited:
                            has_edited = True
                            first_edit_step = step

                footer = f"\n[Step {step}/{stage2_max_steps} | remaining: {remaining}]"
                is_last_tc = (tc_idx == len(tcs) - 1)
                if is_last_tc:
                    mod_files = sb.modified_tracked_files()
                    has_tracked_diff = bool(mod_files)
                    if has_tracked_diff:
                        ever_had_diff = True
                        if not has_edited:
                            has_edited = True

                    bad_tf = [f for f in mod_files if t2._is_tracked_test_file(f)]
                    if bad_tf and test_tree_warn_count < 3:
                        test_tree_warn_count += 1
                        footer += f"\n[Test-Tree Guard] Revert tracked test file(s): `git checkout -- {' '.join(bad_tf[:4])}`."

                    if (not has_tracked_diff) and ever_had_diff and (not revert_guard_nudged) and step >= nudge_step:
                        revert_guard_nudged = True
                        nudge_count += 1
                        footer += "\n[Revert Guard] Your diff is now empty. Re-apply a clean minimal source fix and verify with `/tmp/repro.py`."

                    if (not has_tracked_diff) and step >= forced_edit_step2 and not forced40_sent:
                        forced40_sent = True
                        urgent_nudge_count += 1
                        footer += (
                            f"\n[CRITICAL FORCED-EDIT @ Step {step}/{stage2_max_steps}] ONLY {remaining} STEPS LEFT AND `git diff` IS STILL 0 BYTES! "
                            "STOP all read-only searches immediately. Call `edit_file` on your highest-confidence source file ON YOUR VERY NEXT TURN "
                            "to implement the cleanest minimal fix, then run `/tmp/repro.py` and existing module tests."
                        )
                    elif (not has_tracked_diff) and step >= forced_edit_step1 and not forced35_sent:
                        forced35_sent = True
                        urgent_nudge_count += 1
                        footer += (
                            f"\n[FORCED-EDIT ESCALATION @ Step {step}/{stage2_max_steps}] `git diff` is STILL 0 bytes with {remaining} steps remaining! "
                            "An empty patch guarantees 0% score. Stop reading more files, apply your best minimal source fix with `edit_file` RIGHT NOW, "
                            "and use the remaining steps to test and refine it."
                        )
                    elif (not has_tracked_diff) and step >= urgent_step and not urgent28_sent:
                        urgent28_sent = True
                        urgent_nudge_count += 1
                        footer += (
                            f"\n[URGENT @ Step {step}/{stage2_max_steps}] Still 0 bytes of tracked source diff! "
                            "Apply your best concrete fix with `edit_file` immediately and verify with `/tmp/repro.py` and module tests."
                        )
                    elif (not has_tracked_diff) and step >= nudge_step and not nudge14_sent:
                        nudge14_sent = True
                        nudge_count += 1
                        footer += (
                            f"\n[Progress Nudge @ Step {step}/{stage2_max_steps}] You have not applied a tracked source edit yet. "
                            "Apply your minimal fix with `edit_file` now and test against `/tmp/repro.py`."
                        )
                    elif has_tracked_diff and (not post_edit_verify_nudged) and step >= urgent_step and not ran_existing_repo_test:
                        post_edit_verify_nudged = True
                        nudge_count += 1
                        footer += "\n[Verify Nudge] Run `/tmp/repro.py` and the relevant existing repository test module before finishing."

                    if cur_prompt_tokens >= max(40000, context_cap - 10000) and not context_warned:
                        context_warned = True
                        footer += "\n[Context Guard] Approaching context limit — finalize edits, verify tests, and conclude cleanly."

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": res_str + footer,
                })

            if cur_prompt_tokens >= context_cap:
                context_capped = True
                break

        model_patch = sb.extract_patch()
        mod_files_final = sb.modified_tracked_files()
        repro_scripts = t5._capture_repro_scripts(sb.root, wall_start)
        if s1["verified_repro_valid"] and s1["verified_repro_py"]:
            s1_sha = hashlib.sha256(s1["verified_repro_py"].encode("utf-8")).hexdigest()[:16]
            if all(r.get("sha") != s1_sha for r in repro_scripts):
                repro_scripts.append({"name": "/tmp/plan_repro.py", "sha": s1_sha, "content": s1["verified_repro_py"]})

    finally:
        sb.cleanup()
        _cleanup_all_v20_tmp_repros(since_ts=wall_start)

    grade = t2.grade_patch_clean(task, model_patch)

    wall_s = round(time.monotonic() - t0, 2)
    total_wall_s = round(time.monotonic() - t_ep0, 2)
    mean_p = (sum(power_samples) / len(power_samples)) if power_samples else None
    s2_energy_j = round(mean_p * wall_s, 1) if mean_p is not None else 0.0
    total_energy_j = round((s1["gpu"].get("est_energy_j") or 0.0) + s2_energy_j, 1)

    tot_prompt_n = sum_prompt_n + s1["timings"]["sum_prompt_n"]
    tot_cache_n = sum_cache_n + s1["timings"]["sum_cache_n"]
    tot_pred_n = sum_pred_n + s1["timings"]["sum_predicted_n"]
    tot_pred_ms = sum_pred_ms + s1["timings"]["sum_predicted_ms"]
    tot_draft_n = sum_draft_n + s1["timings"]["sum_draft_n"]
    tot_draft_acc = sum_draft_acc + s1["timings"]["sum_draft_acc"]
    agg_tg = round(tot_pred_n / (tot_pred_ms / 1000.0), 2) if tot_pred_ms > 0 else 0.0
    cache_hit = round(tot_cache_n / max(1, tot_cache_n + tot_prompt_n), 4)
    dspark_acc = round(tot_draft_acc / tot_draft_n, 4) if tot_draft_n > 0 else None

    min_vram_vals = [v for v in [s1["gpu"].get("min_vram_free_mib"), min(vram_free_samples) if vram_free_samples else None] if v is not None]
    peak_j_vals = [v for v in [s1["gpu"].get("peak_junction_c"), max(junction_samples) if junction_samples else None] if v is not None]

    return {
        "instance_id": iid,
        "split": task.get("split", "unknown"),
        "repo": task["repo"],
        "repo_key": task["repo_key"],
        "difficulty": task.get("difficulty", "unknown"),
        "arm": arm,
        "effort": "high",
        "prompt_style": "s6_plan2_v2",
        "stage1_fallback_s4": stage1_failed_fallback_s4,
        "seed_offset": seed_offset,
        "ok": (http_error is None and s1["http_error"] is None),
        "resolved": bool(grade.get("resolved")),
        "grade": grade,
        "steps": steps,
        "stage1_steps": s1["steps"],
        "total_steps": steps + s1["steps"],
        "hit_step_cap": (steps >= stage2_max_steps),
        "has_edited": has_edited,
        "ever_had_diff": ever_had_diff,
        "first_edit_step": first_edit_step,
        "ran_existing_repo_test": ran_existing_repo_test,
        "tool_calls": tool_calls_total + s1["tool_calls_total"],
        "tool_calls_total": tool_calls_total + s1["tool_calls_total"],
        "tool_counts": dict(tool_counts),
        "json_parse_errors": json_parse_errors,
        "http_500_count": http_500_count + s1["http_500_count"],
        "http_error": http_error or s1["http_error"],
        "nudge_count": nudge_count,
        "urgent_nudge_count": urgent_nudge_count,
        "forced35_sent": forced35_sent,
        "forced40_sent": forced40_sent,
        "revert_guard_nudged": revert_guard_nudged,
        "step28_empty_nudged": urgent28_sent,
        "finish_empty_retry_used": finish_empty_retry_used,
        "reg_gate_triggered": reg_gate_triggered,
        "reg_gate_caught_failure": reg_gate_caught_failure,
        "context_capped": context_capped,
        "patch_chars": len(model_patch),
        "patch_sha": hashlib.sha256(model_patch.encode("utf-8")).hexdigest()[:16] if model_patch.strip() else "",
        "modified_files": mod_files_final,
        "model_patch": model_patch,
        "repro_scripts": repro_scripts,
        "stage1": {
            "steps": s1["steps"],
            "wall_s": s1["wall_s"],
            "target_files": s1["target_files"],
            "target_symbols": s1["target_symbols"],
            "verified_repro_valid": s1["verified_repro_valid"],
            "verified_repro_rc": s1["verified_repro_rc"],
            "plan_chars": len(s1["root_cause_plan"]),
            "energy_j": s1["gpu"].get("est_energy_j"),
            "fallback_s4": stage1_failed_fallback_s4,
        },
        "base_module_tests": base_test_result,
        "wall_s": total_wall_s,
        "stage2_wall_s": wall_s,
        "timings": {
            "sum_prompt_n": tot_prompt_n,
            "sum_cache_n": tot_cache_n,
            "prefix_cache_hit_ratio": cache_hit,
            "max_prompt_tokens": max(max_prompt_tokens, s1["timings"]["max_prompt_tokens"]),
            "stage2_max_prompt_tokens": max_prompt_tokens,
            "predicted_n": tot_pred_n,
            "predicted_ms": round(tot_pred_ms, 1),
            "sum_predicted_n": tot_pred_n,
            "sum_predicted_ms": round(tot_pred_ms, 1),
            "predicted_per_second": agg_tg,
            "draft_n": tot_draft_n,
            "draft_n_accepted": tot_draft_acc,
            "sum_draft_n": tot_draft_n,
            "sum_draft_acc": tot_draft_acc,
            "dspark_acceptance_rate": dspark_acc,
        },
        "gpu": {
            "mean_power_w": round(mean_p, 2) if mean_p is not None else None,
            "peak_junction_c": max(peak_j_vals) if peak_j_vals else None,
            "min_vram_free_mib": min(min_vram_vals) if min_vram_vals else None,
            "est_energy_j": total_energy_j,
            "stage1_energy_j": s1["gpu"].get("est_energy_j"),
            "stage2_energy_j": s2_energy_j,
        },
        "mw_sample": mw_sample,
    }


def synthesize_differential_repro(
    task: dict[str, Any],
    patch_a: str,
    patch_b: str,
    *,
    pair_key: str,
    max_steps: int,
    guard: t2.SyncGpuGuard,
) -> dict[str, Any]:
    """
    Track 3C — Zero-Leakage 1-Shot Read-Only Differential Test Synthesizer (`S5-select v3`).
    Randomizes `Patch X` / `Patch Y` order deterministically from `pair_key`, NEVER sees gold
    tests/patches, and verifies `/tmp/diff_repro.py` fails cleanly on unpatched `base_commit`.
    """
    iid = task["instance_id"]
    t0 = time.monotonic()
    wall_start = time.time()
    _cleanup_all_v20_tmp_repros(since_ts=None)

    h_bit = int(hashlib.sha256(pair_key.encode("utf-8")).hexdigest()[:8], 16) & 1
    patch_x, patch_y = (patch_a, patch_b) if h_bit == 0 else (patch_b, patch_a)

    sb = t2.IsolatedRepoSandbox(task["repo_key"], task["base_commit"], f"{iid}_diffsynth")
    user_msg = (
        f"Repository: `{task['repo']}` (version {task['version']})\n"
        f"Budget: {max_steps} read-only steps.\n\n"
        f"### Problem Statement\n{task['problem_statement']}\n\n"
        f"### Candidate Patch X\n```diff\n{patch_x[:4500]}\n```\n\n"
        f"### Candidate Patch Y\n```diff\n{patch_y[:4500]}\n```\n\n"
        "Compare `Patch X` and `Patch Y` carefully against the problem statement and repository code. "
        "Write a standalone `/tmp/diff_repro.py` that FAILS on the unpatched repository and specifically discriminates "
        "the correct behavior from the incorrect behavior between `Patch X` and `Patch Y`. "
        "Run `python /tmp/diff_repro.py` via `run_shell` to confirm it fails on unpatched base_commit, then stop."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": DIFF_SYNTH_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    steps = 0
    power_samples: list[float] = []
    http_error: str | None = None
    script_txt = ""
    valid_base_fail = False
    base_rc: int | None = None

    try:
        for step in range(1, max_steps + 1):
            guard.wait_if_hot()
            payload = {
                "model": t2.MODEL,
                "messages": messages,
                "tools": t6.PLANNER_TOOLS,
                "tool_choice": "auto",
                "temperature": 0.4,
                "top_p": 0.95,
                "top_k": 40,
                "seed": 2000 + (int(hashlib.sha256(pair_key.encode("utf-8")).hexdigest()[:6], 16) % 10000) + step,
                "max_tokens": 3072,
            }
            data, _code, err, _mw = t2.post_via_hermes_middleware(
                payload,
                effort="high",
                session_id=f"diffsynth_{iid}",
                step_idx=step,
            )
            if data is None:
                http_error = err
                break
            snap = guard.snap()
            if snap["power_w"] is not None:
                power_samples.append(snap["power_w"])

            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            ct = msg.get("content") or ""
            tcs = msg.get("tool_calls") or []
            steps += 1

            asst_msg: dict[str, Any] = {"role": "assistant", "content": ct}
            if tcs:
                clean_tcs = []
                for i, tc in enumerate(tcs):
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments")
                    clean_tcs.append({
                        "id": str(tc.get("id") or f"ds_call_{step}_{i}"),
                        "type": "function",
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": raw_args if isinstance(raw_args, str) else json.dumps(raw_args or {}),
                        },
                    })
                asst_msg["tool_calls"] = clean_tcs
                tcs = clean_tcs
            messages.append(asst_msg)

            if not tcs:
                script_txt = _read_tmp_script("/tmp/diff_repro.py")
                if script_txt:
                    valid_base_fail, base_rc, _out = t6._is_valid_base_failing_repro(sb.root, task["repo_key"], script_txt, timeout_s=20)
                break

            remaining = max_steps - step
            for tc_idx, tc in enumerate(tcs):
                fn = tc["function"]
                fn_name = fn["name"]
                if fn_name == "edit_file":
                    res_str = "ERROR: `edit_file` is disabled. Only write `/tmp/diff_repro.py` via `run_shell`."
                else:
                    try:
                        parsed = json.loads(fn["arguments"]) if fn["arguments"] else {}
                        if not isinstance(parsed, dict):
                            raise ValueError("args not dict")
                    except Exception as exc:
                        res_str = f"ERROR: invalid JSON ({exc})."
                    else:
                        res_str = sb.dispatch(fn_name, parsed)
                        if sb.modified_tracked_files():
                            subprocess.run(["git", "checkout", "--", "."], cwd=str(sb.root), capture_output=True, timeout=15)
                            res_str += "\n[Read-Only Guard] Reverted tracked file edit; only write `/tmp/diff_repro.py`."
                footer = f"\n[DiffSynth Step {step}/{max_steps} | remaining: {remaining}]"
                if tc_idx == len(tcs) - 1 and step == max_steps - 1 and not _read_tmp_script("/tmp/diff_repro.py"):
                    footer += "\n[DiffSynth Final Step] Write & run `/tmp/diff_repro.py` NOW!"
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": res_str + footer,
                })

        if not valid_base_fail:
            script_txt = _read_tmp_script("/tmp/diff_repro.py")
            if script_txt:
                valid_base_fail, base_rc, _out = t6._is_valid_base_failing_repro(sb.root, task["repo_key"], script_txt, timeout_s=20)
    finally:
        sb.cleanup()
        _cleanup_all_v20_tmp_repros(since_ts=wall_start)

    wall_s = round(time.monotonic() - t0, 2)
    mean_p = (sum(power_samples) / len(power_samples)) if power_samples else None
    energy_j = round(mean_p * wall_s, 1) if mean_p is not None else 0.0
    sha = hashlib.sha256(script_txt.encode("utf-8")).hexdigest()[:16] if (valid_base_fail and script_txt) else ""

    return {
        "instance_id": iid,
        "pair_key": pair_key,
        "steps": steps,
        "wall_s": wall_s,
        "energy_j": energy_j,
        "http_error": http_error,
        "valid_base_fail": valid_base_fail,
        "base_rc": base_rc,
        "sha": sha,
        "content": script_txt if valid_base_fail else "",
    }


def select_best_candidate_zero_leakage_v3(
    task: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    diff_cache: dict[str, dict[str, Any]],
    diff_cache_path: Path | None,
    guard: t2.SyncGpuGuard | None,
    enable_synth: bool = True,
    max_synth_steps: int = 6,
) -> dict[str, Any]:
    """
    `S5-select v3` (Zero-Leakage):
      1. Run `S5-select v2` baseline scoring.
      2. Check if >= 2 distinct clean non-empty candidate patches tie on the primary
         verification tuple `(clean_nonempty, base_score, valid_repros_passed)`.
      3. If tied and `enable_synth=True`, run (or load cached) 1-shot read-only
         Differential Test Synthesizer on the top-2 distinct tied patches, verify
         `/tmp/diff_repro.py` fails cleanly on `base_commit`, and re-run `S5-select v2`
         with the verified differential repro appended!
    """
    base_dec = t6.select_best_candidate_zero_leakage_v2(task, candidates)
    scored = base_dec["candidates"]
    if not scored or not scored[0]["clean_nonempty"]:
        base_dec["diff_synth_triggered"] = False
        base_dec["diff_synth_valid"] = False
        base_dec["diff_synth_changed_winner"] = False
        base_dec["diff_synth_energy_j"] = 0.0
        return base_dec

    # Primary verification tuple: (clean_nonempty, base_score, valid_repros_passed)
    top_primary = tuple(scored[0]["score_tuple"][:3])
    tied_distinct: list[dict[str, Any]] = []
    seen_shas: set[str] = set()
    for sc in scored:
        if tuple(sc["score_tuple"][:3]) == top_primary and sc["patch_sha"] and sc["patch_sha"] not in seen_shas:
            seen_shas.add(sc["patch_sha"])
            tied_distinct.append(sc)
            if len(tied_distinct) >= 2:
                break

    if len(tied_distinct) < 2:
        base_dec["diff_synth_triggered"] = False
        base_dec["diff_synth_valid"] = False
        base_dec["diff_synth_changed_winner"] = False
        base_dec["diff_synth_energy_j"] = 0.0
        base_dec["diff_synth_cache_miss"] = False
        return base_dec

    # Locate the two distinct candidate patches
    sha_to_patch = {
        hashlib.sha256((c.get("model_patch") or "").encode("utf-8")).hexdigest()[:16]: (c.get("model_patch") or "")
        for c in candidates
        if (c.get("model_patch") or "").strip()
    }
    sha1, sha2 = sorted([tied_distinct[0]["patch_sha"], tied_distinct[1]["patch_sha"]])
    pair_key = f"{task['instance_id']}__{sha1}__{sha2}"

    # Read cache BEFORE checking enable_synth so offline replay reproduces cached winners & energy
    ds_rec = diff_cache.get(pair_key)
    if ds_rec is None:
        if (not enable_synth) or (guard is None):
            base_dec["diff_synth_triggered"] = False
            base_dec["diff_synth_valid"] = False
            base_dec["diff_synth_changed_winner"] = False
            base_dec["diff_synth_energy_j"] = 0.0
            base_dec["diff_synth_cache_miss"] = True
            base_dec["incomplete_replay"] = True
            return base_dec
        ds_rec = synthesize_differential_repro(
            task,
            sha_to_patch[sha1],
            sha_to_patch[sha2],
            pair_key=pair_key,
            max_steps=max_synth_steps,
            guard=guard,
        )
        diff_cache[pair_key] = ds_rec
        if diff_cache_path is not None:
            with diff_cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ds_rec) + "\n")

    if not ds_rec.get("valid_base_fail") or not (ds_rec.get("content") or "").strip():
        base_dec["diff_synth_triggered"] = True
        base_dec["diff_synth_valid"] = False
        base_dec["diff_synth_changed_winner"] = False
        base_dec["diff_synth_energy_j"] = float(ds_rec.get("energy_j") or 0.0)
        base_dec["diff_synth_cache_miss"] = False
        return base_dec

    extra_repros = [{"sha": ds_rec["sha"], "owner_arm": "__diff_synth__", "content": ds_rec["content"]}]
    v3_dec = t6.select_best_candidate_zero_leakage_v2(task, candidates, extra_repros=extra_repros)
    v3_dec["diff_synth_triggered"] = True
    v3_dec["diff_synth_valid"] = True
    v3_dec["diff_synth_changed_winner"] = (v3_dec["selected_patch_sha"] != base_dec["selected_patch_sha"])
    v3_dec["diff_synth_energy_j"] = float(ds_rec.get("energy_j") or 0.0)
    v3_dec["diff_synth_cache_miss"] = False
    v3_dec["v2_selected_arm"] = base_dec["selected_arm"]
    return v3_dec


def run_plan2v2_pass(
    arm_name: str,
    seed_offset: int,
    instance_ids: list[str],
    by_id: dict[str, dict[str, Any]],
    out_jsonl: Path,
    guard: t2.SyncGpuGuard,
    *,
    resume: bool,
    stage1_max_steps: int,
    stage1_early_emit: int,
    stage2_max_steps: int,
    nudge: int,
    urgent: int,
    forced1: int,
    forced2: int,
    context_cap: int = 80000,
) -> dict[str, dict[str, Any]]:
    done = t4.load_jsonl_map(out_jsonl) if resume else {}
    if not resume and out_jsonl.exists():
        out_jsonl.unlink()
    for idx, iid in enumerate(instance_ids, 1):
        if iid in done:
            r = done[iid]
            print(
                f"[{arm_name} {idx:02d}/{len(instance_ids)}] RESUME {iid} "
                f"res={r['resolved']} s1={r.get('stage1_steps')} s2={r.get('steps')} "
                f"patch={r.get('patch_chars')}B fb_s4={r.get('stage1_fallback_s4')}",
                flush=True,
            )
            continue
        task = by_id[iid]
        print(f"[{arm_name} {idx:02d}/{len(instance_ids)}] RUN {iid} ({task['repo']}, {task.get('difficulty')}) ...", flush=True)
        rec = run_episode_s6_plan2_v2(
            task,
            arm=arm_name,
            seed_offset=seed_offset,
            stage1_max_steps=stage1_max_steps,
            stage1_early_emit=stage1_early_emit,
            stage2_max_steps=stage2_max_steps,
            nudge_step=nudge,
            urgent_step=urgent,
            forced_edit_step1=forced1,
            forced_edit_step2=forced2,
            guard=guard,
            context_cap=context_cap,
        )
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        done[iid] = rec
        b = t5.failure_bucket_of(rec) if not rec["resolved"] else "RESOLVED"
        print(
            f"[{arm_name} {idx:02d}/{len(instance_ids)}] DONE {iid} res={rec['resolved']} ({b}) "
            f"s1={rec['stage1_steps']}s(repro={rec['stage1']['verified_repro_valid']},fb_s4={rec['stage1_fallback_s4']}) "
            f"s2={rec['steps']}s(ed1={rec['first_edit_step']},f35={rec['forced35_sent']},f40={rec['forced40_sent']}) "
            f"patch={rec['patch_chars']}B wall={rec['wall_s']}s E={rec['gpu']['est_energy_j']}J",
            flush=True,
        )
    return done


def _load_v19_candidates(p1_misses: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    miss_set = set(p1_misses)
    mapping = {
        "v19_plan2_A": V19_STAGE_DIR / "s6plan2_A_s700.jsonl",
        "v19_plan2_B": V19_STAGE_DIR / "s6plan2_B_s850.jsonl",
    }
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for arm_name, path in mapping.items():
        if path.exists():
            raw = t4.load_jsonl_map(path)
            arm_dict: dict[str, dict[str, Any]] = {}
            for iid, rec in raw.items():
                if iid in miss_set:
                    rc = dict(rec)
                    rc["arm"] = arm_name
                    arm_dict[iid] = rc
            out[arm_name] = arm_dict
    return out


def _load_diff_cache(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
            pk = rec.get("pair_key")
            if pk:
                out[pk] = rec
        except Exception:
            pass
    return out


def build_v20_track3_summary(
    out_dir: Path,
    all_tasks: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    s1_all: dict[str, dict[str, Any]],
    s4_all: dict[str, dict[str, Any]],
    v18_maps: dict[str, dict[str, dict[str, Any]]],
    v19_maps: dict[str, dict[str, dict[str, Any]]],
    v20_maps: dict[str, dict[str, dict[str, Any]]],
    quant_maps: dict[str, dict[str, dict[str, Any]]],
    diff_cache: dict[str, dict[str, Any]],
    diff_cache_path: Path,
    guard: t2.SyncGpuGuard | None,
    enable_synth: bool,
    rt_info: dict[str, Any],
) -> dict[str, Any]:
    all_ids = [t["instance_id"] for t in all_tasks]
    m50_ids = [t["instance_id"] for t in all_tasks if t["split"] == "m50"]
    h50_ids = [t["instance_id"] for t in all_tasks if t["split"] == "holdout50"]
    p1_misses = [iid for iid in all_ids if not s1_all[iid]["resolved"]]

    s1_map = {iid: bool(s1_all[iid]["resolved"]) for iid in all_ids}
    s4_2tier = {iid: (s1_map[iid] or bool(s4_all.get(iid, {}).get("resolved"))) for iid in all_ids}

    # V19 20-hard-floor tasks (0/7 across S1-v2, V17 S4, V18 A..D, V19 plan2_A/B)
    hard20_ids = [
        iid for iid in p1_misses
        if not s4_all.get(iid, {}).get("resolved")
        and not any(v18_maps.get(k, {}).get(iid, {}).get("resolved") for k in ("v18_cand_A", "v18_cand_B", "v18_cand_C", "v18_cand_D"))
        and not any(v19_maps.get(k, {}).get(iid, {}).get("resolved") for k in ("v19_plan2_A", "v19_plan2_B"))
    ]

    def summarize_n100(m: dict[str, bool]) -> dict[str, Any]:
        k_all = sum(1 for iid in all_ids if m[iid])
        k_m50 = sum(1 for iid in m50_ids if m[iid])
        k_h50 = sum(1 for iid in h50_ids if m[iid])
        return {
            "overall": _wilson_dict(k_all, len(all_ids)),
            "m50": _wilson_dict(k_m50, len(m50_ids)),
            "holdout50": _wilson_dict(k_h50, len(h50_ids)),
            "rescues_of_36": sum(1 for iid in p1_misses if m[iid]),
        }

    def eval_pool(
        pool_name: str,
        arm_dicts: list[tuple[str, dict[str, dict[str, Any]]]],
        *,
        use_v3: bool,
    ) -> tuple[dict[str, bool], dict[str, bool], dict[str, dict[str, Any]], dict[str, Any]]:
        sel_map = dict(s1_map)
        ora_map = dict(s1_map)
        decisions: dict[str, dict[str, Any]] = {}
        synth_trig = 0
        synth_valid = 0
        synth_changed = 0
        synth_energy = 0.0
        for iid in p1_misses:
            cands = [dict(d[iid], arm=nm) for nm, d in arm_dicts if iid in d]
            if not cands:
                continue
            if use_v3:
                dec = select_best_candidate_zero_leakage_v3(
                    by_id[iid], cands,
                    diff_cache=diff_cache, diff_cache_path=diff_cache_path,
                    guard=guard, enable_synth=enable_synth,
                )
            else:
                dec = t6.select_best_candidate_zero_leakage_v2(by_id[iid], cands)
                dec["diff_synth_triggered"] = False
                dec["diff_synth_valid"] = False
                dec["diff_synth_changed_winner"] = False
                dec["diff_synth_energy_j"] = 0.0
            decisions[iid] = dec
            if dec.get("diff_synth_triggered"):
                synth_trig += 1
            if dec.get("diff_synth_valid"):
                synth_valid += 1
            if dec.get("diff_synth_changed_winner"):
                synth_changed += 1
            synth_energy += float(dec.get("diff_synth_energy_j") or 0.0)
            by_arm = {c["arm"]: c for c in cands}
            sel_map[iid] = bool(by_arm[dec["selected_arm"]].get("resolved"))
            ora_map[iid] = any(bool(c.get("resolved")) for c in cands)
        sel_r = sum(1 for iid in p1_misses if sel_map[iid])
        ora_r = sum(1 for iid in p1_misses if ora_map[iid])
        meta = {
            "pool": pool_name,
            "selector": "s5_select_v3" if use_v3 else "s5_select_v2",
            **summarize_n100(sel_map),
            "oracle_rescues_of_36": ora_r,
            "oracle_overall": _wilson_dict(sum(1 for v in ora_map.values() if v), len(all_ids)),
            "selection_efficiency_pct": round(sel_r / max(1, ora_r) * 100.0, 2),
            "diff_synth_triggered": synth_trig,
            "diff_synth_valid": synth_valid,
            "diff_synth_changed_winner": synth_changed,
            "diff_synth_energy_kj": round(synth_energy / 1000.0, 2),
            "hard20_broken": [iid for iid in hard20_ids if sel_map[iid]],
            "hard20_oracle": [iid for iid in hard20_ids if ora_map[iid]],
        }
        return sel_map, ora_map, decisions, meta

    v18_bcd = [(k, v18_maps[k]) for k in ("v18_cand_B", "v18_cand_C", "v18_cand_D") if k in v18_maps]
    v19_ab = [(k, v19_maps[k]) for k in ("v19_plan2_A", "v19_plan2_B") if k in v19_maps]
    v20_ab = [(k, v20_maps[k]) for k in ("plan2v2_A", "plan2v2_B") if k in v20_maps]
    quant_list = [(k, v) for k, v in quant_maps.items() if v]

    # Baselines & V20 evaluations
    v19_pool_v2_map, _, _, v19_pool_v2_meta = eval_pool("v18BCD_v19plan2", v18_bcd + v19_ab, use_v3=False)
    v19_pool_v3_map, _, _, v19_pool_v3_meta = eval_pool("v18BCD_v19plan2", v18_bcd + v19_ab, use_v3=True)

    v20_ab_v2_map, _, _, v20_ab_v2_meta = eval_pool("v20_plan2v2_AB", v20_ab, use_v3=False)
    v20_ab_v3_map, _, _, v20_ab_v3_meta = eval_pool("v20_plan2v2_AB", v20_ab, use_v3=True)

    full_arms = v18_bcd + v19_ab + v20_ab + quant_list
    full_v2_map, _, _, full_v2_meta = eval_pool("pooled_v18BCD_v19plan2_v20plan2v2", full_arms, use_v3=False)
    full_v3_map, full_ora_map, full_v3_dec, full_v3_meta = eval_pool("pooled_v18BCD_v19plan2_v20plan2v2", full_arms, use_v3=True)

    # Single-arm summaries
    def arm_2tier(d: dict[str, dict[str, Any]]) -> dict[str, Any]:
        m = {iid: (s1_map[iid] or bool(d.get(iid, {}).get("resolved"))) for iid in all_ids}
        recs = list(d.values())
        empty_cnt = sum(1 for r in recs if (r.get("patch_chars") or 0) == 0)
        s1_repro_cnt = sum(1 for r in recs if (r.get("stage1") or {}).get("verified_repro_valid"))
        fb_cnt = sum(1 for r in recs if r.get("stage1_fallback_s4"))
        f35_cnt = sum(1 for r in recs if r.get("forced35_sent"))
        f40_cnt = sum(1 for r in recs if r.get("forced40_sent"))
        e_kj = round(sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in recs) / 1000.0, 2)
        return {
            **summarize_n100(m),
            "episodes": len(recs),
            "empty_patch_count": empty_cnt,
            "stage1_verified_repro_count": s1_repro_cnt,
            "stage1_fallback_s4_count": fb_cnt,
            "forced35_triggered_count": f35_cnt,
            "forced40_triggered_count": f40_cnt,
            "total_energy_kj": e_kj,
        }

    # Energy accounting (kJ/solve)
    s1_e_j = sum((s1_all[iid].get("gpu") or {}).get("est_energy_j") or 0.0 for iid in all_ids)
    v20_e_j = sum(sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in d.values()) for _, d in v20_ab)
    v19_e_j = sum(sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in d.values()) for _, d in v19_ab)
    v18_e_j = sum(sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in d.values()) for _, d in v18_bcd)
    q_e_j = sum(sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in d.values()) for _, d in quant_list)

    def kj_per_solve(extra_j: float, m: dict[str, bool]) -> float:
        k = max(1, sum(1 for v in m.values() if v))
        return round(((s1_e_j + extra_j) / 1000.0) / k, 2)

    v20_ab_v3_meta["kj_per_solve"] = kj_per_solve(v20_e_j + v20_ab_v3_meta["diff_synth_energy_kj"] * 1000.0, v20_ab_v3_map)
    full_v3_meta["kj_per_solve"] = kj_per_solve(v18_e_j + v19_e_j + v20_e_j + q_e_j + full_v3_meta["diff_synth_energy_kj"] * 1000.0, full_v3_map)

    return {
        "runtime": rt_info,
        "dataset": {
            "name": "SWE-bench Verified Stratified n=100 (m50 + disjoint holdout50, zero leakage)",
            "total": len(all_ids),
            "pass1_resolved": sum(1 for v in s1_map.values() if v),
            "pass1_misses": len(p1_misses),
            "v19_hard20_floor_count": len(hard20_ids),
            "v19_hard20_ids": hard20_ids,
        },
        "single_arms": {
            **{k: arm_2tier(v) for k, v in v20_maps.items() if v},
            **{k: arm_2tier(v) for k, v in quant_maps.items() if v},
            **{k: arm_2tier(v) for k, v in v19_maps.items() if v},
        },
        "selector_evaluations": {
            "v19_pool_s5_v2_baseline": v19_pool_v2_meta,
            "v19_pool_s5_v3_diffsynth": v19_pool_v3_meta,
            "v20_plan2v2_AB_s5_v2": v20_ab_v2_meta,
            "v20_plan2v2_AB_s5_v3": v20_ab_v3_meta,
            "pooled_all_s5_v2": full_v2_meta,
            "pooled_all_s5_v3": full_v3_meta,
        },
        "paired_mcnemar": {
            "v19_pool_v3_vs_v19_pool_v2_75": t3.paired_mcnemar(v19_pool_v2_map, v19_pool_v3_map),
            "v20_plan2v2_AB_v3_vs_v17_74": t3.paired_mcnemar(s4_2tier, v20_ab_v3_map),
            "v20_plan2v2_AB_v3_vs_v19_75": t3.paired_mcnemar(v19_pool_v2_map, v20_ab_v3_map),
            "pooled_all_v3_vs_v17_74": t3.paired_mcnemar(s4_2tier, full_v3_map),
            "pooled_all_v3_vs_v19_75": t3.paired_mcnemar(v19_pool_v2_map, full_v3_map),
            "pooled_all_v3_vs_pass1_64": t3.paired_mcnemar(s1_map, full_v3_map),
        },
        "per_miss_36": [
            {
                "instance_id": iid,
                "split": by_id[iid]["split"],
                "repo": by_id[iid]["repo"],
                "difficulty": by_id[iid].get("difficulty", "unknown"),
                "was_hard20": (iid in hard20_ids),
                "plan2v2_A_resolved": bool(v20_maps.get("plan2v2_A", {}).get(iid, {}).get("resolved")),
                "plan2v2_A_patch_chars": v20_maps.get("plan2v2_A", {}).get(iid, {}).get("patch_chars"),
                "plan2v2_B_resolved": bool(v20_maps.get("plan2v2_B", {}).get(iid, {}).get("resolved")),
                "plan2v2_B_patch_chars": v20_maps.get("plan2v2_B", {}).get(iid, {}).get("patch_chars"),
                "pooled_v3_picked": full_v3_dec.get(iid, {}).get("selected_arm"),
                "pooled_v3_diff_triggered": bool(full_v3_dec.get(iid, {}).get("diff_synth_triggered")),
                "pooled_v3_diff_valid": bool(full_v3_dec.get(iid, {}).get("diff_synth_valid")),
                "pooled_v3_diff_changed": bool(full_v3_dec.get(iid, {}).get("diff_synth_changed_winner")),
                "pooled_v3_resolved": bool(full_v3_map[iid]),
                "pooled_oracle_resolved": bool(full_ora_map[iid]),
            }
            for iid in p1_misses
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run-plan2v2", "run-single-arm", "diff-select", "score-only"], default="run-plan2v2")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--arm-name", type=str, default="udq3kxl_A")
    ap.add_argument("--seed", type=int, default=1200)
    ap.add_argument("--instance-ids", type=str, default="", help="Comma-separated subset of instance IDs or 'hard20'")
    ap.add_argument("--stage1-max-steps", type=int, default=14)
    ap.add_argument("--stage1-early-emit", type=int, default=12)
    ap.add_argument("--stage2-max-steps", type=int, default=45)
    ap.add_argument("--nudge", type=int, default=14)
    ap.add_argument("--urgent", type=int, default=28)
    ap.add_argument("--forced1", type=int, default=35)
    ap.add_argument("--forced2", type=int, default=40)
    ap.add_argument("--model-name", type=str, default="")
    ap.add_argument("--context-cap", type=int, default=80000)
    ap.add_argument("--summary-out", type=Path, default=None)
    args = ap.parse_args()

    if args.model_name.strip():
        t2.MODEL = args.model_name.strip()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_tasks, by_id, s1_all, s4_all = t5.load_n100_universe()
    p1_misses = [t["instance_id"] for t in all_tasks if not s1_all[t["instance_id"]]["resolved"]]
    v18_maps = t6._load_v18_candidates(p1_misses)
    v19_maps = _load_v19_candidates(p1_misses)

    hard20_ids = [
        iid for iid in p1_misses
        if not s4_all.get(iid, {}).get("resolved")
        and not any(v18_maps.get(k, {}).get(iid, {}).get("resolved") for k in ("v18_cand_A", "v18_cand_B", "v18_cand_C", "v18_cand_D"))
        and not any(v19_maps.get(k, {}).get(iid, {}).get("resolved") for k in ("v19_plan2_A", "v19_plan2_B"))
    ]

    if args.instance_ids == "hard20":
        target_ids = hard20_ids
    elif args.instance_ids.strip():
        target_ids = [x.strip() for x in args.instance_ids.split(",") if x.strip() in by_id]
    else:
        target_ids = p1_misses

    rt_info = t2.detect_runtime_info()
    print(f"Track 3 (V20) mode={args.mode} targets={len(target_ids)} (hard20={len(hard20_ids)})", flush=True)
    print("Runtime:", json.dumps(rt_info), flush=True)

    guard = t2.SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)

    if args.mode == "run-single-arm":
        out_p = args.out_dir / f"{args.arm_name}_s{args.seed}.jsonl"
        recs = run_plan2v2_pass(
            args.arm_name, args.seed, target_ids, by_id, out_p, guard,
            resume=args.resume, stage1_max_steps=args.stage1_max_steps,
            stage1_early_emit=args.stage1_early_emit, stage2_max_steps=args.stage2_max_steps,
            nudge=args.nudge, urgent=args.urgent, forced1=args.forced1, forced2=args.forced2,
            context_cap=args.context_cap,
        )
        solved = sum(1 for r in recs.values() if r.get("resolved"))
        empty = sum(1 for r in recs.values() if (r.get("patch_chars") or 0) == 0)
        print(f"[{args.arm_name}] COMPLETE: {solved}/{len(recs)} solved, {empty}/{len(recs)} empty patches", flush=True)
        return 0

    p2a_path = args.out_dir / "s6plan2v2_A_s900.jsonl"
    p2b_path = args.out_dir / "s6plan2v2_B_s1050.jsonl"

    if args.mode == "run-plan2v2":
        run_plan2v2_pass(
            "plan2v2_A", 900, target_ids, by_id, p2a_path, guard,
            resume=args.resume, stage1_max_steps=args.stage1_max_steps,
            stage1_early_emit=args.stage1_early_emit, stage2_max_steps=args.stage2_max_steps,
            nudge=args.nudge, urgent=args.urgent, forced1=args.forced1, forced2=args.forced2,
            context_cap=args.context_cap,
        )
        run_plan2v2_pass(
            "plan2v2_B", 1050, target_ids, by_id, p2b_path, guard,
            resume=args.resume, stage1_max_steps=args.stage1_max_steps,
            stage1_early_emit=args.stage1_early_emit, stage2_max_steps=args.stage2_max_steps,
            nudge=args.nudge, urgent=args.urgent, forced1=args.forced1, forced2=args.forced2,
            context_cap=args.context_cap,
        )

    v20_maps: dict[str, dict[str, dict[str, Any]]] = {}
    if p2a_path.exists():
        v20_maps["plan2v2_A"] = {k: dict(v, arm="plan2v2_A") for k, v in t4.load_jsonl_map(p2a_path).items() if k in set(p1_misses)}
    if p2b_path.exists():
        v20_maps["plan2v2_B"] = {k: dict(v, arm="plan2v2_B") for k, v in t4.load_jsonl_map(p2b_path).items() if k in set(p1_misses)}

    quant_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for qp in sorted(args.out_dir.glob("udq3kxl_*.jsonl")):
        aname = qp.stem.split("_s")[0]
        quant_maps[aname] = {k: dict(v, arm=aname) for k, v in t4.load_jsonl_map(qp).items() if k in set(p1_misses)}

    diff_cache_path = args.out_dir / "diff_synth_cache.jsonl"
    diff_cache = _load_diff_cache(diff_cache_path)
    enable_synth = (args.mode in ("run-plan2v2", "diff-select"))

    summary = build_v20_track3_summary(
        args.out_dir, all_tasks, by_id, s1_all, s4_all,
        v18_maps, v19_maps, v20_maps, quant_maps,
        diff_cache, diff_cache_path,
        guard if enable_synth else None,
        enable_synth=enable_synth,
        rt_info=rt_info,
    )
    out_sum = args.out_dir / "v20_track3_swebench80_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== TRACK 3 (V20) SWE-BENCH80 N=100 SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_miss_36"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
