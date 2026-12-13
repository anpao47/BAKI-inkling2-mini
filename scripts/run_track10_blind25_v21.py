#!/usr/bin/env python3
"""
Track 10 (V21) — Fresh Disjoint Blind Evaluation (`blind25`, `n = 25`, 100% Zero-Leakage End-to-End).

Strict Zero-Leakage & Frozen-Policy Architecture:
  1. Phase 1 (Pass 1, `S1-v2`, `minimal`, `max_steps=40`): Runs on ALL 25 tasks using
     `sanitize_for_selection()` so gold `patch`, `test_patch`, `FAIL_TO_PASS`, and
     `PASS_TO_PASS` are NEVER in memory during generation. Saves complete `model_patch`
     (staged + unstaged + new source files) and private-scratch `repro_scripts`.
  2. Phase 2 (Zero-Leakage Pass-1 Router): Decides `accept_pass1` vs `escalate_pass2`
     strictly from observable, label-free execution evidence:
       - Clean non-empty applied patch (0 test-file edits)
       - Voluntary completion (`not hit_step_cap`)
       - Unmodified `base_commit` module test suite: `new_regression_count == 0`
       - Any validated base-failing Pass-1 repro scripts: `valid_repros_passed == valid_repros_total`
       - Positive execution verification (`base_passing_tests_count > 0` OR `valid_repros_passed > 0`)
     Freezes the entire routing table to disk BEFORE running Pass 2 or grading.
  3. Phase 3 (Pass 2, ONLY on zero-leakage-routed `escalate_pass2` tasks):
       - `blind_s4` (`high`, `max_steps=40`, `seed=300`)
       - `blind_plan2v2_A` (Stage 1 14-step read-only planner + Stage 2 45-step editor, `seed=900`)
     Both save complete `model_patch` + private-scratch `repro_scripts` (no grading during run!).
  4. Phase 4 (Frozen Selection via Track 1A CPU-only — Component 1C excluded per negative verdict):
     Freezes per-task chosen `tree_sha` and `model_patch` for 4 end-to-end policies BEFORE grading:
       - Policy 0: `pass1_only` (`S1-v2`)
       - Policy 1: `routed_s4_track1a` (`{orig_pass1, blind_s4}` via Track 1A)
       - Policy 2: `routed_plan2v2_A_track1a` (`{orig_pass1, blind_plan2v2_A}` via Track 1A)
       - Policy 3: `routed_compact_2arm_track1a` (`{orig_pass1, blind_s4, blind_plan2v2_A}` via Track 1A)
     Also computes naive overwrite `routed_s4_overwrite` to quantify Track 1A regression protection.
  5. Phase 5 (Independent Post-Freeze Strict Grading, `SKIP != PASS`):
     Grades all frozen policy outputs cleanly and reports paired gains/regressions,
     router false-escalation / false-acceptance rates, Wilson 95% CIs, paired McNemar `p`,
     and end-to-end `kJ/solve`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_track2_swebench60 as t2  # noqa: E402
import run_track3_swebench80 as t3  # noqa: E402
import run_track4_swebench80_v2 as t4  # noqa: E402
import run_track5_swebench80_n100 as t5  # noqa: E402
import run_track6_swebench80_plan2_v2 as t6  # noqa: E402
import run_track7_swebench80_v20 as t7  # noqa: E402
import run_track8_multirepo_v20 as t8  # noqa: E402
import run_track9_s5select_v4 as t9  # noqa: E402

STAGE_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v21-staging/stage_blind25")
DEFAULT_MANIFEST = STAGE_DIR / "swebench_verified_blind25_manifest.json"
SANDBOX_PARENT = Path("/tmp/baki_swebench_sandboxes")

BLIND_SYSTEM_PROMPT = (
    "You are an expert software engineer fixing a real bug in a Python repository. "
    "You have five tools: list_dir, read_file, search_code, edit_file, and run_shell. "
    "Workflow: "
    "(1) Use list_dir and search_code to locate relevant files quickly, then read_file on targeted line ranges; "
    "(2) Reproduce the bug with run_shell (`python -c ...` or a scratch script in `$TMPDIR/repro.py`); "
    "(3) Make a minimal, clean fix to source files using edit_file (prefer edit_file over sed/python-in-place); "
    "(4) NEVER modify existing tracked test files under `tests/`, `testing/`, or `test_*.py` — keep tracked test files untouched; "
    "(5) After editing, ALWAYS run your focused reproduction (`$TMPDIR/repro.py`) AND relevant existing repository tests via run_shell before finishing; "
    "(6) Monitor your remaining step budget; once verified, stop calling tools and summarize your fix concisely."
)

STAGE1_PLANNER_PROMPT = (
    "You are Stage 1 (Read-Only Root-Cause Planner & Repro Synthesizer) of a two-stage software "
    "engineering system solving a real bug in a Python repository. "
    "You have four tools: list_dir, read_file, search_code, and run_shell (`edit_file` is disabled). "
    "NEVER modify any tracked repository file — use `run_shell` ONLY for read-only inspection, "
    "running existing tests, and writing/executing a standalone reproduction script at `$TMPDIR/plan_repro.py`. "
    "Objectives:\n"
    "1. Identify the exact root cause, target source file(s), target symbol(s), edge cases, and minimal fix plan.\n"
    "2. Write `$TMPDIR/plan_repro.py` and run `python \"$TMPDIR/plan_repro.py\"` to confirm it FAILS on unpatched base_commit.\n"
    "When finished, emit concise sections: TARGET_FILES / TARGET_SYMBOLS / ROOT_CAUSE / FIX_PLAN / REPRO_STATUS."
)


def _test_hint_for_repo(repo_key: str) -> str:
    if repo_key == "django":
        return "Run Django tests with `python tests/runtests.py --verbosity 2 --parallel 1 <app_label>`."
    return "Run tests with `pytest <test_file>`."


@contextmanager
def _bind_blind_task_env(clean_task: dict[str, Any]) -> Iterator[None]:
    """Bind `prep.export_clean_sandbox` and `prep.VENVS` for custom mirror/venv without mutating globals."""
    mirror_path = Path(clean_task["mirror_path"])
    venv_path = Path(clean_task["venv_path"])
    repo_key = clean_task["repo_key"]
    task_ver = clean_task.get("version")

    orig_export = t2.prep.export_clean_sandbox
    orig_venvs = t2.prep.VENVS
    tmp_vroot = Path(tempfile.mkdtemp(prefix="baki_b25_vroot_", dir="/tmp"))
    try:
        (tmp_vroot / repo_key).symlink_to(venv_path)

        def _patched_export(rk: str, bc: str, dest: Path) -> None:
            if rk == repo_key:
                t8._export_custom(mirror_path, rk, bc, dest, task_version=task_ver)
            else:
                orig_export(rk, bc, dest)

        t2.prep.export_clean_sandbox = _patched_export
        t2.prep.VENVS = tmp_vroot
        yield
    finally:
        t2.prep.export_clean_sandbox = orig_export
        t2.prep.VENVS = orig_venvs
        t9._clean_rmtree(tmp_vroot)


def _grade_blind_patch_strict(task: dict[str, Any], model_patch: str, *, timeout_s: int = 90) -> dict[str, Any]:
    """Independent post-freeze strict grader (NEVER called during generation/routing/selection!)."""
    if not (model_patch or "").strip():
        return {
            "ok": True,
            "resolved": False,
            "reason": "empty_patch",
            "f2p_pass": 0,
            "f2p_total": len(task["FAIL_TO_PASS"]),
            "p2p_pass": 0,
            "p2p_skipped": 0,
            "p2p_total": len(task["PASS_TO_PASS"]),
        }
    SANDBOX_PARENT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"b25_grade_{task['instance_id']}_", dir=str(SANDBOX_PARENT)))
    scr = Path(tempfile.mkdtemp(prefix=f"b25_gscr_{task['instance_id']}_", dir=str(SANDBOX_PARENT)))
    f2p = task["FAIL_TO_PASS"]
    p2p = task["PASS_TO_PASS"]
    try:
        t9._export_task_sandbox(task, td)
        ok_m, msg_m = t2.prep.apply_patch_str(td, model_patch)
        if not ok_m:
            return {"ok": False, "resolved": False, "reason": f"model_patch_apply_failed:{msg_m[:80]}", "f2p_pass": 0, "f2p_total": len(f2p), "p2p_pass": 0, "p2p_skipped": 0, "p2p_total": len(p2p)}
        ok_t, msg_t = t2.prep.apply_patch_str(td, task["test_patch"])
        if not ok_t:
            return {"ok": False, "resolved": False, "reason": f"test_patch_apply_failed:{msg_t[:80]}", "f2p_pass": 0, "f2p_total": len(f2p), "p2p_pass": 0, "p2p_skipped": 0, "p2p_total": len(p2p)}

        py, env = t9._task_python_env(task, td, scr)
        rk = task["repo_key"]
        test_files = [f for f in t2.prep.extract_test_files_from_patch(task["test_patch"]) if f.endswith(".py")]

        if rk == "django":
            labels = t2.prep.django_test_labels_from_patch(task["test_patch"])
            cmd = [py, "tests/runtests.py", "--verbosity", "2", "--parallel", "1", *labels]
            rc, out, timed_out = t9._run_subprocess_isolated(cmd, cwd=td, env=env, timeout_s=timeout_s)
            if timed_out:
                return {"ok": False, "resolved": False, "reason": "timeout", "f2p_pass": 0, "f2p_total": len(f2p), "p2p_pass": 0, "p2p_skipped": 0, "p2p_total": len(p2p)}
            res_map = t2.prep.parse_django_test_results(out)
            f2p_pass = sum(1 for t in f2p if res_map.get(t2.prep._norm_django_tid(t)) == "PASS")
            p2p_pass = sum(1 for t in p2p if res_map.get(t2.prep._norm_django_tid(t)) == "PASS")
            p2p_skipped = sum(1 for t in p2p if res_map.get(t2.prep._norm_django_tid(t)) == "SKIP")
            rc_ok = rc in (0, 1)
            resolved = rc_ok and len(f2p) > 0 and f2p_pass == len(f2p) and p2p_pass == len(p2p)
            return {
                "ok": rc_ok,
                "rc": rc,
                "resolved": resolved,
                "reason": "ok" if resolved else (f"django_rc_{rc}" if not rc_ok else "tests_failed"),
                "f2p_pass": f2p_pass,
                "f2p_total": len(f2p),
                "p2p_pass": p2p_pass,
                "p2p_skipped": p2p_skipped,
                "p2p_total": len(p2p),
            }

        if not test_files:
            test_files = sorted({t.split("::")[0] for t in (f2p + p2p) if "::" in t})
        cmd = (
            [py, "-m", "pytest", "-rA", "--tb=short", *test_files]
            if rk == "pytest"
            else [py, "-m", "pytest", "-rA", "--tb=short", "-o", "addopts=", *test_files]
        )
        rc, out, timed_out = t9._run_subprocess_isolated(cmd, cwd=td, env=env, timeout_s=timeout_s)
        if timed_out:
            return {"ok": False, "resolved": False, "reason": "timeout", "f2p_pass": 0, "f2p_total": len(f2p), "p2p_pass": 0, "p2p_skipped": 0, "p2p_total": len(p2p)}
        res_map = t2.prep.parse_pytest_results(out)
        if rk == "sympy":
            by_short: dict[str, str] = {}
            for nid, st in res_map.items():
                by_short[nid.split("::")[-1]] = st
                by_short[nid] = st
            res_map = by_short
        ev = t8.evaluate_pytest_outcomes(res_map, f2p, p2p, rc=rc if rc is not None else 99)
        ev["reason"] = "ok" if ev["resolved"] else (f"pytest_rc_{rc}" if not ev["ok"] else "tests_failed")
        return ev
    finally:
        t9._clean_rmtree(td)
        t9._clean_rmtree(scr)


def _read_scratch_script(scratch_dir: Path, name: str) -> str:
    p = scratch_dir / name
    try:
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            if txt and len(txt) <= 25000:
                return txt
    except OSError:
        pass
    return ""


def run_blind_single_stage_episode(
    task: dict[str, Any],
    *,
    arm: str,
    effort: str,
    max_steps: int,
    nudge_step: int,
    urgent_step: int,
    seed_offset: int,
    guard: t2.SyncGpuGuard,
    plan_block: str = "",
    preplaced_repro_py: str = "",
    forced_edit_step1: int = 0,
    forced_edit_step2: int = 0,
    context_cap: int = 80000,
) -> dict[str, Any]:
    """
    Zero-leakage single-stage coding episode (used for Pass 1 `S1-v2`, Pass 2 `blind_s4`,
    and Stage 2 of `blind_plan2v2_A`). NEVER receives gold/test_patch/F2P/P2P fields and
    NEVER runs official grading.
    """
    clean_task, _ = t9.sanitize_for_selection(task, [])
    iid = clean_task["instance_id"]
    t0 = time.monotonic()
    wall_start = time.time()

    with _bind_blind_task_env(clean_task):
        sb = t2.IsolatedRepoSandbox(clean_task["repo_key"], clean_task["base_commit"], f"{arm}_{iid}")
        if preplaced_repro_py.strip():
            try:
                (sb.scratch_dir / "repro.py").write_text(preplaced_repro_py.strip() + "\n", encoding="utf-8")
            except OSError:
                pass

        user_parts = [
            f"Repository: `{clean_task['repo']}` (version {clean_task.get('version', 'unknown')})",
            _test_hint_for_repo(clean_task["repo_key"]),
            f"Step budget: {max_steps} steps total.",
            f"\n### Problem Statement\n{clean_task['problem_statement']}",
        ]
        if plan_block:
            user_parts.append(f"\n{plan_block}")
            user_parts.append(
                "\n### Focused Editing Instructions\n"
                "1. Verify exact lines with `read_file` before editing.\n"
                "2. Apply a clean minimal fix to source files ONLY using `edit_file` (NEVER modify tracked test files).\n"
                "3. Verify BOTH `$TMPDIR/repro.py` AND relevant existing repository tests pass before finishing."
            )
        else:
            user_parts.append(
                "\nInvestigate the codebase, reproduce the issue in `$TMPDIR/repro.py`, implement a clean minimal fix "
                "to source files (without modifying tracked test files), and verify with both `$TMPDIR/repro.py` and existing tests."
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": BLIND_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(user_parts)},
        ]

        steps = 0
        tool_calls_total = 0
        tool_counts: Counter[str] = Counter()
        json_parse_errors = 0
        http_500_count = 0
        http_error: str | None = None
        sum_prompt_n = sum_cache_n = sum_pred_n = 0
        sum_pred_ms = 0.0
        sum_draft_n = sum_draft_acc = max_prompt_tokens = 0
        power_samples: list[float] = []
        junction_samples: list[float] = []
        vram_free_samples: list[float] = []
        has_edited = ever_had_diff = ran_existing_repo_test = False
        first_edit_step: int | None = None
        nudge_sent = urgent_sent = forced1_sent = forced2_sent = False
        finish_empty_retry = False
        test_tree_warns = 0
        context_capped = False
        model_patch = ""
        mod_files_final: list[str] = []
        repro_scripts: list[dict[str, str]] = []

        try:
            for step in range(1, max_steps + 1):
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
                data, code, err, _mw = t2.post_via_hermes_middleware(
                    payload,
                    effort=effort,
                    session_id=f"{arm}_{iid}",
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
                tcs = msg.get("tool_calls") or []
                tm = data.get("timings") or {}

                steps += 1
                pn = int(tm.get("prompt_n") or 0)
                cn = int(tm.get("cache_n") or 0)
                sum_prompt_n += pn
                sum_cache_n += cn
                cur_prompt = pn + cn
                max_prompt_tokens = max(max_prompt_tokens, cur_prompt)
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
                            "id": str(tc.get("id") or f"call_{step}_{i}"),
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
                    bad_tf = [f for f in cur_mods if t2._is_tracked_test_file(f)]
                    if (not cur_mods) and (not finish_empty_retry) and step < max_steps - 1:
                        finish_empty_retry = True
                        messages.append({
                            "role": "user",
                            "content": "[Empty-Patch Guard] Your diff is empty. Apply your minimal source fix with `edit_file` and verify with tests.",
                        })
                        continue
                    if bad_tf and step < max_steps - 1 and test_tree_warns < 3:
                        test_tree_warns += 1
                        messages.append({
                            "role": "user",
                            "content": f"[Test-Tree Guard] Revert modified test file(s): `git checkout -- {' '.join(bad_tf[:4])}`.",
                        })
                        continue
                    break

                remaining = max_steps - step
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
                        res_str = f"ERROR: invalid JSON tool arguments ({exc})."
                    else:
                        if fn_name == "run_shell":
                            cmd_str = str(parsed.get("command", ""))
                            if ("pytest" in cmd_str or "runtests.py" in cmd_str) and ("tests/" in cmd_str or "testing/" in cmd_str or "test_" in cmd_str):
                                ran_existing_repo_test = True
                        res_str = sb.dispatch(fn_name, parsed)
                        if fn_name == "edit_file" and res_str.startswith("OK:"):
                            if not has_edited:
                                has_edited = True
                                first_edit_step = step

                    footer = f"\n[Step {step}/{max_steps} | remaining: {remaining}]"
                    if tc_idx == len(tcs) - 1:
                        mod_files = sb.modified_tracked_files()
                        has_diff = bool(mod_files)
                        if has_diff:
                            ever_had_diff = True
                            has_edited = True
                        bad_tf = [f for f in mod_files if t2._is_tracked_test_file(f)]
                        if bad_tf and test_tree_warns < 3:
                            test_tree_warns += 1
                            footer += f"\n[Test-Tree Guard] Revert tracked test file(s): `git checkout -- {' '.join(bad_tf[:4])}`."
                        if (not has_diff) and forced_edit_step2 > 0 and step >= forced_edit_step2 and not forced2_sent:
                            forced2_sent = True
                            footer += f"\n[CRITICAL FORCED-EDIT @ Step {step}/{max_steps}] Stop reading and apply your minimal source fix with `edit_file` NOW."
                        elif (not has_diff) and forced_edit_step1 > 0 and step >= forced_edit_step1 and not forced1_sent:
                            forced1_sent = True
                            footer += f"\n[FORCED-EDIT @ Step {step}/{max_steps}] Apply your best minimal source fix with `edit_file` now and test it."
                        elif (not has_diff) and step >= urgent_step and not urgent_sent:
                            urgent_sent = True
                            footer += f"\n[URGENT @ Step {step}/{max_steps}] Still no source edit. Apply a minimal fix with `edit_file` and verify with tests."
                        elif (not has_diff) and step >= nudge_step and not nudge_sent:
                            nudge_sent = True
                            footer += f"\n[Progress Nudge @ Step {step}/{max_steps}] Pinpoint the root cause, apply a minimal edit, and run tests."

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": res_str + footer,
                    })

                if cur_prompt >= context_cap:
                    context_capped = True
                    break

            model_patch = sb.extract_patch()
            mod_files_final = sb.modified_tracked_files()
            repro_scripts = t5._capture_repro_scripts(sb.root, wall_start, scratch_dir=sb.scratch_dir)
            if preplaced_repro_py.strip():
                sha0 = hashlib.sha256(preplaced_repro_py.strip().encode("utf-8")).hexdigest()[:16]
                if all(r.get("sha") != sha0 for r in repro_scripts):
                    repro_scripts.append({"name": "scratch:plan_repro.py", "sha": sha0, "content": preplaced_repro_py.strip()})
        finally:
            sb.cleanup()

    wall_s = round(time.monotonic() - t0, 2)
    mean_p = (sum(power_samples) / len(power_samples)) if power_samples else None
    est_e_j = round(mean_p * wall_s, 1) if mean_p is not None else 0.0
    agg_tg = round(sum_pred_n / (sum_pred_ms / 1000.0), 2) if sum_pred_ms > 0 else 0.0

    return {
        "instance_id": iid,
        "split": clean_task.get("split", "blind25"),
        "repo": clean_task["repo"],
        "repo_key": clean_task["repo_key"],
        "arm": arm,
        "effort": effort,
        "seed_offset": seed_offset,
        "ok": http_error is None,
        "http_500_count": http_500_count,
        "http_error": http_error,
        "steps": steps,
        "hit_step_cap": (steps >= max_steps),
        "has_edited": has_edited,
        "ever_had_diff": ever_had_diff,
        "first_edit_step": first_edit_step,
        "ran_existing_repo_test": ran_existing_repo_test,
        "tool_calls_total": tool_calls_total,
        "json_parse_errors": json_parse_errors,
        "context_capped": context_capped,
        "patch_chars": len(model_patch),
        "patch_sha": hashlib.sha256(model_patch.encode("utf-8")).hexdigest()[:16] if model_patch.strip() else "",
        "modified_files": mod_files_final,
        "model_patch": model_patch,
        "repro_scripts": repro_scripts,
        "wall_s": wall_s,
        "timings": {
            "sum_prompt_n": sum_prompt_n,
            "sum_cache_n": sum_cache_n,
            "prefix_cache_hit_ratio": round(sum_cache_n / max(1, sum_cache_n + sum_prompt_n), 4),
            "max_prompt_tokens": max_prompt_tokens,
            "predicted_n": sum_pred_n,
            "predicted_ms": round(sum_pred_ms, 1),
            "predicted_per_second": agg_tg,
            "draft_n": sum_draft_n,
            "draft_n_accepted": sum_draft_acc,
        },
        "gpu": {
            "mean_power_w": round(mean_p, 2) if mean_p is not None else None,
            "peak_junction_c": max(junction_samples) if junction_samples else None,
            "min_vram_free_mib": min(vram_free_samples) if vram_free_samples else None,
            "est_energy_j": est_e_j,
        },
    }


def run_blind_plan2v2_episode(
    task: dict[str, Any],
    *,
    arm: str,
    seed_offset: int,
    guard: t2.SyncGpuGuard,
    stage1_max_steps: int = 14,
    stage1_early_emit: int = 12,
    stage2_max_steps: int = 45,
) -> dict[str, Any]:
    """Zero-leakage Two-Stage Planner + Focused Editor (`S6-plan2 v2`) with private scratch."""
    clean_task, _ = t9.sanitize_for_selection(task, [])
    iid = clean_task["instance_id"]
    t_s1 = time.monotonic()

    # Stage 1: Read-only planner + $TMPDIR/plan_repro.py
    with _bind_blind_task_env(clean_task):
        sb1 = t2.IsolatedRepoSandbox(clean_task["repo_key"], clean_task["base_commit"], f"{arm}_s1_{iid}")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": STAGE1_PLANNER_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Repository: `{clean_task['repo']}` (version {clean_task.get('version', 'unknown')})\n"
                    f"Budget: {stage1_max_steps} read-only steps.\n\n"
                    f"### Problem Statement\n{clean_task['problem_statement']}\n\n"
                    "Investigate root cause, write & verify a base-failing `$TMPDIR/plan_repro.py`, and output your structured plan."
                ),
            },
        ]
        s1_steps = 0
        s1_power: list[float] = []
        s1_junc: list[float] = []
        s1_vram: list[float] = []
        last_txt = ""
        verified_repro = ""
        verified_ok = False
        try:
            for step in range(1, stage1_max_steps + 1):
                guard.wait_if_hot()
                payload = {
                    "model": t2.MODEL,
                    "messages": messages,
                    "tools": t6.PLANNER_TOOLS,
                    "tool_choice": "auto",
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "top_k": 40,
                    "seed": 1000 + seed_offset + step,
                    "max_tokens": 3584,
                }
                data, _code, _err, _mw = t2.post_via_hermes_middleware(
                    payload, effort="high", session_id=f"{arm}_s1_{iid}", step_idx=step
                )
                if data is None:
                    break
                snap = guard.snap()
                if snap["power_w"] is not None:
                    s1_power.append(snap["power_w"])
                if snap["junction_c"] is not None:
                    s1_junc.append(snap["junction_c"])
                if snap["vram_free_mib"] is not None:
                    s1_vram.append(snap["vram_free_mib"])
                msg = (data.get("choices") or [{}])[0].get("message") or {}
                ct = msg.get("content") or ""
                if ct.strip():
                    last_txt = ct
                tcs = msg.get("tool_calls") or []
                s1_steps += 1
                asst_msg: dict[str, Any] = {"role": "assistant", "content": ct}
                if tcs:
                    clean_tcs = []
                    for i, tc in enumerate(tcs):
                        fn = tc.get("function") or {}
                        ra = fn.get("arguments")
                        clean_tcs.append({
                            "id": str(tc.get("id") or f"s1_{step}_{i}"),
                            "type": "function",
                            "function": {
                                "name": str(fn.get("name") or ""),
                                "arguments": ra if isinstance(ra, str) else json.dumps(ra or {}),
                            },
                        })
                    asst_msg["tool_calls"] = clean_tcs
                    tcs = clean_tcs
                messages.append(asst_msg)
                if not tcs:
                    break
                for tc_idx, tc in enumerate(tcs):
                    fn = tc["function"]
                    if fn["name"] == "edit_file":
                        res_str = "ERROR: edit_file disabled in Stage 1."
                    else:
                        try:
                            parsed = json.loads(fn["arguments"]) if fn["arguments"] else {}
                            if not isinstance(parsed, dict):
                                raise ValueError("not dict")
                        except Exception as exc:
                            res_str = f"ERROR: invalid JSON ({exc})."
                        else:
                            res_str = sb1.dispatch(fn["name"], parsed)
                            if sb1.modified_tracked_files():
                                subprocess.run(["git", "checkout", "--", "."], cwd=str(sb1.root), capture_output=True, timeout=15)
                                res_str += "\n[Stage 1 Read-Only Guard] Reverted tracked modification."
                    footer = f"\n[Stage 1 Step {step}/{stage1_max_steps} | remaining: {stage1_max_steps - step}]"
                    if tc_idx == len(tcs) - 1 and step >= stage1_early_emit:
                        footer += "\n[Stage 1 Emit Plan] Emit TARGET_FILES / TARGET_SYMBOLS / ROOT_CAUSE / FIX_PLAN now without further tools."
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "name": fn["name"], "content": res_str + footer})

            cand_repro = _read_scratch_script(sb1.scratch_dir, "plan_repro.py") or _read_scratch_script(sb1.scratch_dir, "repro.py")
            if cand_repro:
                rchk = t9._run_repro_isolated(clean_task, sb1.root, sb1.scratch_dir, cand_repro, timeout_s=20)
                if rchk["status"] == "fail":
                    verified_repro = cand_repro
                    verified_ok = True
        finally:
            sb1.cleanup()

    s1_wall = round(time.monotonic() - t_s1, 2)
    s1_mean_p = (sum(s1_power) / len(s1_power)) if s1_power else None
    s1_e_j = round(s1_mean_p * s1_wall, 1) if s1_mean_p is not None else 0.0
    t_files, t_syms, plan_txt = t6._extract_plan_fields(last_txt)

    plan_lines = ["### Stage 1 Root-Cause Plan (Read-Only Analysis — Zero-Leakage)"]
    if t_files:
        plan_lines.append(f"- Candidate files: `{', '.join(t_files)}`")
    if t_syms:
        plan_lines.append(f"- Candidate symbols: `{', '.join(t_syms)}`")
    if plan_txt:
        plan_lines.append(f"\n{plan_txt}\n")
    if verified_ok:
        plan_lines.append(f"- Pre-verified base-failing repro pre-placed at `$TMPDIR/repro.py`:\n```python\n{verified_repro[:1800]}\n```")

    rec = run_blind_single_stage_episode(
        clean_task,
        arm=arm,
        effort="high",
        max_steps=stage2_max_steps,
        nudge_step=14,
        urgent_step=28,
        forced_edit_step1=35,
        forced_edit_step2=40,
        seed_offset=seed_offset,
        guard=guard,
        plan_block="\n".join(plan_lines),
        preplaced_repro_py=verified_repro if verified_ok else "",
    )
    rec["stage1_steps"] = s1_steps
    rec["stage1_wall_s"] = s1_wall
    rec["stage1_energy_j"] = s1_e_j
    rec["stage1_verified_repro"] = verified_ok
    rec["wall_s"] = round(rec["wall_s"] + s1_wall, 2)
    rec["gpu"]["est_energy_j"] = round((rec["gpu"].get("est_energy_j") or 0.0) + s1_e_j, 1)
    if s1_junc:
        cur_j = rec["gpu"].get("peak_junction_c")
        rec["gpu"]["peak_junction_c"] = max([x for x in [cur_j, max(s1_junc)] if x is not None])
    if s1_vram:
        cur_v = rec["gpu"].get("min_vram_free_mib")
        rec["gpu"]["min_vram_free_mib"] = min([x for x in [cur_v, min(s1_vram)] if x is not None])
    return rec


def route_pass1_zero_leakage(
    task: dict[str, Any],
    p1_rec: dict[str, Any],
    *,
    exec_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Strictly zero-leakage Pass-1 router (accept_pass1 vs escalate_pass2).
    Strips all hidden gold fields before inspecting Pass-1 outputs.
    Accepts Pass 1 ONLY when:
      1. Patch applies cleanly, is non-empty, and touches 0 tracked test files.
      2. Pass 1 finished voluntarily (`not hit_step_cap`).
      3. Zero verified regressions on unmodified `base_commit` module tests.
      4. All validated base-failing Pass-1 repro scripts pass on the Pass-1 patch.
      5. At least one positive execution check verified (`base_passing_tests_count > 0`
         with clean execution OR `valid_repros_passed > 0`).
    """
    clean_task, clean_cands = t9.sanitize_for_selection(task, [dict(p1_rec, arm="orig_pass1", is_original_pass1=True)])
    dec = t9.select_track1a_cpu(clean_task, clean_cands, exec_cache=exec_cache)
    hit_cap = bool(clean_cands[0].get("hit_step_cap", False))

    reasons: list[str] = []
    if dec["unique_valid_patches"] == 0 or dec["abstained"]:
        reasons.append("no_valid_clean_patch")
    else:
        row = dec["ranked"][0]
        if hit_cap:
            reasons.append("hit_step_cap")
        if row["reg_tier"] == 0:
            reasons.append(f"base_regressions:{row['new_regression_count']}")
        if row["valid_repros_failed"] > 0 or row["valid_repros_unknown"] > 0:
            reasons.append(f"repro_not_all_passed:{row['valid_repros_passed']}/{dec['valid_repros_total']}")
        has_pos_verif = (row["reg_tier"] == 2) or (row["valid_repros_passed"] > 0)
        if not has_pos_verif:
            reasons.append("zero_positive_verification")

    escalate = len(reasons) > 0
    return {
        "instance_id": clean_task["instance_id"],
        "route": "escalate_pass2" if escalate else "accept_pass1",
        "escalate": escalate,
        "reasons": reasons if escalate else ["verified_clean_pass1"],
        "p1_tree_sha": dec["selected_tree_sha"],
        "base_passing_tests_count": dec["base_passing_tests_count"],
        "valid_repros_total": dec["valid_repros_total"],
        "p1_valid_repros_passed": dec["ranked"][0]["valid_repros_passed"] if dec["ranked"] else 0,
        "p1_new_regression_count": dec["ranked"][0]["new_regression_count"] if dec["ranked"] else 0,
    }


def _select_policies_for_task(
    args_tuple: tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Worker: freeze Track 1A decisions for all end-to-end policies on one task (strictly zero-leakage)."""
    clean_task, p1_rec, s4_rec, p2a_rec, route_rec = args_tuple
    iid = clean_task["instance_id"]
    p1_patch = p1_rec.get("model_patch") or ""

    if not route_rec["escalate"]:
        frozen = {
            "pass1_only": {"selected_arm": "orig_pass1", "selected_tree_sha": route_rec["p1_tree_sha"], "model_patch": p1_patch, "abstained": False},
            "routed_s4_overwrite": {"selected_arm": "orig_pass1", "selected_tree_sha": route_rec["p1_tree_sha"], "model_patch": p1_patch, "abstained": False},
            "routed_s4_track1a": {"selected_arm": "orig_pass1", "selected_tree_sha": route_rec["p1_tree_sha"], "model_patch": p1_patch, "abstained": False},
            "routed_plan2v2_A_track1a": {"selected_arm": "orig_pass1", "selected_tree_sha": route_rec["p1_tree_sha"], "model_patch": p1_patch, "abstained": False},
            "routed_compact_2arm_track1a": {"selected_arm": "orig_pass1", "selected_tree_sha": route_rec["p1_tree_sha"], "model_patch": p1_patch, "abstained": False},
        }
        return iid, frozen

    ec: dict[str, Any] = {}
    p1_opt = dict(p1_rec, arm="orig_pass1", is_original_pass1=True)
    s4_opt = dict(s4_rec, arm="blind_s4", is_original_pass1=False) if s4_rec else None
    p2a_opt = dict(p2a_rec, arm="blind_plan2v2_A", is_original_pass1=False) if p2a_rec else None

    def _pick(cands: list[dict[str, Any]]) -> dict[str, Any]:
        dec = t9.select_track1a_cpu(clean_task, cands, exec_cache=ec)
        arm = dec["selected_arm"]
        if dec["abstained"] or not arm:
            return {"selected_arm": "orig_pass1" if p1_patch.strip() else "", "selected_tree_sha": route_rec["p1_tree_sha"], "model_patch": p1_patch, "abstained": True, "unresolved_tie": dec["unresolved_tie"]}
        by_arm = {c["arm"]: c for c in cands}
        return {"selected_arm": arm, "selected_tree_sha": dec["selected_tree_sha"], "model_patch": by_arm[arm].get("model_patch") or "", "abstained": False, "unresolved_tie": dec["unresolved_tie"]}

    s4_patch = (s4_opt.get("model_patch") or "") if s4_opt else ""
    frozen = {
        "pass1_only": {"selected_arm": "orig_pass1", "selected_tree_sha": route_rec["p1_tree_sha"], "model_patch": p1_patch, "abstained": False},
        "routed_s4_overwrite": {"selected_arm": "blind_s4" if s4_patch.strip() else "orig_pass1", "selected_tree_sha": "", "model_patch": s4_patch if s4_patch.strip() else p1_patch, "abstained": False},
        "routed_s4_track1a": _pick([c for c in (p1_opt, s4_opt) if c]),
        "routed_plan2v2_A_track1a": _pick([c for c in (p1_opt, p2a_opt) if c]),
        "routed_compact_2arm_track1a": _pick([c for c in (p1_opt, s4_opt, p2a_opt) if c]),
    }
    return iid, frozen


def _grade_one_job(item: tuple[tuple[str, str], tuple[dict[str, Any], str]]) -> tuple[tuple[str, str], dict[str, Any]]:
    key, (tk, mp) = item
    return key, _grade_blind_patch_strict(tk, mp)


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 10 (V21) Fresh Disjoint Blind25 End-to-End Evaluation")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=STAGE_DIR)
    ap.add_argument("--summary-out", type=Path, default=Path("v21_release/v21_blind25_summary.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    t_all = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = man["tasks"]
    t9.validate_manifest_tasks(tasks)
    by_id = {t["instance_id"]: t for t in tasks}
    clean_by_id = {t["instance_id"]: t9.sanitize_for_selection(t, [])[0] for t in tasks}

    p1_path = args.out_dir / "blind25_pass1_s1v2.jsonl"
    routes_path = args.out_dir / "blind25_frozen_routes.json"
    s4_path = args.out_dir / "blind25_pass2_s4.jsonl"
    p2a_path = args.out_dir / "blind25_pass2_plan2v2_A.jsonl"
    frozen_sel_path = args.out_dir / "blind25_frozen_selections.json"

    guard = (
        None
        if args.score_only
        else t2.SyncGpuGuard(
            card_index=1,
            expected_pci_slot="0000:03:00.0",
            min_vram_free_mib=1900.0,
            junction_pause_c=89.0,
            junction_abort_c=98.0,
            mem_pause_c=92.0,
        )
    )
    if guard is not None:
        print(f"[blind25 Preflight] PCI=0000:03:00.0 snap={guard.wait_if_hot()}", flush=True)

    # === PHASE 1: Pass 1 (S1-v2 minimal) on ALL 25 tasks (strictly zero-leakage, NO grading!) ===
    p1_map = t4.load_jsonl_map(p1_path) if (args.resume or args.score_only) else {}
    if not args.score_only:
        if not args.resume and p1_path.exists():
            p1_path.unlink()
        assert guard is not None
        for idx, t in enumerate(tasks, 1):
            iid = t["instance_id"]
            if iid in p1_map:
                print(f"[Pass1 {idx:02d}/{len(tasks)}] RESUME {iid} patch={p1_map[iid]['patch_chars']}B steps={p1_map[iid]['steps']}", flush=True)
                continue
            print(f"[Pass1 {idx:02d}/{len(tasks)}] RUN {iid} ({t['repo']}, {t['difficulty']}) ...", flush=True)
            rec = run_blind_single_stage_episode(
                clean_by_id[iid],
                arm="blind_p1_s1v2",
                effort="minimal",
                max_steps=40,
                nudge_step=16,
                urgent_step=26,
                seed_offset=0,
                guard=guard,
            )
            with p1_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            p1_map[iid] = rec
            print(
                f"[Pass1 {idx:02d}/{len(tasks)}] DONE {iid} steps={rec['steps']} patch={rec['patch_chars']}B "
                f"repros={len(rec['repro_scripts'])} wall={rec['wall_s']}s E={rec['gpu']['est_energy_j']}J",
                flush=True,
            )

    # === PHASE 2: Freeze Zero-Leakage Pass-1 Routing Table BEFORE Pass 2 or Grading ===
    if routes_path.exists() and (args.resume or args.score_only):
        routes_map = json.loads(routes_path.read_text(encoding="utf-8"))
    else:
        print(f"\n[Phase 2] Computing zero-leakage Pass-1 routes on CPU (workers={args.workers})...", flush=True)
        routes_map = {}

        def _rt_one(iid: str) -> tuple[str, dict[str, Any]]:
            return iid, route_pass1_zero_leakage(clean_by_id[iid], p1_map[iid])

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for iid, rrec in ex.map(_rt_one, [t["instance_id"] for t in tasks]):
                routes_map[iid] = rrec
        routes_path.write_text(json.dumps(routes_map, indent=2) + "\n", encoding="utf-8")

    escalated_ids = [t["instance_id"] for t in tasks if routes_map[t["instance_id"]]["escalate"]]
    accepted_ids = [t["instance_id"] for t in tasks if not routes_map[t["instance_id"]]["escalate"]]
    print(f"[Phase 2 FROZEN] accept_pass1={len(accepted_ids)}/{len(tasks)} | escalate_pass2={len(escalated_ids)}/{len(tasks)}", flush=True)
    for iid in [t["instance_id"] for t in tasks]:
        rr = routes_map[iid]
        print(f"  route {iid:30s}: {rr['route']:14s} reasons={rr['reasons']} base_pass={rr['base_passing_tests_count']} repro={rr['p1_valid_repros_passed']}/{rr['valid_repros_total']}", flush=True)

    # === PHASE 3: Pass 2 (blind_s4 + blind_plan2v2_A) ONLY on zero-leakage escalated tasks ===
    s4_map = t4.load_jsonl_map(s4_path) if (args.resume or args.score_only) else {}
    p2a_map = t4.load_jsonl_map(p2a_path) if (args.resume or args.score_only) else {}
    if not args.score_only:
        assert guard is not None
        if not args.resume:
            for p in (s4_path, p2a_path):
                if p.exists():
                    p.unlink()
        for idx, iid in enumerate(escalated_ids, 1):
            if iid not in s4_map:
                print(f"[Pass2 S4 {idx:02d}/{len(escalated_ids)}] RUN {iid} ...", flush=True)
                rec = run_blind_single_stage_episode(
                    clean_by_id[iid],
                    arm="blind_s4",
                    effort="high",
                    max_steps=40,
                    nudge_step=16,
                    urgent_step=26,
                    forced_edit_step1=32,
                    forced_edit_step2=36,
                    seed_offset=300,
                    guard=guard,
                )
                with s4_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                s4_map[iid] = rec
                print(f"[Pass2 S4 {idx:02d}/{len(escalated_ids)}] DONE {iid} steps={rec['steps']} patch={rec['patch_chars']}B wall={rec['wall_s']}s E={rec['gpu']['est_energy_j']}J", flush=True)

            if iid not in p2a_map:
                print(f"[Pass2 Plan2v2_A {idx:02d}/{len(escalated_ids)}] RUN {iid} ...", flush=True)
                rec2 = run_blind_plan2v2_episode(
                    clean_by_id[iid],
                    arm="blind_plan2v2_A",
                    seed_offset=900,
                    guard=guard,
                )
                with p2a_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec2) + "\n")
                p2a_map[iid] = rec2
                print(f"[Pass2 Plan2v2_A {idx:02d}/{len(escalated_ids)}] DONE {iid} s1={rec2['stage1_steps']} s2={rec2['steps']} patch={rec2['patch_chars']}B wall={rec2['wall_s']}s E={rec2['gpu']['est_energy_j']}J", flush=True)

    # === PHASE 4: Freeze Track 1A CPU-Only Selections BEFORE Independent Grading ===
    print(f"\n[Phase 4] Freezing Track 1A CPU-only policy selections (1C excluded)...", flush=True)
    sel_work = [
        (clean_by_id[t["instance_id"]], p1_map[t["instance_id"]], s4_map.get(t["instance_id"]), p2a_map.get(t["instance_id"]), routes_map[t["instance_id"]])
        for t in tasks
    ]
    frozen_sel: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for iid, fmap in ex.map(_select_policies_for_task, sel_work):
            frozen_sel[iid] = fmap
    # Save sanitized frozen decisions (hashes + selected_arm, without raw patches)
    sanitized_frozen = {
        iid: {pol: {k: v for k, v in pinfo.items() if k != "model_patch"} for pol, pinfo in fmap.items()}
        for iid, fmap in frozen_sel.items()
    }
    frozen_sel_path.write_text(json.dumps(sanitized_frozen, indent=2) + "\n", encoding="utf-8")

    # === PHASE 5: Independent Post-Freeze Strict Grading (SKIP != PASS) ===
    print(f"\n[Phase 5] Running independent strict post-freeze grading on CPU...", flush=True)
    # Deduplicate grading by (iid, patch_sha) so identical patches are graded once cleanly
    grade_jobs: dict[tuple[str, str], tuple[dict[str, Any], str]] = {}
    for t in tasks:
        iid = t["instance_id"]
        for rec in (p1_map.get(iid), s4_map.get(iid), p2a_map.get(iid)):
            if rec is None:
                continue
            mp = rec.get("model_patch") or ""
            h = hashlib.sha256(mp.encode("utf-8")).hexdigest()[:16] if mp.strip() else "EMPTY"
            grade_jobs.setdefault((iid, h), (t, mp))
        for pol, pinfo in frozen_sel[iid].items():
            mp = pinfo.get("model_patch") or ""
            h = hashlib.sha256(mp.encode("utf-8")).hexdigest()[:16] if mp.strip() else "EMPTY"
            grade_jobs.setdefault((iid, h), (t, mp))

    grades: dict[tuple[str, str], dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for key, gres in ex.map(_grade_one_job, list(grade_jobs.items())):
            grades[key] = gres

    def _is_resolved(iid: str, patch_txt: str) -> bool:
        h = hashlib.sha256(patch_txt.encode("utf-8")).hexdigest()[:16] if (patch_txt or "").strip() else "EMPTY"
        return bool(grades[(iid, h)]["resolved"])

    policy_names = [
        "pass1_only",
        "routed_s4_overwrite",
        "routed_s4_track1a",
        "routed_plan2v2_A_track1a",
        "routed_compact_2arm_track1a",
    ]
    pol_maps: dict[str, dict[str, bool]] = {p: {} for p in policy_names}
    oracle_routed_map: dict[str, bool] = {}
    for t in tasks:
        iid = t["instance_id"]
        for p in policy_names:
            pol_maps[p][iid] = _is_resolved(iid, frozen_sel[iid][p]["model_patch"])
        # Oracle among actually-available patches for this task (Pass1 + any escalated Pass2 arms)
        avail_patches = [p1_map[iid].get("model_patch") or ""]
        if iid in s4_map:
            avail_patches.append(s4_map[iid].get("model_patch") or "")
        if iid in p2a_map:
            avail_patches.append(p2a_map[iid].get("model_patch") or "")
        oracle_routed_map[iid] = any(_is_resolved(iid, mp) for mp in avail_patches)

    # Router diagnostics (post-freeze!)
    p1_true_pass = [iid for iid, ok in pol_maps["pass1_only"].items() if ok]
    p1_true_fail = [iid for iid, ok in pol_maps["pass1_only"].items() if not ok]
    router_diag = {
        "pass1_true_passes": len(p1_true_pass),
        "pass1_true_misses": len(p1_true_fail),
        "accepted_count": len(accepted_ids),
        "escalated_count": len(escalated_ids),
        "pass1_passes_correctly_accepted": sum(1 for iid in p1_true_pass if not routes_map[iid]["escalate"]),
        "pass1_passes_false_escalated": sum(1 for iid in p1_true_pass if routes_map[iid]["escalate"]),
        "pass1_misses_correctly_escalated": sum(1 for iid in p1_true_fail if routes_map[iid]["escalate"]),
        "pass1_misses_false_accepted": sum(1 for iid in p1_true_fail if not routes_map[iid]["escalate"]),
    }

    # Energy accounting (kJ)
    p1_e_kj = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in p1_map.values()) / 1000.0
    s4_e_kj = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in s4_map.values()) / 1000.0
    p2a_e_kj = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in p2a_map.values()) / 1000.0
    pol_energy_kj = {
        "pass1_only": p1_e_kj,
        "routed_s4_overwrite": p1_e_kj + s4_e_kj,
        "routed_s4_track1a": p1_e_kj + s4_e_kj,
        "routed_plan2v2_A_track1a": p1_e_kj + p2a_e_kj,
        "routed_compact_2arm_track1a": p1_e_kj + s4_e_kj + p2a_e_kj,
    }

    policy_summaries: dict[str, Any] = {}
    for p in policy_names:
        k = sum(1 for v in pol_maps[p].values() if v)
        gains = [iid for iid in p1_true_fail if pol_maps[p][iid]]
        regs = [iid for iid in p1_true_pass if not pol_maps[p][iid]]
        ekj = round(pol_energy_kj[p], 2)
        policy_summaries[p] = {
            **t7._wilson_dict(k, len(tasks)),
            "rescues_of_p1_misses": len(gains),
            "regressions_on_p1_passes": len(regs),
            "gained_ids": gains,
            "regressed_ids": regs,
            "paired_mcnemar_vs_pass1": t3.paired_mcnemar(pol_maps["pass1_only"], pol_maps[p]),
            "total_energy_kj": ekj,
            "kj_per_solve": round(ekj / max(1, k), 2),
        }

    k_ora = sum(1 for v in oracle_routed_map.values() if v)
    summary = {
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "dataset": {
            "name": man["name"],
            "total": len(tasks),
            "disjoint_from": man["disjoint_from"],
            "by_repo": man["by_repo"],
            "by_difficulty": man["by_difficulty"],
        },
        "zero_leakage_end_to_end": True,
        "selector": "Track 1A CPU-only (Component 1C excluded per negative verdict)",
        "elapsed_s": round(time.monotonic() - t_all, 2),
        "gpu_guard_summary": guard.summary() if guard is not None else None,
        "router_diagnostics": router_diag,
        "oracle_within_routed_arms": t7._wilson_dict(k_ora, len(tasks)),
        "policies": policy_summaries,
        "paired_mcnemar_compact2arm_vs_routed_s4": t3.paired_mcnemar(
            pol_maps["routed_s4_track1a"], pol_maps["routed_compact_2arm_track1a"]
        ),
        "per_task": [
            {
                "instance_id": t["instance_id"],
                "repo": t["repo"],
                "difficulty": t["difficulty"],
                "route": routes_map[t["instance_id"]]["route"],
                "route_reasons": routes_map[t["instance_id"]]["reasons"],
                "pass1_resolved": pol_maps["pass1_only"][t["instance_id"]],
                "s4_overwrite_resolved": pol_maps["routed_s4_overwrite"][t["instance_id"]],
                "s4_track1a_resolved": pol_maps["routed_s4_track1a"][t["instance_id"]],
                "plan2v2_A_track1a_resolved": pol_maps["routed_plan2v2_A_track1a"][t["instance_id"]],
                "compact_2arm_track1a_arm": frozen_sel[t["instance_id"]]["routed_compact_2arm_track1a"]["selected_arm"],
                "compact_2arm_track1a_resolved": pol_maps["routed_compact_2arm_track1a"][t["instance_id"]],
                "oracle_routed_resolved": oracle_routed_map[t["instance_id"]],
            }
            for t in tasks
        ],
    }

    out_stage = args.out_dir / "v21_blind25_summary.json"
    out_stage.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== BLIND25 END-TO-END ZERO-LEAKAGE SUMMARY ===", flush=True)
    print("Router:", json.dumps(router_diag, indent=2), flush=True)
    for p, ps in policy_summaries.items():
        print(
            f"  {p:28s}: {ps['resolved']:2d}/{ps['total']} ({ps['rate_pct']:5.1f}%, "
            f"+{ps['rescues_of_p1_misses']}/-{ps['regressions_on_p1_passes']}, "
            f"p={ps['paired_mcnemar_vs_pass1']['mcnemar_exact_p']:.4f}, "
            f"E={ps['total_energy_kj']:6.1f} kJ, {ps['kj_per_solve']:5.2f} kJ/solve)",
            flush=True,
        )
    print(f"  {'oracle_within_routed_arms':28s}: {k_ora:2d}/{len(tasks)} ({round(k_ora/len(tasks)*100, 1)}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
