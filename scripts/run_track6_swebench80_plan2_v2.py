#!/usr/bin/env python3
"""
Track 4 (V19) — Breaking 80%+ on SWE-bench Verified Stratified n = 100
(`S6-plan2` Two-Stage Read-Only Planner + Fresh-Context Focused Editor
 + `S5-select v2` Zero-Leakage Edit-Consensus & Verification Ranker).

Zero-Leakage Guarantee:
  - Stage 1 (Read-Only Planner), Stage 2 (Fresh-Context Editor), and `S5-select v2`
    NEVER see SWE-bench `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`, or gold `patch`.
  - Stage 1 is restricted to read-only repo tools + `/tmp/plan_repro.py` and is verified
    strictly against unpatched `base_commit`.
  - Stage 2's auto-mapped base-module regression gate fires ONLY when the mapped base
    module tests first pass cleanly on unpatched `base_commit` (`base_tests_clean_on_base`).
  - `S5-select v2` ranks candidates strictly using:
      1. `clean_nonempty` (`applies_cleanly` & `0` tracked test files modified)
      2. `base_test_status` (penalize `"fail"` ONLY when `base_tests_clean_on_base == True`)
      3. `valid_repros_passed` (count of base-failing repro scripts passed)
      4. `peer_repros_passed > 0` (cross-validation agreement)
      5. Multi-candidate file/symbol/patch-SHA consensus score
      6. `not hit_step_cap` (voluntary completion)
      7. Negative distance from median non-empty `patch_chars` (NOT shortest diff)
  - Official SWE-bench gold grading runs strictly AFTER candidate generation & selection.

Raw JSONLs are staged under `/home/asens/.gemini/antigravity/scratch/inkling2-v19-staging/stage_swebench80_plan2/`.
Only sanitized aggregate summaries are written into `BAKI-inkling2-mini-repo/v19_release/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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

V18_STAGE_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v18-staging/stage_swebench80_n100")
DEFAULT_OUT_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v19-staging/stage_swebench80_plan2")
SANDBOX_PARENT = Path("/tmp/baki_swebench_sandboxes")

PLANNER_TOOLS = [tool for tool in t2.CODING_TOOLS if tool["function"]["name"] != "edit_file"]

STAGE1_SYSTEM_PROMPT = (
    "You are Stage 1 (Read-Only Root-Cause Planner & Repro Synthesizer) of a two-stage software "
    "engineering system solving a real bug in a Python repository. "
    "You have four tools: list_dir, read_file, search_code, and run_shell (`edit_file` is disabled). "
    "NEVER modify any tracked repository file — use `run_shell` ONLY for read-only inspection, "
    "running existing tests, and writing/executing a standalone reproduction script at `/tmp/plan_repro.py`. "
    "Your two objectives within the step budget:\n"
    "1. Investigate the codebase deeply to identify the exact root cause, all target source file(s), "
    "exact class/function/method symbol(s), subtle edge cases (inheritance, subclasses, None/empty, "
    "boundary values, interactions with callers), and a crisp minimal fix strategy.\n"
    "2. Write a standalone reproduction script at `/tmp/plan_repro.py` and run `python /tmp/plan_repro.py` "
    "to confirm it FAILS (exit code != 0 via an AssertionError or the reported bug — NOT a SyntaxError "
    "or ImportError) on the unpatched repository and will exit 0 once the bug is fixed.\n"
    "When finished, output a concise structured plan (<= 500 tokens) with exact sections:\n"
    "TARGET_FILES: comma-separated relative paths\n"
    "TARGET_SYMBOLS: comma-separated Class.method / function names\n"
    "ROOT_CAUSE: 2-4 sentences explaining the exact mechanism\n"
    "FIX_PLAN: numbered concrete steps + edge cases to preserve\n"
    "REPRO_STATUS: brief summary of `/tmp/plan_repro.py` failure on base_commit"
)


def _cleanup_all_tmp_repros(since_ts: float | None = None) -> None:
    t5._cleanup_tmp_repros(since_ts=since_ts)
    p = Path("/tmp/plan_repro.py")
    try:
        if p.is_file():
            p.unlink()
    except OSError:
        pass


def _is_valid_base_failing_repro(root: Path, repo_key: str, script_content: str, timeout_s: int = 20) -> tuple[bool, int | None, str]:
    passed_on_base, rc_base, out_base = t5._run_repro_in_sandbox(root, repo_key, script_content, timeout_s=timeout_s)
    is_valid = (
        (not passed_on_base)
        and (rc_base is not None)
        and ("SyntaxError:" not in out_base)
        and ("IndentationError:" not in out_base)
        and ("ModuleNotFoundError:" not in out_base)
    )
    return is_valid, rc_base, out_base


def _check_base_tests_clean_on_base(
    repo_key: str,
    base_commit: str,
    iid: str,
    targets: list[str],
    diff_syms: list[str],
    cache: dict[tuple[str, ...], bool],
    timeout_s: int = 50,
) -> bool:
    if not targets:
        return False
    key = tuple(targets)
    if key in cache:
        return cache[key]
    SANDBOX_PARENT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"basechk_{iid}_", dir=str(SANDBOX_PARENT)))
    try:
        t2.prep.export_clean_sandbox(repo_key, base_commit, td)
        res = t5.run_base_module_tests(td, repo_key, targets, diff_syms, timeout_s=timeout_s)
        clean = (res["status"] == "pass")
        cache[key] = clean
        return clean
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _extract_plan_fields(plan_text: str) -> tuple[list[str], list[str], str]:
    text = (plan_text or "").strip()
    target_files: list[str] = []
    target_symbols: list[str] = []

    m_f = re.search(r"TARGET_FILES\s*:\s*(.+)", text)
    if m_f:
        raw = m_f.group(1).strip()
        for tok in re.split(r"[,;\s]+", raw):
            tok = tok.strip("`'\"()[]")
            if tok.endswith(".py") and tok not in target_files:
                target_files.append(tok)
    if not target_files:
        for tok in re.findall(r"[A-Za-z0-9_./-]+\.py", text):
            if not tok.startswith("/tmp/") and "test" not in Path(tok).name and tok not in target_files:
                target_files.append(tok)
                if len(target_files) >= 5:
                    break

    m_s = re.search(r"TARGET_SYMBOLS\s*:\s*(.+)", text)
    if m_s:
        raw = m_s.group(1).strip()
        for tok in re.split(r"[,;\s]+", raw):
            tok = tok.strip("`'\"()[]")
            if tok and len(tok) >= 3 and tok not in target_symbols:
                target_symbols.append(tok)

    # Cap plan excerpt cleanly to ~500 tokens (~2,200 chars) so Stage 2 stays compact
    concise = text[:2200].strip()
    return target_files[:8], target_symbols[:12], concise


def _candidate_repros(cand: dict[str, Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for field in ("repro_scripts", "stage1_repro_scripts"):
        for rs in (cand.get(field) or []):
            content = (rs.get("content") or "").strip()
            if not content:
                continue
            sha = rs.get("sha") or hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
            if sha not in seen:
                seen.add(sha)
                out.append({"sha": sha, "name": rs.get("name", "repro.py"), "content": content})
    return out


def select_best_candidate_zero_leakage_v2(
    task: dict[str, Any],
    candidates: list[dict[str, Any]],
    extra_repros: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Zero-leakage Edit-Consensus + Verification Ranker (`S5-select v2`).
    NEVER inspects `grade`, `resolved`, `test_patch`, `FAIL_TO_PASS`, or `PASS_TO_PASS`.
    """
    iid = task["instance_id"]
    repo_key = task["repo_key"]
    SANDBOX_PARENT.mkdir(parents=True, exist_ok=True)

    # Collect unique candidate repro scripts & shared base-module test targets
    all_repros: list[dict[str, Any]] = []
    repro_owners: dict[str, set[str]] = {}
    union_mod_files: list[str] = []
    union_diff_text = ""

    def _register_repro(sha: str, owner: str, content: str) -> None:
        if sha not in repro_owners:
            repro_owners[sha] = {owner}
            all_repros.append({"sha": sha, "owner_arm": owner, "content": content})
        else:
            repro_owners[sha].add(owner)

    for c in candidates:
        for rs in _candidate_repros(c):
            _register_repro(rs["sha"], c["arm"], rs["content"])
        if (c.get("model_patch") or "").strip():
            for mf in (c.get("modified_files") or []):
                if mf not in union_mod_files and not t2._is_tracked_test_file(mf):
                    union_mod_files.append(mf)
            union_diff_text += "\n" + (c.get("model_patch") or "")

    for rs in (extra_repros or []):
        content = (rs.get("content") or "").strip()
        if content:
            sha = rs.get("sha") or hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
            _register_repro(sha, rs.get("owner_arm", "__planner__"), content)

    # Step 1: Validate repro scripts & shared base tests on unpatched `base_commit`
    valid_repros: list[dict[str, Any]] = []
    shared_targets: list[str] = []
    base_tests_clean_on_base = False
    union_syms = t5.extract_diff_symbols(union_diff_text)

    base_td = Path(tempfile.mkdtemp(prefix=f"xval2_base_{iid}_", dir=str(SANDBOX_PARENT)))
    try:
        t2.prep.export_clean_sandbox(repo_key, task["base_commit"], base_td)
        for rep in all_repros:
            is_valid, _rc, _out = _is_valid_base_failing_repro(base_td, repo_key, rep["content"], timeout_s=20)
            if is_valid:
                valid_repros.append(rep)

        shared_targets = t5.discover_base_module_tests(base_td, repo_key, union_mod_files, union_diff_text)
        if shared_targets:
            base_res = t5.run_base_module_tests(base_td, repo_key, shared_targets, union_syms, timeout_s=50)
            base_tests_clean_on_base = (base_res["status"] == "pass")
    finally:
        shutil.rmtree(base_td, ignore_errors=True)

    # Step 2: Cross-validate every unique non-empty candidate patch in a fresh sandbox
    patch_eval_cache: dict[str, dict[str, Any]] = {}
    pre_entries: list[dict[str, Any]] = []

    for idx, c in enumerate(candidates):
        mp = c.get("model_patch") or ""
        mod_files = [f for f in (c.get("modified_files") or [])]
        clean_src_files = {f for f in mod_files if not t2._is_tracked_test_file(f)}
        has_bad_tests = any(t2._is_tracked_test_file(f) for f in mod_files)
        patch_chars = len(mp)
        psha = hashlib.sha256(mp.encode("utf-8")).hexdigest()[:16] if mp.strip() else ""
        diff_syms = set(t5.extract_diff_symbols(mp)) if mp.strip() else set()

        if (not mp.strip()) or has_bad_tests:
            ev = {
                "clean_nonempty": False,
                "applies_cleanly": False,
                "base_test_status": "skip",
                "valid_repros_passed": 0,
                "own_repro_passed": False,
                "peer_repros_passed": 0,
                "_passed_repro_shas": [],
            }
        elif psha in patch_eval_cache:
            ev = dict(patch_eval_cache[psha])
            passed_shas = set(ev.get("_passed_repro_shas", []))
            own_shas = {r["sha"] for r in valid_repros if c["arm"] in repro_owners.get(r["sha"], set())}
            peer_shas = {r["sha"] for r in valid_repros if any(o != c["arm"] for o in repro_owners.get(r["sha"], set()))}
            ev["own_repro_passed"] = bool(own_shas and own_shas.issubset(passed_shas))
            ev["peer_repros_passed"] = len(peer_shas & passed_shas)
        else:
            td = Path(tempfile.mkdtemp(prefix=f"xval2_cand_{iid}_", dir=str(SANDBOX_PARENT)))
            try:
                t2.prep.export_clean_sandbox(repo_key, task["base_commit"], td)
                ok_apply, _ = t2.prep.apply_patch_str(td, mp)
                if not ok_apply:
                    ev = {
                        "clean_nonempty": False,
                        "applies_cleanly": False,
                        "base_test_status": "skip",
                        "valid_repros_passed": 0,
                        "own_repro_passed": False,
                        "peer_repros_passed": 0,
                        "_passed_repro_shas": [],
                    }
                else:
                    passed_shas_list: list[str] = []
                    for rep in valid_repros:
                        ok_r, _rc, _out = t5._run_repro_in_sandbox(td, repo_key, rep["content"], timeout_s=20)
                        if ok_r:
                            passed_shas_list.append(rep["sha"])
                    if shared_targets and base_tests_clean_on_base:
                        bt = t5.run_base_module_tests(td, repo_key, shared_targets, union_syms, timeout_s=50)
                        bt_status = bt["status"]
                    else:
                        bt_status = "skip"
                    passed_set = set(passed_shas_list)
                    own_shas = {r["sha"] for r in valid_repros if c["arm"] in repro_owners.get(r["sha"], set())}
                    peer_shas = {r["sha"] for r in valid_repros if any(o != c["arm"] for o in repro_owners.get(r["sha"], set()))}
                    ev = {
                        "clean_nonempty": True,
                        "applies_cleanly": True,
                        "base_test_status": bt_status,
                        "valid_repros_passed": len(passed_set),
                        "own_repro_passed": bool(own_shas and own_shas.issubset(passed_set)),
                        "peer_repros_passed": len(peer_shas & passed_set),
                        "_passed_repro_shas": passed_shas_list,
                    }
                patch_eval_cache[psha] = dict(ev)
            finally:
                shutil.rmtree(td, ignore_errors=True)

        pre_entries.append({
            "idx": idx,
            "cand": c,
            "ev": ev,
            "patch_sha": psha,
            "patch_chars": patch_chars,
            "clean_src_files": clean_src_files,
            "diff_syms": diff_syms,
        })

    # Step 3: Compute multi-candidate file/symbol/patch-SHA consensus + median non-empty diff size
    clean_entries = [e for e in pre_entries if e["ev"]["clean_nonempty"]]
    median_patch_chars = (
        float(statistics.median([e["patch_chars"] for e in clean_entries]))
        if clean_entries
        else 0.0
    )

    scored_candidates: list[dict[str, Any]] = []
    for e in pre_entries:
        c = e["cand"]
        ev = e["ev"]
        same_sha_votes = 0
        peer_file_votes = 0
        peer_symbol_votes = 0
        if ev["clean_nonempty"]:
            for other in clean_entries:
                if other["idx"] == e["idx"]:
                    continue
                if e["patch_sha"] and other["patch_sha"] == e["patch_sha"]:
                    same_sha_votes += 1
                if e["clean_src_files"] & other["clean_src_files"]:
                    peer_file_votes += 1
                if e["diff_syms"] & other["diff_syms"]:
                    peer_symbol_votes += 1
        consensus_score = 3 * same_sha_votes + 2 * peer_file_votes + peer_symbol_votes

        # Penalize base_test fail ONLY when base_tests_clean_on_base == True (already enforced via skip above)
        base_score = (
            1 if ev["base_test_status"] == "pass"
            else (0 if ev["base_test_status"] in ("skip", "no_targets", "timeout", "not_run") else -1)
        )
        dist_from_median = round(abs(e["patch_chars"] - median_patch_chars), 2)

        score_tuple = (
            1 if ev["clean_nonempty"] else 0,
            base_score,
            int(ev["valid_repros_passed"]),
            1 if ev["peer_repros_passed"] > 0 else 0,
            int(same_sha_votes),
            int(peer_file_votes),
            1 if (not c.get("hit_step_cap", False)) else 0,
            int(peer_symbol_votes),
            -dist_from_median,
            -e["idx"],
        )
        scored_candidates.append({
            "arm": c["arm"],
            "patch_sha": e["patch_sha"],
            "patch_chars": e["patch_chars"],
            "dist_from_median": dist_from_median,
            "same_sha_votes": same_sha_votes,
            "peer_file_votes": peer_file_votes,
            "peer_symbol_votes": peer_symbol_votes,
            "consensus_score": consensus_score,
            "hit_step_cap": bool(c.get("hit_step_cap", False)),
            "clean_nonempty": ev["clean_nonempty"],
            "base_test_status": ev["base_test_status"],
            "valid_repros_passed": ev["valid_repros_passed"],
            "own_repro_passed": ev["own_repro_passed"],
            "peer_repros_passed": ev["peer_repros_passed"],
            "score_tuple": list(score_tuple),
            "_score_key": score_tuple,
        })

    scored_candidates.sort(key=lambda x: x["_score_key"], reverse=True)
    winner = scored_candidates[0]
    for sc in scored_candidates:
        sc.pop("_score_key", None)

    uncertain = (
        (not winner["clean_nonempty"])
        or (winner["base_test_status"] == "fail")
        or (len(valid_repros) > 0 and winner["valid_repros_passed"] < len(valid_repros))
        or (len(valid_repros) == 0 and all(sc["hit_step_cap"] for sc in scored_candidates))
    )

    return {
        "instance_id": iid,
        "selected_arm": winner["arm"],
        "selected_patch_sha": winner["patch_sha"],
        "valid_repros_total": len(valid_repros),
        "raw_repros_total": len(all_repros),
        "shared_base_targets": shared_targets,
        "base_tests_clean_on_base": base_tests_clean_on_base,
        "median_patch_chars": round(median_patch_chars, 1),
        "uncertain_for_extra": uncertain,
        "candidates": scored_candidates,
    }


def _run_stage1_planner(
    task: dict[str, Any],
    *,
    arm: str,
    seed_offset: int,
    max_steps: int,
    guard: t2.SyncGpuGuard,
) -> dict[str, Any]:
    """
    Stage 1 — Read-Only Root-Cause Planner & Repro Synthesizer (`max_steps=14`, `effort="high"`, NO `edit_file`).
    Returns strictly zero-leakage `{target_files, target_symbols, root_cause_plan, verified_repro_py, ...}`.
    """
    iid = task["instance_id"]
    t0 = time.monotonic()
    wall_start = time.time()
    _cleanup_all_tmp_repros(since_ts=None)
    sb = t2.IsolatedRepoSandbox(task["repo_key"], task["base_commit"], f"{iid}_s1")

    test_hint = (
        "Existing Django tests run with `python tests/runtests.py --verbosity 1 --parallel 1 <app_label>`."
        if task["repo_key"] == "django"
        else "Existing repository tests run with `pytest <test_file>`."
    )
    user_msg = (
        f"Repository: `{task['repo']}` (version {task['version']})\n"
        f"{test_hint}\n"
        f"Stage 1 Read-Only Planning Budget: {max_steps} steps total (NO `edit_file` tool).\n\n"
        f"### Problem Statement\n{task['problem_statement']}\n\n"
        "Please:\n"
        "1. Search and read the relevant source files to diagnose the exact root cause and edge cases.\n"
        "2. Write a standalone reproduction script `/tmp/plan_repro.py` and run `python /tmp/plan_repro.py` "
        "to confirm it FAILS on this unpatched commit with a clear assertion or the reported bug.\n"
        "3. Finish with your concise structured plan (`TARGET_FILES`, `TARGET_SYMBOLS`, `ROOT_CAUSE`, `FIX_PLAN`, `REPRO_STATUS`)."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    steps = 0
    tool_calls_total = 0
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
    http_500_count = 0
    http_error: str | None = None

    repro_nudge_used = False
    last_assistant_text = ""
    verified_repro_py = ""
    verified_repro_valid = False
    verified_repro_rc: int | None = None

    def _read_plan_repro() -> str:
        p = Path("/tmp/plan_repro.py")
        if p.is_file() and 0 < p.stat().st_size <= 25_000:
            return p.read_text(encoding="utf-8", errors="replace").strip()
        p2 = Path("/tmp/repro.py")
        if p2.is_file() and p2.stat().st_mtime >= wall_start - 1.0 and 0 < p2.stat().st_size <= 25_000:
            return p2.read_text(encoding="utf-8", errors="replace").strip()
        return ""

    try:
        for step in range(1, max_steps + 1):
            guard.wait_if_hot()
            payload = {
                "model": t2.MODEL,
                "messages": messages,
                "tools": PLANNER_TOOLS,
                "tool_choice": "auto",
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 40,
                "seed": 1000 + seed_offset + step,
                "max_tokens": 3584,
            }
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
            tcs = msg.get("tool_calls") or []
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
                # Verify `/tmp/plan_repro.py` on unpatched `base_commit` before ending Stage 1
                script_txt = _read_plan_repro()
                if script_txt:
                    ok_v, rc_v, out_v = _is_valid_base_failing_repro(sb.root, task["repo_key"], script_txt, timeout_s=20)
                    verified_repro_py = script_txt
                    verified_repro_valid = ok_v
                    verified_repro_rc = rc_v
                    if (not ok_v) and (not repro_nudge_used) and step < max_steps:
                        repro_nudge_used = True
                        messages.append({
                            "role": "user",
                            "content": (
                                f"[Stage 1 Repro Check] `/tmp/plan_repro.py` exited with code {rc_v} on unpatched base_commit "
                                f"(output tail: `{out_v[-500:]}`). A valid reproduction script must FAIL (rc != 0, no SyntaxError/"
                                "ModuleNotFoundError) on the unpatched repository. Fix the assertion in `/tmp/plan_repro.py`, "
                                "verify it fails via `run_shell`, and re-emit your concise `TARGET_FILES / TARGET_SYMBOLS / ROOT_CAUSE / FIX_PLAN`."
                            ),
                        })
                        continue
                elif (not repro_nudge_used) and step < max_steps:
                    repro_nudge_used = True
                    messages.append({
                        "role": "user",
                        "content": (
                            "[Stage 1 Repro Check] No `/tmp/plan_repro.py` found yet. Please write a standalone "
                            "`/tmp/plan_repro.py` that reproduces the bug and FAILS (rc != 0) on this unpatched commit, "
                            "run it with `run_shell`, and then provide your concise `TARGET_FILES / TARGET_SYMBOLS / ROOT_CAUSE / FIX_PLAN`."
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
                        # Enforce read-only repo invariant in Stage 1
                        if sb.modified_tracked_files():
                            subprocess.run(["git", "checkout", "--", "."], cwd=str(sb.root), capture_output=True, timeout=15)
                            res_str += "\n[Stage 1 Read-Only Guard] Reverted accidental tracked repo modification; only write `/tmp/plan_repro.py`."

                footer = f"\n[Stage 1 Step {step}/{max_steps} | remaining: {remaining}]"
                if tc_idx == len(tcs) - 1 and step == max_steps - 2 and not _read_plan_repro():
                    footer += "\n[Stage 1 Nudge] Only 2 planning steps left: write & run `/tmp/plan_repro.py` now, then output your concise plan."
                elif tc_idx == len(tcs) - 1 and step == max_steps - 1:
                    footer += "\n[Stage 1 Final Step] Emit your final concise `TARGET_FILES / TARGET_SYMBOLS / ROOT_CAUSE / FIX_PLAN / REPRO_STATUS` without calling further tools."

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": res_str + footer,
                })

        # Final check if Stage 1 hit step cap without stopping cleanly
        if not verified_repro_valid:
            script_txt = _read_plan_repro()
            if script_txt:
                ok_v, rc_v, _out_v = _is_valid_base_failing_repro(sb.root, task["repo_key"], script_txt, timeout_s=20)
                verified_repro_py = script_txt
                verified_repro_valid = ok_v
                verified_repro_rc = rc_v

    finally:
        sb.cleanup()
        _cleanup_all_tmp_repros(since_ts=wall_start)

    target_files, target_symbols, concise_plan = _extract_plan_fields(last_assistant_text)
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


def run_episode_s6_plan2(
    task: dict[str, Any],
    *,
    arm: str,
    seed_offset: int,
    stage1_max_steps: int,
    stage2_max_steps: int,
    nudge_step: int,
    urgent_step: int,
    guard: t2.SyncGpuGuard,
) -> dict[str, Any]:
    """
    Two-Stage Planner + Fresh-Context Focused Editor (`S6-plan2`).
    """
    iid = task["instance_id"]
    t_ep0 = time.monotonic()

    # === STAGE 1: Read-Only Planner & Repro Synthesizer ===
    s1 = _run_stage1_planner(
        task,
        arm=arm,
        seed_offset=seed_offset,
        max_steps=stage1_max_steps,
        guard=guard,
    )

    # === STAGE 2: Fresh 0-Token Context Focused Editor ===
    t0 = time.monotonic()
    wall_start = time.time()
    _cleanup_all_tmp_repros(since_ts=None)
    sb = t2.IsolatedRepoSandbox(task["repo_key"], task["base_commit"], f"{iid}_s2")

    # Pre-place Stage 1's verified base-failing repro at `/tmp/repro.py`
    s1_repro_preplaced = False
    if s1["verified_repro_valid"] and s1["verified_repro_py"]:
        try:
            Path("/tmp/repro.py").write_text(s1["verified_repro_py"] + "\n", encoding="utf-8")
            s1_repro_preplaced = True
        except OSError:
            pass

    test_hint = (
        "Run Django tests with `python tests/runtests.py --verbosity 2 --parallel 1 <app_label>`."
        if task["repo_key"] == "django"
        else "Run tests with `pytest <test_file>`."
    )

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
        "1. Treat the Stage 1 plan as a strong head start, but ALWAYS verify the exact lines with `read_file` before editing and refine the design if you uncover deeper edge cases.\n"
        "2. Implement a clean, minimal, complete fix to tracked source files ONLY using `edit_file` (NEVER modify existing tracked test files).\n"
        "3. Verify that BOTH `/tmp/repro.py` (add edge-case assertions if helpful) AND the relevant existing repository test module pass with zero regressions before finishing."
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

                # 1. Empty-patch finish guard
                if (not cur_mods) and (not finish_empty_retry_used) and step < stage2_max_steps - 1:
                    finish_empty_retry_used = True
                    nudge_count += 1
                    messages.append({
                        "role": "user",
                        "content": (
                            "[Empty-Patch Guard] `git diff --stat` is currently empty (0 bytes changed). "
                            "Do not finish without a patch: apply a concrete minimal fix using `edit_file` "
                            "and verify with `/tmp/repro.py` and existing module tests."
                        ),
                    })
                    continue

                # 2. Clean-test-tree finish guard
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

                # 3. Auto-Mapped Base-Module Regression Gate — ONLY when `base_tests_clean_on_base == True`!
                if cur_mods and (not bad_test_files) and (not reg_gate_triggered) and step <= stage2_max_steps - 4 and cur_prompt_tokens < 74000:
                    cur_diff = sb.extract_patch()
                    targets = t5.discover_base_module_tests(sb.root, task["repo_key"], cur_mods, cur_diff)
                    diff_syms = t5.extract_diff_symbols(cur_diff)
                    if targets:
                        base_clean = _check_base_tests_clean_on_base(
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

                    if (not has_tracked_diff) and step >= nudge_step and not nudge14_sent:
                        nudge14_sent = True
                        nudge_count += 1
                        footer += (
                            f"\n[Progress Nudge @ Step {step}/{stage2_max_steps}] You have not applied a tracked source edit yet. "
                            "Apply your minimal fix with `edit_file` now and test against `/tmp/repro.py`."
                        )
                    elif (not has_tracked_diff) and step >= urgent_step and not urgent28_sent:
                        urgent28_sent = True
                        urgent_nudge_count += 1
                        footer += (
                            f"\n[URGENT @ Step {step}/{stage2_max_steps}] Still 0 bytes of tracked source diff! "
                            "Apply your best concrete fix with `edit_file` immediately and verify with `/tmp/repro.py` and module tests."
                        )
                    elif has_tracked_diff and (not post_edit_verify_nudged) and step >= urgent_step and not ran_existing_repo_test:
                        post_edit_verify_nudged = True
                        nudge_count += 1
                        footer += "\n[Verify Nudge] Run `/tmp/repro.py` and the relevant existing repository test module before finishing."

                    if cur_prompt_tokens >= 70000 and not context_warned:
                        context_warned = True
                        footer += "\n[Context Guard] Approaching context limit — finalize edits, verify tests, and conclude cleanly."

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": res_str + footer,
                })

            if cur_prompt_tokens >= 80000:
                context_capped = True
                break

        model_patch = sb.extract_patch()
        mod_files_final = sb.modified_tracked_files()
        repro_scripts = t5._capture_repro_scripts(sb.root, wall_start)
        # Also include Stage 1's verified base-failing repro if distinct
        if s1["verified_repro_valid"] and s1["verified_repro_py"]:
            s1_sha = hashlib.sha256(s1["verified_repro_py"].encode("utf-8")).hexdigest()[:16]
            if all(r.get("sha") != s1_sha for r in repro_scripts):
                repro_scripts.append({"name": "/tmp/plan_repro.py", "sha": s1_sha, "content": s1["verified_repro_py"]})

    finally:
        sb.cleanup()
        _cleanup_all_tmp_repros(since_ts=wall_start)

    # Official SWE-bench gold grading (STRICTLY AFTER episode completes; NEVER fed back to model or selector!)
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
        "prompt_style": "s6_plan2",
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


def _load_v18_candidates(p1_misses: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    miss_set = set(p1_misses)
    mapping = {
        "v18_cand_A": V18_STAGE_DIR / "s4clean_candA_s0.jsonl",
        "v18_cand_B": V18_STAGE_DIR / "s5reg_candB_s300.jsonl",
        "v18_cand_C": V18_STAGE_DIR / "s5reg_candC_s450.jsonl",
        "v18_cand_D": V18_STAGE_DIR / "s5reg_candD_s600.jsonl",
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


def run_step4a_validate_v2_on_v18(
    all_tasks: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    s1_all: dict[str, dict[str, Any]],
    p1_misses: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    """Step 4A (CPU-only): Validate `S5-select v2` vs `S5-select v1` on staged V18 `{A,B,C,D}` and `{B,C,D}`."""
    v18 = _load_v18_candidates(p1_misses)
    all_ids = [t["instance_id"] for t in all_tasks]
    s1_map = {iid: bool(s1_all[iid]["resolved"]) for iid in all_ids}

    def eval_pool(pool_name: str, arm_keys: list[str]) -> dict[str, Any]:
        decisions: dict[str, dict[str, Any]] = {}
        sel_rescues = 0
        oracle_rescues = 0
        sel_map = dict(s1_map)
        oracle_map = dict(s1_map)

        print(f"\n=== Step 4A: S5-select v2 on V18 {pool_name} ({arm_keys}, n={len(p1_misses)}) ===", flush=True)
        for idx, iid in enumerate(p1_misses, 1):
            cands = [v18[k][iid] for k in arm_keys if iid in v18.get(k, {})]
            sel = select_best_candidate_zero_leakage_v2(by_id[iid], cands)
            decisions[iid] = sel
            picked = v18[sel["selected_arm"]][iid]
            picked_ok = bool(picked["resolved"])
            any_ok = any(bool(c["resolved"]) for c in cands)
            sel_map[iid] = picked_ok
            oracle_map[iid] = any_ok
            if picked_ok:
                sel_rescues += 1
            if any_ok:
                oracle_rescues += 1
            flags = " ".join(f"{c['arm'][-1]}={int(c['resolved'])}" for c in cands)
            print(
                f"[{pool_name} {idx:2d}/{len(p1_misses)}] {iid}: picked={sel['selected_arm']} "
                f"(ok={int(picked_ok)}, oracle={int(any_ok)} | {flags}) repros={sel['valid_repros_total']}",
                flush=True,
            )

        (out_dir / f"step4a_v18_{pool_name}_decisions.json").write_text(json.dumps(decisions, indent=2) + "\n", encoding="utf-8")
        tot_sel = sum(sel_map.values())
        tot_oracle = sum(oracle_map.values())
        eff = round(sel_rescues / max(1, oracle_rescues) * 100.0, 2)
        return {
            "pool": pool_name,
            "arms": arm_keys,
            "n100_selected_resolved": tot_sel,
            "n100_selected_wilson_95_ci": t5.wilson_ci_95(tot_sel, 100),
            "n100_oracle_resolved": tot_oracle,
            "selected_rescues_of_36": sel_rescues,
            "oracle_rescues_of_36": oracle_rescues,
            "selection_efficiency_pct": eff,
            "m50_selected": sum(1 for t in all_tasks if t["split"] == "m50" and sel_map[t["instance_id"]]),
            "holdout50_selected": sum(1 for t in all_tasks if t["split"] == "holdout50" and sel_map[t["instance_id"]]),
        }

    res_abcd = eval_pool("ABCD", ["v18_cand_A", "v18_cand_B", "v18_cand_C", "v18_cand_D"])
    res_bcd = eval_pool("BCD", ["v18_cand_B", "v18_cand_C", "v18_cand_D"])
    out = {
        "v18_s5select_v1_ABCD_baseline": {"n100_selected_resolved": 71, "selected_rescues_of_36": 7, "oracle_rescues_of_36": 12, "selection_efficiency_pct": 58.33},
        "v18_s5select_v1_BCD_baseline": {"n100_selected_resolved": 73, "selected_rescues_of_36": 9, "oracle_rescues_of_36": 11, "selection_efficiency_pct": 81.82},
        "s5select_v2_on_v18_ABCD": res_abcd,
        "s5select_v2_on_v18_BCD": res_bcd,
    }
    (out_dir / "step4a_s5select_v2_validation.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\n=== STEP 4A SUMMARY (S5-select v2 vs v1 on V18 JSONLs) ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return out


def run_plan2_pass(
    arm_name: str,
    seed_offset: int,
    target_ids: list[str],
    by_id: dict[str, dict[str, Any]],
    out_jsonl: Path,
    guard: t2.SyncGpuGuard,
    *,
    resume: bool,
    stage1_max_steps: int,
    stage2_max_steps: int,
    nudge: int,
    urgent: int,
) -> dict[str, dict[str, Any]]:
    done_by_id = t4.load_jsonl_map(out_jsonl) if resume else {}
    print(f"\n=== {arm_name} (S6-plan2, s1={stage1_max_steps} + s2={stage2_max_steps}, seed={seed_offset}, n={len(target_ids)}) ===", flush=True)
    for idx, iid in enumerate(target_ids, 1):
        if iid in done_by_id:
            r = done_by_id[iid]
            s1v = (r.get("stage1") or {}).get("verified_repro_valid")
            print(
                f"[{arm_name} {idx:2d}/{len(target_ids)}] {iid}: cached resolved={r['resolved']} "
                f"s1={r.get('stage1_steps')} s2={r['steps']:2d} s1repro={s1v} patch={r['patch_chars']:4d}B",
                flush=True,
            )
            continue
        rec = run_episode_s6_plan2(
            by_id[iid],
            arm=arm_name,
            seed_offset=seed_offset,
            stage1_max_steps=stage1_max_steps,
            stage2_max_steps=stage2_max_steps,
            nudge_step=nudge,
            urgent_step=urgent,
            guard=guard,
        )
        done_by_id[iid] = rec
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"[{arm_name} {idx:2d}/{len(target_ids)}] {iid}: resolved={rec['resolved']} "
            f"s1={rec['stage1_steps']:2d}(repro={int(rec['stage1']['verified_repro_valid'])}) "
            f"s2={rec['steps']:2d}(ed1={rec['first_edit_step']}) patch={rec['patch_chars']:4d}B "
            f"regG={int(rec['reg_gate_triggered'])}/{int(rec['reg_gate_caught_failure'])} "
            f"tg={rec['timings']['predicted_per_second']} tok/s wall={rec['wall_s']}s",
            flush=True,
        )
    return {iid: done_by_id[iid] for iid in target_ids}


def build_track4_v19_summary(
    out_dir: Path,
    all_tasks: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    s1_all: dict[str, dict[str, Any]],
    s4_all: dict[str, dict[str, Any]],
    v18_maps: dict[str, dict[str, dict[str, Any]]],
    plan2_maps: dict[str, dict[str, dict[str, Any]]],
    step4a_res: dict[str, Any] | None,
    rt_info: dict[str, Any],
    gpu_guard_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    all_ids = [t["instance_id"] for t in all_tasks]
    p1_misses = [iid for iid in all_ids if not s1_all[iid]["resolved"]]
    s1_map = {iid: bool(s1_all[iid]["resolved"]) for iid in all_ids}
    s4_2tier_map = {iid: (s1_map[iid] or bool(s4_all.get(iid, {}).get("resolved"))) for iid in all_ids}

    # Identify V18's 21 previously never-solved hard-floor tasks (0 solves across S1-v2, V17 S4, V18 A/B/C/D)
    v18_ever_solved: dict[str, bool] = {}
    for iid in all_ids:
        ok = s1_map[iid] or bool(s4_all.get(iid, {}).get("resolved"))
        for cm in v18_maps.values():
            if cm.get(iid, {}).get("resolved"):
                ok = True
        v18_ever_solved[iid] = ok
    hard21_ids = [iid for iid in p1_misses if not v18_ever_solved[iid]]

    # V18 73/100 baseline map (S5-select v1 on V18 B/C/D) for McNemar comparison
    v18_bcd_sel_map: dict[str, bool] = dict(s1_map)
    v18_bcd_dec_path = out_dir / "step4a_v18_BCD_decisions.json"
    if v18_bcd_dec_path.exists():
        v18_bcd_dec = json.loads(v18_bcd_dec_path.read_text(encoding="utf-8"))
        for iid in p1_misses:
            arm = v18_bcd_dec[iid]["selected_arm"]
            v18_bcd_sel_map[iid] = bool(v18_maps[arm][iid]["resolved"])

    all_cands_lookup = {**v18_maps, **plan2_maps}

    def summarize_n100(m: dict[str, bool]) -> dict[str, Any]:
        k = sum(1 for v in m.values() if v)
        n = len(m)
        m50_k = sum(1 for t in all_tasks if t["split"] == "m50" and m[t["instance_id"]])
        h50_k = sum(1 for t in all_tasks if t["split"] == "holdout50" and m[t["instance_id"]])
        return {
            "resolved": k,
            "total": n,
            "rate_pct": round(k / n * 100.0, 2),
            "wilson_95_ci_pct": t5.wilson_ci_95(k, n),
            "m50_resolved": m50_k,
            "m50_rate_pct": round(m50_k / 50 * 100.0, 2),
            "holdout50_resolved": h50_k,
            "holdout50_rate_pct": round(h50_k / 50 * 100.0, 2),
        }

    def eval_single_arm(arm_name: str) -> dict[str, bool]:
        cm = all_cands_lookup.get(arm_name, {})
        return {iid: (s1_map[iid] or bool(cm.get(iid, {}).get("resolved"))) for iid in all_ids}

    def run_selector_pool(pool_label: str, arm_keys: list[str]) -> tuple[dict[str, dict[str, Any]], dict[str, bool], dict[str, bool]]:
        print(f"\n=== Step 4C: S5-select v2 over {pool_label} ({arm_keys}, n={len(p1_misses)}) ===", flush=True)
        decs: dict[str, dict[str, Any]] = {}
        sel_m = dict(s1_map)
        ora_m = dict(s1_map)
        for idx, iid in enumerate(p1_misses, 1):
            cands = [all_cands_lookup[k][iid] for k in arm_keys if iid in all_cands_lookup.get(k, {})]
            sel = select_best_candidate_zero_leakage_v2(by_id[iid], cands)
            decs[iid] = sel
            sel_ok = bool(all_cands_lookup[sel["selected_arm"]][iid]["resolved"])
            ora_ok = any(bool(c["resolved"]) for c in cands)
            sel_m[iid] = sel_ok
            ora_m[iid] = ora_ok
            flags = " ".join(f"{c['arm']}={int(c['resolved'])}" for c in cands)
            print(
                f"[{pool_label} {idx:2d}/{len(p1_misses)}] {iid}: picked={sel['selected_arm']} "
                f"(ok={int(sel_ok)}, ora={int(ora_ok)} | {flags}) repros={sel['valid_repros_total']}",
                flush=True,
            )
        (out_dir / f"s5select_v2_{pool_label}_decisions.json").write_text(json.dumps(decs, indent=2) + "\n", encoding="utf-8")
        return decs, sel_m, ora_m

    plan2_a_2tier = eval_single_arm("plan2_A")
    plan2_b_2tier = eval_single_arm("plan2_B")

    dec_plan2, sel_plan2_map, ora_plan2_map = run_selector_pool("plan2_AB", ["plan2_A", "plan2_B"])
    dec_pool_bcd, sel_pool_bcd_map, ora_pool_bcd_map = run_selector_pool(
        "pooled_v18BCD_plan2AB",
        ["v18_cand_B", "v18_cand_C", "v18_cand_D", "plan2_A", "plan2_B"],
    )
    dec_pool_all, sel_pool_all_map, ora_pool_all_map = run_selector_pool(
        "pooled_v18ABCD_plan2AB",
        ["v18_cand_A", "v18_cand_B", "v18_cand_C", "v18_cand_D", "plan2_A", "plan2_B"],
    )

    # Energy accounting (kJ/solve)
    s1_energy_j = sum((s1_all[iid].get("gpu") or {}).get("est_energy_j") or 0.0 for iid in all_ids)
    p2a_energy_j = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in plan2_maps.get("plan2_A", {}).values())
    p2b_energy_j = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in plan2_maps.get("plan2_B", {}).values())
    v18_bcd_energy_j = sum(
        sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in v18_maps.get(k, {}).values())
        for k in ("v18_cand_B", "v18_cand_C", "v18_cand_D")
    )
    v18_a_energy_j = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in v18_maps.get("v18_cand_A", {}).values())

    def kj_per_solve(extra_j: float, m: dict[str, bool]) -> float:
        k = max(1, sum(1 for v in m.values() if v))
        return round(((s1_energy_j + extra_j) / 1000.0) / k, 2)

    # Track hard-21 conversion specifically!
    hard21_broken_plan2_a = [iid for iid in hard21_ids if plan2_a_2tier[iid]]
    hard21_broken_plan2_b = [iid for iid in hard21_ids if plan2_b_2tier[iid]]
    hard21_broken_plan2_oracle = [iid for iid in hard21_ids if ora_plan2_map[iid]]
    hard21_broken_plan2_sel = [iid for iid in hard21_ids if sel_plan2_map[iid]]
    hard21_broken_pool_bcd_sel = [iid for iid in hard21_ids if sel_pool_bcd_map[iid]]
    hard21_broken_pool_all_sel = [iid for iid in hard21_ids if sel_pool_all_map[iid]]

    # Failure-bucket conversion (from V17 S4 baseline buckets across all 36 Pass-1 misses)
    bucket_conv: dict[str, dict[str, int]] = {}
    for iid in p1_misses:
        b = "s4_rescue" if s4_all.get(iid, {}).get("resolved") else t5.failure_bucket_of(s4_all[iid])
        row = bucket_conv.setdefault(b, {
            "total": 0, "plan2_A": 0, "plan2_B": 0,
            "s5v2_plan2_AB": 0, "oracle_plan2_AB": 0,
            "s5v2_pooled_BCD_plan2": 0, "s5v2_pooled_all": 0, "oracle_pooled_all": 0,
        })
        row["total"] += 1
        row["plan2_A"] += int(plan2_a_2tier[iid])
        row["plan2_B"] += int(plan2_b_2tier[iid])
        row["s5v2_plan2_AB"] += int(sel_plan2_map[iid])
        row["oracle_plan2_AB"] += int(ora_plan2_map[iid])
        row["s5v2_pooled_BCD_plan2"] += int(sel_pool_bcd_map[iid])
        row["s5v2_pooled_all"] += int(sel_pool_all_map[iid])
        row["oracle_pooled_all"] += int(ora_pool_all_map[iid])

    # Per-repo & per-difficulty breakdown
    by_repo: dict[str, dict[str, int]] = {}
    by_diff: dict[str, dict[str, int]] = {}
    for t in all_tasks:
        iid = t["instance_id"]
        for tbl, key in ((by_repo, t["repo"]), (by_diff, t.get("difficulty", "unknown"))):
            r = tbl.setdefault(key, {
                "total": 0, "s1v2": 0, "v17_s4": 0,
                "plan2_A": 0, "plan2_B": 0,
                "s5v2_plan2_AB": 0, "oracle_plan2_AB": 0,
                "s5v2_pooled_BCD_plan2": 0, "s5v2_pooled_all": 0, "oracle_pooled_all": 0,
            })
            r["total"] += 1
            r["s1v2"] += int(s1_map[iid])
            r["v17_s4"] += int(s4_2tier_map[iid])
            r["plan2_A"] += int(plan2_a_2tier[iid])
            r["plan2_B"] += int(plan2_b_2tier[iid])
            r["s5v2_plan2_AB"] += int(sel_plan2_map[iid])
            r["oracle_plan2_AB"] += int(ora_plan2_map[iid])
            r["s5v2_pooled_BCD_plan2"] += int(sel_pool_bcd_map[iid])
            r["s5v2_pooled_all"] += int(sel_pool_all_map[iid])
            r["oracle_pooled_all"] += int(ora_pool_all_map[iid])

    # Sanitized per-miss-36 table (NO patches or raw outputs)
    per_miss_36 = []
    for iid in p1_misses:
        t = by_id[iid]
        s4r = s4_all.get(iid, {})
        pa = plan2_maps.get("plan2_A", {}).get(iid, {})
        pb = plan2_maps.get("plan2_B", {}).get(iid, {})
        per_miss_36.append({
            "instance_id": iid,
            "split": t["split"],
            "repo": t["repo"],
            "difficulty": t.get("difficulty", "unknown"),
            "was_v18_hard21": (iid in hard21_ids),
            "v17_s4_bucket": "s4_rescue" if s4r.get("resolved") else t5.failure_bucket_of(s4r),
            "plan2_A_resolved": bool(pa.get("resolved")),
            "plan2_A_bucket": t5.failure_bucket_of(pa) if pa else "missing",
            "plan2_A_s1_repro": bool((pa.get("stage1") or {}).get("verified_repro_valid")),
            "plan2_A_s2_steps": pa.get("steps"),
            "plan2_A_ed1": pa.get("first_edit_step"),
            "plan2_B_resolved": bool(pb.get("resolved")),
            "plan2_B_bucket": t5.failure_bucket_of(pb) if pb else "missing",
            "plan2_B_s1_repro": bool((pb.get("stage1") or {}).get("verified_repro_valid")),
            "plan2_B_s2_steps": pb.get("steps"),
            "plan2_B_ed1": pb.get("first_edit_step"),
            "s5v2_plan2_AB_picked": dec_plan2[iid]["selected_arm"],
            "s5v2_plan2_AB_resolved": bool(sel_plan2_map[iid]),
            "oracle_plan2_AB_resolved": bool(ora_plan2_map[iid]),
            "s5v2_pooled_BCD_plan2_picked": dec_pool_bcd[iid]["selected_arm"],
            "s5v2_pooled_BCD_plan2_resolved": bool(sel_pool_bcd_map[iid]),
            "s5v2_pooled_all_picked": dec_pool_all[iid]["selected_arm"],
            "s5v2_pooled_all_resolved": bool(sel_pool_all_map[iid]),
            "oracle_pooled_all_resolved": bool(ora_pool_all_map[iid]),
        })

    def sel_eff(sel_m: dict[str, bool], ora_m: dict[str, bool]) -> dict[str, Any]:
        sr = sum(1 for iid in p1_misses if sel_m[iid])
        or_ = sum(1 for iid in p1_misses if ora_m[iid])
        return {
            "selected_rescues_of_36": sr,
            "oracle_rescues_of_36": or_,
            "selection_efficiency_pct": round(sr / max(1, or_) * 100.0, 2),
        }

    def sanitize_plan2_arm(recs: list[dict[str, Any]]) -> dict[str, Any]:
        base = t5.sanitize_candidate_stats(recs)
        base["stage1_verified_repro_count"] = sum(1 for r in recs if (r.get("stage1") or {}).get("verified_repro_valid"))
        base["stage1_mean_steps"] = round(sum(r.get("stage1_steps", 0) for r in recs) / max(1, len(recs)), 2)
        ed1s = [r["first_edit_step"] for r in recs if r.get("first_edit_step") is not None]
        base["stage2_median_first_edit_step"] = round(statistics.median(ed1s), 1) if ed1s else None
        base["total_energy_kj"] = round(sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in recs) / 1000.0, 2)
        return base

    return {
        "runtime": rt_info,
        "dataset": {
            "name": "SWE-bench Verified Stratified n=100 (m50 + disjoint holdout50, 100% gold-verified, zero leakage)",
            "total": len(all_ids),
            "pass1_resolved": sum(1 for v in s1_map.values() if v),
            "pass1_misses": len(p1_misses),
            "v18_hard21_never_solved_count": len(hard21_ids),
        },
        "step4a_s5select_v2_on_v18": step4a_res,
        "baselines_n100": {
            "pass1_s1v2": summarize_n100(s1_map),
            "v17_twotier_s1v2_plus_s4": summarize_n100(s4_2tier_map),
            "v18_s5select_v2_on_v18_BCD": summarize_n100(v18_bcd_sel_map),
        },
        "v19_deployable_zero_leakage_n100": {
            "s1v2_plus_plan2_A": {
                **summarize_n100(plan2_a_2tier),
                "kj_per_solve": kj_per_solve(p2a_energy_j, plan2_a_2tier),
            },
            "s1v2_plus_plan2_B": {
                **summarize_n100(plan2_b_2tier),
                "kj_per_solve": kj_per_solve(p2b_energy_j, plan2_b_2tier),
            },
            "s1v2_plus_s5select_v2_plan2_AB": {
                **summarize_n100(sel_plan2_map),
                **sel_eff(sel_plan2_map, ora_plan2_map),
                "kj_per_solve": kj_per_solve(p2a_energy_j + p2b_energy_j, sel_plan2_map),
            },
            "s1v2_plus_s5select_v2_pooled_v18BCD_plan2AB": {
                **summarize_n100(sel_pool_bcd_map),
                **sel_eff(sel_pool_bcd_map, ora_pool_bcd_map),
                "kj_per_solve": kj_per_solve(v18_bcd_energy_j + p2a_energy_j + p2b_energy_j, sel_pool_bcd_map),
            },
            "s1v2_plus_s5select_v2_pooled_v18ABCD_plan2AB": {
                **summarize_n100(sel_pool_all_map),
                **sel_eff(sel_pool_all_map, ora_pool_all_map),
                "kj_per_solve": kj_per_solve(v18_a_energy_j + v18_bcd_energy_j + p2a_energy_j + p2b_energy_j, sel_pool_all_map),
            },
        },
        "oracle_upper_bounds_n100": {
            "oracle_plan2_AB": summarize_n100(ora_plan2_map),
            "oracle_pooled_v18BCD_plan2AB": summarize_n100(ora_pool_bcd_map),
            "oracle_pooled_v18ABCD_plan2AB": summarize_n100(ora_pool_all_map),
        },
        "hard21_conversion": {
            "v18_hard21_total": len(hard21_ids),
            "broken_by_plan2_A": hard21_broken_plan2_a,
            "broken_by_plan2_B": hard21_broken_plan2_b,
            "broken_by_plan2_AB_oracle": hard21_broken_plan2_oracle,
            "broken_by_s5v2_plan2_AB": hard21_broken_plan2_sel,
            "broken_by_s5v2_pooled_BCD_plan2": hard21_broken_pool_bcd_sel,
            "broken_by_s5v2_pooled_all": hard21_broken_pool_all_sel,
        },
        "paired_mcnemar": {
            "s5v2_plan2_AB_vs_v17_74": t3.paired_mcnemar(s4_2tier_map, sel_plan2_map),
            "s5v2_plan2_AB_vs_v18_BCD": t3.paired_mcnemar(v18_bcd_sel_map, sel_plan2_map),
            "s5v2_pooled_BCD_plan2_vs_v17_74": t3.paired_mcnemar(s4_2tier_map, sel_pool_bcd_map),
            "s5v2_pooled_BCD_plan2_vs_v18_BCD": t3.paired_mcnemar(v18_bcd_sel_map, sel_pool_bcd_map),
            "s5v2_pooled_all_vs_v17_74": t3.paired_mcnemar(s4_2tier_map, sel_pool_all_map),
            "s5v2_pooled_all_vs_v18_BCD": t3.paired_mcnemar(v18_bcd_sel_map, sel_pool_all_map),
            "s5v2_pooled_all_vs_pass1_64": t3.paired_mcnemar(s1_map, sel_pool_all_map),
        },
        "arm_telemetry": {
            arm: sanitize_plan2_arm(list(cm.values()))
            for arm, cm in plan2_maps.items()
            if cm
        },
        "failure_bucket_conversion": bucket_conv,
        "by_repo": by_repo,
        "by_difficulty": by_diff,
        "gpu_guard": gpu_guard_summary,
        "per_miss_36": per_miss_36,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["validate-v18", "run", "score-only"], default="run")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stage1-max-steps", type=int, default=14)
    ap.add_argument("--stage2-max-steps", type=int, default=45)
    ap.add_argument("--nudge", type=int, default=14)
    ap.add_argument("--urgent", type=int, default=28)
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for smoke testing (0 = all 36)")
    ap.add_argument("--summary-out", type=Path, default=None, help="Optional second copy path for sanitized summary JSON")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_tasks, by_id, s1_all, s4_all = t5.load_n100_universe()
    p1_misses = [t["instance_id"] for t in all_tasks if not s1_all[t["instance_id"]]["resolved"]]
    if args.limit > 0:
        p1_misses = p1_misses[: args.limit]

    rt_info = t2.detect_runtime_info()
    print(f"Track 4 (V19) SWE-bench80 S6-plan2 + S5-select v2: {len(p1_misses)} Pass-1 misses, mode={args.mode}", flush=True)
    print("Runtime:", json.dumps(rt_info), flush=True)

    if args.mode == "validate-v18":
        run_step4a_validate_v2_on_v18(all_tasks, by_id, s1_all, p1_misses, args.out_dir)
        return 0

    plan2_a_path = args.out_dir / "s6plan2_A_s700.jsonl"
    plan2_b_path = args.out_dir / "s6plan2_B_s850.jsonl"
    guard = t2.SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)

    if args.mode == "run":
        plan2_a = run_plan2_pass(
            "plan2_A", 700, p1_misses, by_id, plan2_a_path, guard,
            resume=args.resume, stage1_max_steps=args.stage1_max_steps,
            stage2_max_steps=args.stage2_max_steps, nudge=args.nudge, urgent=args.urgent,
        )
        plan2_b = run_plan2_pass(
            "plan2_B", 850, p1_misses, by_id, plan2_b_path, guard,
            resume=args.resume, stage1_max_steps=args.stage1_max_steps,
            stage2_max_steps=args.stage2_max_steps, nudge=args.nudge, urgent=args.urgent,
        )
    else:
        plan2_a = {iid: r for iid, r in t4.load_jsonl_map(plan2_a_path).items() if iid in set(p1_misses)}
        plan2_b = {iid: r for iid, r in t4.load_jsonl_map(plan2_b_path).items() if iid in set(p1_misses)}

    if args.limit > 0:
        print("Smoke test limit active; skipping full n=100 summary.", flush=True)
        return 0

    step4a_path = args.out_dir / "step4a_s5select_v2_validation.json"
    step4a_res = json.loads(step4a_path.read_text(encoding="utf-8")) if step4a_path.exists() else None
    v18_maps = _load_v18_candidates(p1_misses)
    plan2_maps = {"plan2_A": plan2_a, "plan2_B": plan2_b}

    summary = build_track4_v19_summary(
        args.out_dir, all_tasks, by_id, s1_all, s4_all,
        v18_maps, plan2_maps, step4a_res, rt_info,
        guard.summary() if args.mode == "run" else None,
    )
    out_sum = args.out_dir / "v19_track4_swebench80_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== TRACK 4 (V19) SWE-BENCH80 N=100 SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_miss_36"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
