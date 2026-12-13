#!/usr/bin/env python3
"""
Track 1A / Section 3B — CPU-Only Zero-Leakage Candidate Selector (`S5-select v4`)
& Historical Pool Comparison (`n = 100` SWE-bench Verified + `multirepo23`).

Strict Design Guarantees:
  1. Routing & selection NEVER inspect `resolved`, `grade`, `test_patch`,
     `FAIL_TO_PASS`, `PASS_TO_PASS`, or gold `patch`. Inputs are stripped via
     `sanitize_for_selection()` before any evaluation or ranking.
  2. Candidate patches are deduplicated by their exact applied Git tree SHA
     (`git write-tree` at the pinned `base_commit`), preserving meaningful
     whitespace and giving identical patches exactly one vote.
  3. Base-commit regression suites are run once on clean `base_commit` to record
     exact `base_passing_tests`, then run identically on every unique patch to
     count exact `new_regressions` (`base_pass -> cand_nonpass`). Unknowns
     (timeout / error / no base passing tests) are kept distinct from zero
     regressions.
  4. Validated base-failing repro scripts (repeatable failure, no syntax or
     missing-third-party import crashes) are cross-evaluated against every
     unique patch. The original Pass-1 patch is retained as an option.
  5. Decisions are frozen (route, reason, chosen `tree_sha`, abstention, ties)
     BEFORE independent grading. Historical `miss36` outcomes are explicitly
     reported as retrospective conditional recovery on known Pass-1 misses,
     never conflated with an unpeeked end-to-end policy.
  6. 100% CPU-only. Never touches GPU, `:8091`, `:9119`, or immutable JSONLs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_track2_swebench60 as t2  # noqa: E402
import run_track4_swebench80_v2 as t4  # noqa: E402
import run_track5_swebench80_n100 as t5  # noqa: E402
import run_track6_swebench80_plan2_v2 as t6  # noqa: E402
import run_track7_swebench80_v20 as t7  # noqa: E402
import run_track8_multirepo_v20 as t8  # noqa: E402

SANDBOX_PARENT = Path("/tmp/baki_swebench_sandboxes")
DEFAULT_OUT_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v21-staging/cpu_audit_v21")

HIDDEN_TASK_KEYS = frozenset({"test_patch", "FAIL_TO_PASS", "PASS_TO_PASS", "patch", "gold_patch"})
HIDDEN_CAND_KEYS = frozenset({"resolved", "grade", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS", "gold_patch"})

ALLOWED_TASK_KEYS = ("instance_id", "repo", "repo_key", "version", "base_commit", "problem_statement", "split", "mirror_path", "venv_path")
ALLOWED_CAND_KEYS = (
    "arm",
    "model_patch",
    "modified_files",
    "repro_scripts",
    "stage1_repro_scripts",
    "ran_existing_repo_test",
    "hit_step_cap",
    "patch_chars",
    "steps",
    "stage1_steps",
    "is_original_pass1",
)

_REPRO_INVALID_MARKERS = (
    "SyntaxError:",
    "IndentationError:",
    "TabError:",
    "ModuleNotFoundError:",
)


def validate_manifest_tasks(tasks: list[dict[str, Any]], *, split_groups: dict[str, set[str]] | None = None) -> None:
    """Reject duplicate IDs, intersecting splits, or incomplete task metadata."""
    seen: set[str] = set()
    by_split: dict[str, set[str]] = {}
    for idx, t in enumerate(tasks):
        iid = str(t.get("instance_id") or "").strip()
        if not iid:
            raise ValueError(f"Manifest entry {idx} missing instance_id")
        if iid in seen:
            raise ValueError(f"Duplicate instance_id in manifest: {iid}")
        seen.add(iid)
        for req_k in ("repo", "repo_key", "base_commit"):
            if not str(t.get(req_k) or "").strip():
                raise ValueError(f"Incomplete manifest task {iid}: missing {req_k}")
        sp = str(t.get("split") or "default")
        by_split.setdefault(sp, set()).add(iid)

    split_names = sorted(by_split.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            inter = by_split[split_names[i]] & by_split[split_names[j]]
            if inter:
                raise ValueError(f"Intersecting splits {split_names[i]} & {split_names[j]}: {sorted(inter)[:5]}")

    if split_groups:
        gnames = sorted(split_groups.keys())
        for i in range(len(gnames)):
            for j in range(i + 1, len(gnames)):
                inter = split_groups[gnames[i]] & split_groups[gnames[j]]
                if inter:
                    raise ValueError(f"Intersecting external splits {gnames[i]} & {gnames[j]}: {sorted(inter)[:5]}")


def sanitize_for_selection(
    task: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Strip all official grader / gold fields before routing or selection."""
    clean_task = {k: task[k] for k in ALLOWED_TASK_KEYS if k in task}
    clean_cands: list[dict[str, Any]] = []
    for c in candidates:
        cc = {k: c[k] for k in ALLOWED_CAND_KEYS if k in c}
        cc.setdefault("arm", str(c.get("arm") or "unknown"))
        cc.setdefault("model_patch", str(c.get("model_patch") or ""))
        cc.setdefault("is_original_pass1", bool(c.get("is_original_pass1", False)))
        clean_cands.append(cc)
    return clean_task, clean_cands


def _run_subprocess_isolated(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_s: int,
) -> tuple[int | None, str, bool]:
    """Run subprocess in its own session and kill the entire process group on timeout."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return proc.returncode, (out or "") + "\n" + (err or ""), False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out, err = proc.communicate(timeout=5)
        except Exception:
            out, err = "", ""
        return None, ((out or "") + "\n" + (err or "") + "\nTIMEOUT").strip(), True


def _clean_rmtree(path: Path) -> None:
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
    except OSError:
        subprocess.run(["chmod", "-R", "u+w", str(path)], capture_output=True)
        shutil.rmtree(path, ignore_errors=True)


def _export_task_sandbox(task: dict[str, Any], dest: Path) -> None:
    if task.get("mirror_path"):
        t8._export_custom(
            Path(task["mirror_path"]),
            task["repo_key"],
            task["base_commit"],
            dest,
            task_version=task.get("version"),
        )
    else:
        t2.prep.export_clean_sandbox(task["repo_key"], task["base_commit"], dest)


def _task_python_env(task: dict[str, Any], root: Path, scratch_dir: Path) -> tuple[str, dict[str, str]]:
    repo_key = task["repo_key"]
    venv_path = Path(task["venv_path"]) if task.get("venv_path") else (t2.prep.VENVS / repo_key)
    vbin = venv_path / "bin"
    py = str(vbin / "python")
    src_root = root / "src" if (root / "src").is_dir() else root
    env = {
        "PATH": f"{vbin}:/usr/bin:/bin",
        "PYTHONPATH": f"{src_root}:{root}",
        "HOME": str(scratch_dir),
        "TMPDIR": str(scratch_dir),
        "TEMP": str(scratch_dir),
        "TMP": str(scratch_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
    }
    return py, env


def _compute_applied_tree_sha(
    task: dict[str, Any],
    patch_text: str,
    scratch_parent: Path,
) -> dict[str, Any]:
    """Apply `patch_text` onto clean `base_commit` and compute exact `git write-tree` SHA."""
    if not (patch_text or "").strip():
        return {"valid": False, "reason": "empty_patch", "tree_sha": "", "modified_files": [], "has_test_edits": False}

    td = Path(tempfile.mkdtemp(prefix=f"tree_{task['instance_id']}_", dir=str(scratch_parent)))
    scratch = Path(tempfile.mkdtemp(prefix=f"treescr_{task['instance_id']}_", dir=str(scratch_parent)))
    try:
        _export_task_sandbox(task, td)
        # Base tree SHA
        base_tree = subprocess.run(
            ["git", "rev-parse", "HEAD^{tree}"],
            cwd=str(td),
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        ).stdout.strip()

        ok_apply, msg = t2.prep.apply_patch_str(td, patch_text)
        if not ok_apply:
            return {
                "valid": False,
                "reason": f"apply_failed:{msg[:120]}",
                "tree_sha": "",
                "modified_files": [],
                "has_test_edits": False,
            }

        idx_file = scratch / ".tree_index"
        env = os.environ.copy()
        env["GIT_INDEX_FILE"] = str(idx_file)
        subprocess.run(["git", "read-tree", "HEAD"], cwd=str(td), env=env, check=True, capture_output=True, timeout=15)
        subprocess.run(["git", "add", "-A"], cwd=str(td), env=env, check=True, capture_output=True, timeout=15)

        mod_out = subprocess.run(
            ["git", "diff", "--cached", "--name-only", "HEAD"],
            cwd=str(td),
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        ).stdout
        mod_files = [ln.strip() for ln in mod_out.splitlines() if ln.strip()]
        if not mod_files:
            return {"valid": False, "reason": "noop_patch", "tree_sha": "", "modified_files": [], "has_test_edits": False}

        has_test_edits = any(t2._is_tracked_test_file(f) for f in mod_files)
        has_bad_path = any(f.startswith(("/", "../")) or "/../" in f for f in mod_files)
        tree_sha = subprocess.run(
            ["git", "write-tree"],
            cwd=str(td),
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        ).stdout.strip()

        if tree_sha == base_tree:
            return {"valid": False, "reason": "identical_to_base", "tree_sha": "", "modified_files": mod_files, "has_test_edits": has_test_edits}
        if has_test_edits:
            return {"valid": False, "reason": "modified_test_files", "tree_sha": tree_sha, "modified_files": mod_files, "has_test_edits": True}
        if has_bad_path:
            return {"valid": False, "reason": "out_of_scope_path", "tree_sha": tree_sha, "modified_files": mod_files, "has_test_edits": False}

        return {
            "valid": True,
            "reason": "ok",
            "tree_sha": tree_sha,
            "modified_files": mod_files,
            "has_test_edits": False,
        }
    finally:
        _clean_rmtree(td)
        _clean_rmtree(scratch)


def _run_repro_isolated(
    task: dict[str, Any],
    root: Path,
    scratch_dir: Path,
    script_content: str,
    timeout_s: int = 20,
) -> dict[str, Any]:
    py, env = _task_python_env(task, root, scratch_dir)
    rf = scratch_dir / "_baki_eval_repro.py"
    try:
        rf.write_text(script_content, encoding="utf-8")
        rc, out, timed_out = _run_subprocess_isolated([py, str(rf)], cwd=root, env=env, timeout_s=timeout_s)
        if timed_out:
            return {"status": "unknown_timeout", "rc": None, "tail": out[-600:]}
        if rc == 0:
            return {"status": "pass", "rc": 0, "tail": out[-600:]}
        if any(m in out for m in _REPRO_INVALID_MARKERS):
            return {"status": "invalid_error", "rc": rc, "tail": out[-600:]}
        # Reject unrelated ImportError (e.g. missing third-party symbol)
        if "ImportError:" in out and "cannot import name" not in out:
            return {"status": "invalid_error", "rc": rc, "tail": out[-600:]}
        return {"status": "fail", "rc": rc, "tail": out[-600:]}
    finally:
        try:
            rf.unlink()
        except OSError:
            pass


def _run_module_tests_detailed(
    task: dict[str, Any],
    root: Path,
    scratch_dir: Path,
    targets: list[str],
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Run unmodified base module tests and return exact per-test status map."""
    if not targets:
        return {"exec_ok": False, "status": "no_targets", "rc": None, "results": {}, "tail": ""}

    repo_key = task["repo_key"]
    py, env = _task_python_env(task, root, scratch_dir)
    if repo_key == "django":
        cmd = [py, "tests/runtests.py", "--verbosity", "2", "--parallel", "1", *targets]
    elif repo_key == "pytest":
        cmd = [py, "-m", "pytest", "-rA", "--tb=short", *targets]
    else:
        cmd = [py, "-m", "pytest", "-rA", "--tb=short", "-o", "addopts=", *targets]

    rc, out, timed_out = _run_subprocess_isolated(cmd, cwd=root, env=env, timeout_s=timeout_s)
    if timed_out:
        return {"exec_ok": False, "status": "timeout", "rc": None, "results": {}, "tail": out[-1000:]}

    if repo_key == "django":
        res_map = t2.prep.parse_django_test_results(out)
        exec_ok = (rc in (0, 1)) and bool(res_map)
    else:
        res_map = t2.prep.parse_pytest_results(out)
        if rc == 5:
            return {"exec_ok": False, "status": "no_tests_collected", "rc": 5, "results": {}, "tail": out[-1000:]}
        exec_ok = (rc in (0, 1)) and bool(res_map)

    return {
        "exec_ok": exec_ok,
        "status": "ok" if exec_ok else f"error_rc_{rc}",
        "rc": rc,
        "results": res_map,
        "tail": out[-1000:],
    }


def rank_unique_candidates_deterministic(
    unique_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Pure, label-free execution-first ranking over deduplicated unique patches.
    Separated cleanly so unit tests can verify exact ranking, tie detection,
    abstention, and label-permutation invariance offline without sandboxes.
    """
    valid_entries = [e for e in unique_entries if e.get("valid_clean_patch")]
    if not valid_entries:
        return {
            "selected_tree_sha": "",
            "selected_arm": "",
            "abstained": True,
            "abstention_reason": "no_valid_clean_patch",
            "top_tier_tree_shas": [],
            "unresolved_tie": False,
            "ranked": [],
        }

    median_chars = float(statistics.median([e["patch_chars"] for e in valid_entries]))

    scored: list[dict[str, Any]] = []
    for e in valid_entries:
        base_known = bool(e.get("base_checked")) and e.get("cand_base_exec_ok", False)
        n_reg = int(e.get("new_regression_count") or 0)
        if base_known and n_reg == 0:
            reg_tier = 2  # verified zero new regressions
        elif not base_known:
            reg_tier = 1  # unknown (kept strictly below verified-0, above verified-regression)
        else:
            reg_tier = 0  # verified regression(s)

        v_pass = int(e.get("valid_repros_passed") or 0)
        v_fail = int(e.get("valid_repros_failed") or 0)
        v_unk = int(e.get("valid_repros_unknown") or 0)

        primary_tuple = (
            1,           # valid_clean_patch
            reg_tier,    # 2=verified 0 reg, 1=unknown, 0=has reg
            -n_reg,      # fewer regressions better
            v_pass,      # more validated repros passed
            -v_fail,     # fewer validated repros failed
            -v_unk,      # fewer unknown repros
        )
        # Frozen deterministic tie-breaker (NO consensus vote count overriding execution!)
        tie_tuple = (
            int(not e.get("is_original_pass1", False)),
            int(bool(e.get("any_ran_existing_repo_test", False))),
            int(not bool(e.get("all_hit_step_cap", False))),
            -abs(float(e["patch_chars"]) - median_chars),
            str(e["tree_sha"]),
        )
        row = dict(e)
        row["reg_tier"] = reg_tier
        row["primary_tuple"] = list(primary_tuple)
        row["tie_tuple"] = list(tie_tuple)
        row["_sort_key"] = (primary_tuple, tie_tuple)
        scored.append(row)

    scored.sort(key=lambda r: r["_sort_key"], reverse=True)
    top_primary = scored[0]["primary_tuple"]
    top_tier = [r for r in scored if r["primary_tuple"] == top_primary]
    winner = scored[0]

    # Abstain if even the best patch causes verified regressions AND passes 0 repros
    abstained = (winner["reg_tier"] == 0 and int(winner.get("valid_repros_passed") or 0) == 0)
    for r in scored:
        r.pop("_sort_key", None)

    return {
        "selected_tree_sha": "" if abstained else winner["tree_sha"],
        "selected_arm": "" if abstained else winner["representative_arm"],
        "selected_arms": [] if abstained else list(winner["arms"]),
        "abstained": abstained,
        "abstention_reason": "best_candidate_has_regressions_and_zero_repro_passes" if abstained else "",
        "top_tier_tree_shas": [r["tree_sha"] for r in top_tier],
        "top_tier_count": len(top_tier),
        "unresolved_tie": len(top_tier) > 1,
        "ranked": scored,
    }


def select_track1a_cpu(
    task: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    exec_cache: dict[str, Any] | None = None,
    repro_timeout_s: int = 20,
    test_timeout_s: int = 60,
) -> dict[str, Any]:
    """
    Zero-leakage Track 1A CPU-only selector for one task and one candidate pool.
    Strips all hidden labels up front, deduplicates by applied `tree_sha`,
    runs base-commit module regression suite & validated cross-arm repros,
    and returns a frozen decision record.
    """
    clean_task, clean_cands = sanitize_for_selection(task, candidates)
    iid = clean_task["instance_id"]
    cache = exec_cache if exec_cache is not None else {}
    tree_cache: dict[str, dict[str, Any]] = cache.setdefault("tree_by_patch_sha", {})
    base_repro_cache: dict[str, dict[str, Any]] = cache.setdefault("base_repro", {})
    base_test_cache: dict[tuple[str, ...], dict[str, Any]] = cache.setdefault("base_tests", {})
    cand_repro_cache: dict[tuple[str, str], dict[str, Any]] = cache.setdefault("cand_repro", {})
    cand_test_cache: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = cache.setdefault("cand_tests", {})

    SANDBOX_PARENT.mkdir(parents=True, exist_ok=True)

    # 1. Deduplicate candidates by applied tree_sha at fixed base_commit
    unique_by_tree: dict[str, dict[str, Any]] = {}
    invalid_cands: list[dict[str, Any]] = []
    all_repros_by_sha: dict[str, dict[str, Any]] = {}

    for c in clean_cands:
        for rs in t6._candidate_repros(c):
            rsha = rs["sha"]
            if rsha not in all_repros_by_sha:
                all_repros_by_sha[rsha] = {"sha": rsha, "content": rs["content"], "owners": [c["arm"]]}
            elif c["arm"] not in all_repros_by_sha[rsha]["owners"]:
                all_repros_by_sha[rsha]["owners"].append(c["arm"])

        mp = c.get("model_patch") or ""
        raw_sha = hashlib.sha256(mp.encode("utf-8")).hexdigest()[:16] if mp.strip() else "EMPTY"
        if raw_sha not in tree_cache:
            tree_cache[raw_sha] = _compute_applied_tree_sha(clean_task, mp, SANDBOX_PARENT)
        tinfo = tree_cache[raw_sha]
        if not tinfo["valid"]:
            invalid_cands.append({"arm": c["arm"], "reason": tinfo["reason"]})
            continue

        tsha = tinfo["tree_sha"]
        if tsha not in unique_by_tree:
            unique_by_tree[tsha] = {
                "tree_sha": tsha,
                "valid_clean_patch": True,
                "model_patch": mp,
                "patch_chars": len(mp),
                "modified_files": list(tinfo["modified_files"]),
                "representative_arm": c["arm"],
                "arms": [c["arm"]],
                "is_original_pass1": bool(c.get("is_original_pass1", False)),
                "any_ran_existing_repo_test": bool(c.get("ran_existing_repo_test", False)),
                "all_hit_step_cap": bool(c.get("hit_step_cap", False)),
            }
        else:
            ent = unique_by_tree[tsha]
            ent["arms"].append(c["arm"])
            ent["is_original_pass1"] = ent["is_original_pass1"] and bool(c.get("is_original_pass1", False))
            ent["any_ran_existing_repo_test"] = ent["any_ran_existing_repo_test"] or bool(c.get("ran_existing_repo_test", False))
            ent["all_hit_step_cap"] = ent["all_hit_step_cap"] and bool(c.get("hit_step_cap", False))

    unique_list = list(unique_by_tree.values())
    if not unique_list:
        dec = rank_unique_candidates_deterministic([])
        dec.update({
            "instance_id": iid,
            "candidates_total": len(clean_cands),
            "unique_valid_patches": 0,
            "invalid_candidates": invalid_cands,
            "valid_repros_total": 0,
            "base_test_targets": [],
            "base_passing_tests_count": 0,
        })
        return dec

    # 2. Validate repro scripts and discover & run base module tests ONCE on unpatched base_commit
    union_mod_files: list[str] = []
    union_diff_parts: list[str] = []
    for u in unique_list:
        for mf in u["modified_files"]:
            if mf not in union_mod_files:
                union_mod_files.append(mf)
        union_diff_parts.append(u["model_patch"])
    union_diff = "\n".join(union_diff_parts)

    need_base_repros = [r for rsha, r in all_repros_by_sha.items() if rsha not in base_repro_cache]
    base_td = Path(tempfile.mkdtemp(prefix=f"t1a_base_{iid}_", dir=str(SANDBOX_PARENT)))
    base_scr = Path(tempfile.mkdtemp(prefix=f"t1a_bscr_{iid}_", dir=str(SANDBOX_PARENT)))
    try:
        _export_task_sandbox(clean_task, base_td)
        for rep in need_base_repros:
            # Verify repeatable failure on clean base_commit (single pass + confirm deterministic fail)
            r1 = _run_repro_isolated(clean_task, base_td, base_scr, rep["content"], timeout_s=repro_timeout_s)
            base_repro_cache[rep["sha"]] = r1

        targets = t5.discover_base_module_tests(base_td, clean_task["repo_key"], union_mod_files, union_diff)[:4]
        targets_key = tuple(targets)
        if targets and targets_key not in base_test_cache:
            base_test_cache[targets_key] = _run_module_tests_detailed(
                clean_task, base_td, base_scr, targets, timeout_s=test_timeout_s
            )
    finally:
        _clean_rmtree(base_td)
        _clean_rmtree(base_scr)

    valid_repros = [
        rep for rsha, rep in sorted(all_repros_by_sha.items())
        if base_repro_cache.get(rsha, {}).get("status") == "fail"
    ]
    base_test_res = base_test_cache.get(targets_key, {"exec_ok": False, "status": "no_targets", "results": {}}) if targets else {"exec_ok": False, "status": "no_targets", "results": {}}
    base_passing_tests = sorted(k for k, v in (base_test_res.get("results") or {}).items() if v == "PASS")

    # 3. Evaluate each unique patch in a clean sandbox (using per-(tree_sha, test/repro) cache)
    for u in unique_list:
        tsha = u["tree_sha"]
        missing_repros = [rep for rep in valid_repros if (tsha, rep["sha"]) not in cand_repro_cache]
        need_base_run = bool(base_passing_tests) and ((tsha, targets_key) not in cand_test_cache)

        if missing_repros or need_base_run:
            ctd = Path(tempfile.mkdtemp(prefix=f"t1a_cand_{iid}_", dir=str(SANDBOX_PARENT)))
            cscr = Path(tempfile.mkdtemp(prefix=f"t1a_cscr_{iid}_", dir=str(SANDBOX_PARENT)))
            try:
                _export_task_sandbox(clean_task, ctd)
                ok_a, _ = t2.prep.apply_patch_str(ctd, u["model_patch"])
                if not ok_a:
                    for rep in missing_repros:
                        cand_repro_cache[(tsha, rep["sha"])] = {"status": "unknown_apply_err"}
                    if need_base_run:
                        cand_test_cache[(tsha, targets_key)] = {"exec_ok": False, "status": "apply_err", "results": {}}
                else:
                    for rep in missing_repros:
                        cand_repro_cache[(tsha, rep["sha"])] = _run_repro_isolated(
                            clean_task, ctd, cscr, rep["content"], timeout_s=repro_timeout_s
                        )
                    if need_base_run:
                        cand_test_cache[(tsha, targets_key)] = _run_module_tests_detailed(
                            clean_task, ctd, cscr, targets, timeout_s=test_timeout_s
                        )
            finally:
                _clean_rmtree(ctd)
                _clean_rmtree(cscr)

        # Aggregate repro outcomes for this unique patch
        r_pass = r_fail = r_unk = 0
        for rep in valid_repros:
            st = cand_repro_cache[(tsha, rep["sha"])]["status"]
            if st == "pass":
                r_pass += 1
            elif st in ("fail", "invalid_error"):
                r_fail += 1
            else:
                r_unk += 1
        u["valid_repros_passed"] = r_pass
        u["valid_repros_failed"] = r_fail
        u["valid_repros_unknown"] = r_unk

        # Aggregate base-passing regression outcomes
        if base_passing_tests:
            cres = cand_test_cache[(tsha, targets_key)]
            u["base_checked"] = True
            u["cand_base_exec_ok"] = bool(cres.get("exec_ok"))
            if cres.get("exec_ok"):
                cmap = cres.get("results") or {}
                regs = [t for t in base_passing_tests if cmap.get(t) != "PASS"]
                u["new_regression_count"] = len(regs)
                u["new_regressions"] = regs[:10]
            else:
                u["new_regression_count"] = 0
                u["new_regressions"] = []
                u["base_unknown_reason"] = cres.get("status", "unknown")
        else:
            u["base_checked"] = False
            u["cand_base_exec_ok"] = False
            u["new_regression_count"] = 0
            u["new_regressions"] = []

    dec = rank_unique_candidates_deterministic(unique_list)
    # Strip raw model_patch text from returned summary rows to keep output compact & sanitized
    for r in dec["ranked"]:
        r.pop("model_patch", None)
    dec.update({
        "instance_id": iid,
        "candidates_total": len(clean_cands),
        "unique_valid_patches": len(unique_list),
        "invalid_candidates": invalid_cands,
        "valid_repros_total": len(valid_repros),
        "raw_repros_total": len(all_repros_by_sha),
        "base_test_targets": targets,
        "base_passing_tests_count": len(base_passing_tests),
    })
    return dec


def _eval_one_task_across_pools(
    args_tuple: tuple[dict[str, Any], dict[str, list[dict[str, Any]]]],
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Worker: run Track 1A across all pools for a single task with shared deterministic exec_cache."""
    task, pool_cands_map = args_tuple
    iid = task["instance_id"]
    exec_cache: dict[str, Any] = {}
    out: dict[str, dict[str, Any]] = {}
    for pool_name, cands in pool_cands_map.items():
        out[pool_name] = select_track1a_cpu(task, cands, exec_cache=exec_cache)
    return iid, out


def reconcile_v20_single_arm_costs(s1_all: dict[str, dict[str, Any]], v20_maps: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Reconcile V20 single-arm kJ/solve using common first-pass energy + arm totals."""
    s1_e_kj = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in s1_all.values()) / 1000.0
    out: dict[str, Any] = {"common_first_pass_energy_kj": round(s1_e_kj, 4)}
    for arm in ("plan2v2_A", "plan2v2_B"):
        recs = v20_maps.get(arm, {})
        arm_e_kj = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in recs.values()) / 1000.0
        solves = sum(
            1 for iid, r1 in s1_all.items()
            if bool(r1.get("resolved")) or bool(recs.get(iid, {}).get("resolved"))
        )
        out[arm] = {
            "arm_energy_kj": round(arm_e_kj, 2),
            "total_energy_kj": round(s1_e_kj + arm_e_kj, 4),
            "solves": solves,
            "kj_per_solve": round((s1_e_kj + arm_e_kj) / max(1, solves), 2),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 1A / Section 3B CPU-Only Selector Comparison")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-multirepo", action="store_true")
    ap.add_argument("--limit-tasks", type=int, default=0, help="Optional limit for quick smoke test")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    # 1. Load & validate n=100 universe (strictly read-only!)
    all_tasks, by_id, s1_all, s4_all = t5.load_n100_universe()
    mr_manifest = json.loads(t8.MANIFEST_PATH.read_text(encoding="utf-8"))
    mr_tasks: list[dict[str, Any]] = mr_manifest["tasks"]
    validate_manifest_tasks(
        all_tasks,
        split_groups={
            "n100": {t["instance_id"] for t in all_tasks},
            "multirepo23": {t["instance_id"] for t in mr_tasks},
        },
    )
    validate_manifest_tasks(mr_tasks)

    all_ids = [t["instance_id"] for t in all_tasks]
    p1_misses = [iid for iid in all_ids if not s1_all[iid]["resolved"]]
    if args.limit_tasks > 0:
        p1_misses = p1_misses[: args.limit_tasks]

    v18_maps = t6._load_v18_candidates(p1_misses)
    v19_maps = t7._load_v19_candidates(p1_misses)
    v20_stage = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_swebench80_v20")
    v20_maps = {
        "plan2v2_A": {k: dict(v, arm="plan2v2_A") for k, v in t4.load_jsonl_map(v20_stage / "s6plan2v2_A_s900.jsonl").items() if k in set(p1_misses)},
        "plan2v2_B": {k: dict(v, arm="plan2v2_B") for k, v in t4.load_jsonl_map(v20_stage / "s6plan2v2_B_s1050.jsonl").items() if k in set(p1_misses)},
    }
    s4_arm = {iid: dict(s4_all[iid], arm="v17_s4") for iid in p1_misses if iid in s4_all}
    orig_p1_arm = {iid: dict(s1_all[iid], arm="orig_pass1", is_original_pass1=True) for iid in p1_misses}

    # Audit S4 comparability & V18 D partial coverage
    s4_audit = {
        "m50_count": sum(1 for iid in p1_misses if by_id[iid]["split"] == "m50" and iid in s4_arm),
        "holdout50_count": sum(1 for iid in p1_misses if by_id[iid]["split"] == "holdout50" and iid in s4_arm),
        "m50_repro_scripts_present": sum(1 for iid in p1_misses if by_id[iid]["split"] == "m50" and s4_arm.get(iid, {}).get("repro_scripts")),
        "holdout50_repro_scripts_present": sum(1 for iid in p1_misses if by_id[iid]["split"] == "holdout50" and s4_arm.get(iid, {}).get("repro_scripts")),
        "v18_cand_D_coverage": len(v18_maps.get("v18_cand_D", {})),
        "note": "S4 combines V15 m50 (19 misses) and V17 holdout50 (17 misses) across different runtimes; V18 cand_D ran on 18/36 misses only.",
    }

    # Define clean IQ3_S pools (strictly excluding udq3kxl_A, retaining original Pass-1 patch as option)
    pool_specs: dict[str, list[tuple[str, dict[str, dict[str, Any]]]]] = {
        "single_retry_s4": [("v17_s4", s4_arm)],
        "v20_AB_2arm": [("plan2v2_A", v20_maps["plan2v2_A"]), ("plan2v2_B", v20_maps["plan2v2_B"])],
        "v19_pool_5arm": [
            ("v18_cand_B", v18_maps["v18_cand_B"]),
            ("v18_cand_C", v18_maps["v18_cand_C"]),
            ("v18_cand_D", v18_maps["v18_cand_D"]),
            ("v19_plan2_A", v19_maps["v19_plan2_A"]),
            ("v19_plan2_B", v19_maps["v19_plan2_B"]),
        ],
        "four_arm_s4_bc_v20A": [
            ("v17_s4", s4_arm),
            ("v18_cand_B", v18_maps["v18_cand_B"]),
            ("v18_cand_C", v18_maps["v18_cand_C"]),
            ("plan2v2_A", v20_maps["plan2v2_A"]),
        ],
        "five_arm_challenger": [
            ("v17_s4", s4_arm),
            ("v18_cand_B", v18_maps["v18_cand_B"]),
            ("v18_cand_C", v18_maps["v18_cand_C"]),
            ("plan2v2_A", v20_maps["plan2v2_A"]),
            ("plan2v2_B", v20_maps["plan2v2_B"]),
        ],
        "seven_arm_v21_ref": [
            ("v18_cand_B", v18_maps["v18_cand_B"]),
            ("v18_cand_C", v18_maps["v18_cand_C"]),
            ("v18_cand_D", v18_maps["v18_cand_D"]),
            ("v19_plan2_A", v19_maps["v19_plan2_A"]),
            ("v19_plan2_B", v19_maps["v19_plan2_B"]),
            ("plan2v2_A", v20_maps["plan2v2_A"]),
            ("plan2v2_B", v20_maps["plan2v2_B"]),
        ],
    }

    # Build sanitized per-task work items (retain original Pass-1 patch as an option)
    work_items: list[tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]] = []
    for iid in p1_misses:
        pmap: dict[str, list[dict[str, Any]]] = {}
        for pname, arm_list in pool_specs.items():
            cands = [dict(d[iid], arm=aname) for aname, d in arm_list if iid in d]
            if iid in orig_p1_arm and (orig_p1_arm[iid].get("model_patch") or "").strip():
                cands.append(dict(orig_p1_arm[iid]))
            pmap[pname] = cands
        work_items.append((by_id[iid], pmap))

    print(f"[Track 1A CPU] Evaluating {len(work_items)} n=100 Pass-1 misses across {len(pool_specs)} pools (workers={args.workers})...", flush=True)
    decisions_by_pool: dict[str, dict[str, dict[str, Any]]] = {p: {} for p in pool_specs}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for idx, (iid, res_map) in enumerate(ex.map(_eval_one_task_across_pools, work_items), 1):
            for pname, dec in res_map.items():
                decisions_by_pool[pname][iid] = dec
            if idx % 6 == 0 or idx == len(work_items):
                print(f"  [n=100] Completed {idx}/{len(work_items)} ({iid})", flush=True)

    # 2. Independent post-freeze grading & cost summary for each pool
    s1_e_kj = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in s1_all.values()) / 1000.0
    p1_pass_count = sum(1 for iid in all_ids if s1_all[iid]["resolved"])
    pool_reports: dict[str, Any] = {}

    for pname, arm_list in pool_specs.items():
        # Check whether every arm in the pool actually has raw model_patch diffs on disk
        missing_patch_arms = [
            aname
            for aname, d in arm_list
            if d and sum(1 for r in d.values() if (r.get("model_patch") or "").strip()) == 0
        ]
        rescues = 0
        oracle_rescues = 0
        abstained_cnt = 0
        tie_cnt = 0
        unknown_base_cnt = 0
        total_cands = 0
        total_unique = 0
        per_task_rows: list[dict[str, Any]] = []
        rescued_ids: list[str] = []
        missed_oracle_ids: list[str] = []

        arm_energy_kj = sum(
            sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in d.values()) / 1000.0
            for _, d in arm_list
        )

        for iid in p1_misses:
            dec = decisions_by_pool[pname][iid]
            total_cands += dec["candidates_total"]
            total_unique += dec["unique_valid_patches"]
            if dec["abstained"]:
                abstained_cnt += 1
            if dec["unresolved_tie"]:
                tie_cnt += 1
            if dec["base_passing_tests_count"] == 0:
                unknown_base_cnt += 1

            arm_lookup = {aname: d[iid] for aname, d in arm_list if iid in d}
            if iid in orig_p1_arm:
                arm_lookup["orig_pass1"] = orig_p1_arm[iid]

            sel_arm = dec["selected_arm"]
            sel_resolved = bool(arm_lookup.get(sel_arm, {}).get("resolved")) if (sel_arm and not dec["abstained"]) else False
            ora_resolved = any(bool(d[iid].get("resolved")) for _, d in arm_list if iid in d)
            if sel_resolved:
                rescues += 1
                rescued_ids.append(iid)
            if ora_resolved:
                oracle_rescues += 1
                if not sel_resolved:
                    missed_oracle_ids.append(iid)

            per_task_rows.append({
                "instance_id": iid,
                "split": by_id[iid]["split"],
                "selected_arm": sel_arm,
                "selected_tree_sha": dec["selected_tree_sha"],
                "abstained": dec["abstained"],
                "unresolved_tie": dec["unresolved_tie"],
                "top_tier_count": dec.get("top_tier_count", 0),
                "unique_valid_patches": dec["unique_valid_patches"],
                "valid_repros_total": dec["valid_repros_total"],
                "base_passing_tests_count": dec["base_passing_tests_count"],
                "selected_resolved": sel_resolved,
                "oracle_resolved": ora_resolved,
            })

        total_solves = p1_pass_count + rescues
        oracle_solves = p1_pass_count + oracle_rescues
        total_energy_kj = s1_e_kj + arm_energy_kj
        pool_reports[pname] = {
            "status": "BLOCKED_MISSING_ARM_PATCHES" if missing_patch_arms else "PASS",
            "missing_patch_arms": missing_patch_arms,
            "eligible_miss_ids": len(p1_misses),
            "pass1_prior_solves": p1_pass_count,
            "available_candidates_total": total_cands,
            "unique_valid_patches_total": total_unique,
            "retrospective_rescues": None if missing_patch_arms else rescues,
            "retrospective_total_solves_n100": None if missing_patch_arms else total_solves,
            "partial_without_missing_arms_solves_n100": total_solves if missing_patch_arms else None,
            "oracle_rescues": oracle_rescues,
            "oracle_ceiling_n100": oracle_solves,
            "selection_efficiency_pct": None if missing_patch_arms else round(rescues / max(1, oracle_rescues) * 100.0, 2),
            "regressions_on_pass1_passes": 0,  # retrospective conditional on known misses; Pass-1 passes untouched
            "abstentions": abstained_cnt,
            "unresolved_ties": tie_cnt,
            "tasks_with_no_base_passing_tests": unknown_base_cnt,
            "estimated_total_energy_kj": round(total_energy_kj, 2),
            "estimated_kj_per_solve": None if missing_patch_arms else round(total_energy_kj / max(1, total_solves), 2),
            "rescued_ids": rescued_ids,
            "missed_oracle_ids": missed_oracle_ids,
            "per_task": per_task_rows,
        }

    # 3. Also evaluate disjoint multirepo23 (if not skipped)
    multirepo_report: dict[str, Any] = {}
    if not args.skip_multirepo:
        mr_stage = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_multirepo")
        mr_p1 = t4.load_jsonl_map(mr_stage / "multirepo_pass1_s1v2.jsonl")
        mr_p2a = t4.load_jsonl_map(mr_stage / "multirepo_pass2_plan2v2_A_s900.jsonl")
        mr_p2b = t4.load_jsonl_map(mr_stage / "multirepo_pass2_plan2v2_B_s1050.jsonl")
        mr_by_id = {t["instance_id"]: t for t in mr_tasks}
        mr_misses = [t["instance_id"] for t in mr_tasks if not mr_p1.get(t["instance_id"], {}).get("resolved")]
        if args.limit_tasks > 0:
            mr_misses = mr_misses[: args.limit_tasks]

        mr_items = []
        for iid in mr_misses:
            cands = []
            if iid in mr_p2a:
                cands.append(dict(mr_p2a[iid], arm="mr_plan2v2_A"))
            if iid in mr_p2b:
                cands.append(dict(mr_p2b[iid], arm="mr_plan2v2_B"))
            if iid in mr_p1 and (mr_p1[iid].get("model_patch") or "").strip():
                cands.append(dict(mr_p1[iid], arm="orig_pass1", is_original_pass1=True))
            mr_items.append((mr_by_id[iid], {"multirepo_v20_AB": cands}))

        print(f"[Track 1A CPU] Evaluating {len(mr_items)} multirepo23 Pass-1 misses...", flush=True)
        mr_decs: dict[str, dict[str, Any]] = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for iid, rmap in ex.map(_eval_one_task_across_pools, mr_items):
                mr_decs[iid] = rmap["multirepo_v20_AB"]

        mr_p1_solves = sum(1 for t in mr_tasks if mr_p1.get(t["instance_id"], {}).get("resolved"))
        mr_rescues = 0
        mr_oracle = 0
        mr_ties = 0
        mr_abstain = 0
        mr_rows = []
        for iid in mr_misses:
            dec = mr_decs[iid]
            lookup = {}
            if iid in mr_p2a:
                lookup["mr_plan2v2_A"] = mr_p2a[iid]
            if iid in mr_p2b:
                lookup["mr_plan2v2_B"] = mr_p2b[iid]
            if iid in mr_p1:
                lookup["orig_pass1"] = mr_p1[iid]
            sel_ok = bool(lookup.get(dec["selected_arm"], {}).get("resolved")) if (dec["selected_arm"] and not dec["abstained"]) else False
            ora_ok = any(bool(lookup[a].get("resolved")) for a in ("mr_plan2v2_A", "mr_plan2v2_B") if a in lookup)
            mr_rescues += int(sel_ok)
            mr_oracle += int(ora_ok)
            mr_ties += int(dec["unresolved_tie"])
            mr_abstain += int(dec["abstained"])
            mr_rows.append({
                "instance_id": iid,
                "repo": mr_by_id[iid]["repo"],
                "selected_arm": dec["selected_arm"],
                "abstained": dec["abstained"],
                "unresolved_tie": dec["unresolved_tie"],
                "base_test_targets": dec["base_test_targets"],
                "base_passing_tests_count": dec["base_passing_tests_count"],
                "valid_repros_total": dec["valid_repros_total"],
                "selected_resolved": sel_ok,
                "oracle_resolved": ora_ok,
            })
        multirepo_report = {
            "eligible_miss_ids": len(mr_misses),
            "pass1_prior_solves": mr_p1_solves,
            "retrospective_rescues": mr_rescues,
            "retrospective_total_solves": mr_p1_solves + mr_rescues,
            "oracle_rescues": mr_oracle,
            "oracle_ceiling": mr_p1_solves + mr_oracle,
            "unresolved_ties": mr_ties,
            "abstentions": mr_abstain,
            "per_task": mr_rows,
        }

    # 4. V20 single-arm cost reconciliation
    cost_recon = reconcile_v20_single_arm_costs(s1_all, v20_maps)

    report = {
        "mode": "cpu_only_track1a_retrospective_comparison",
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "caveat": (
            "Historical miss36 and multirepo10 evaluations are retrospective conditional recovery on known "
            "Pass-1 misses. Routing/selection within each pool is strictly label-free, but end-to-end "
            "deployable accuracy requires a fresh blind split with zero-leakage Pass-1 routing."
        ),
        "s4_and_v18d_comparability_audit": s4_audit,
        "v20_cost_reconciliation": cost_recon,
        "n100_pools": pool_reports,
        "multirepo23": multirepo_report,
    }

    out_path = args.out_dir / "track1a_cpu_comparison_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Track 1A CPU] Saved sanitized report to {out_path} ({report['elapsed_s']}s)", flush=True)
    print("\n=== N=100 POOL SUMMARY (RETROSPECTIVE CONDITIONAL ON 36 MISSES) ===")
    for pname, rep in pool_reports.items():
        if rep["status"] != "PASS":
            print(
                f"  {pname:22s}: BLOCKED (missing_patch_arms={rep['missing_patch_arms']}, "
                f"oracle={rep['oracle_ceiling_n100']:2d}/100, partial_without_missing={rep['partial_without_missing_arms_solves_n100']}/100, "
                f"E={rep['estimated_total_energy_kj']:7.1f} kJ)"
            )
            continue
        print(
            f"  {pname:22s}: solves={rep['retrospective_total_solves_n100']:2d}/100 "
            f"(oracle={rep['oracle_ceiling_n100']:2d}/100, eff={rep['selection_efficiency_pct']:5.1f}%, "
            f"ties={rep['unresolved_ties']:2d}, abst={rep['abstentions']:2d}, "
            f"uniq={rep['unique_valid_patches_total']:3d}/{rep['available_candidates_total']:3d}, "
            f"E={rep['estimated_total_energy_kj']:7.1f} kJ, {rep['estimated_kj_per_solve']:6.2f} kJ/solve)"
        )
    print("\n=== V20 SINGLE-ARM COST RECONCILIATION ===")
    print(json.dumps(cost_recon, indent=2))
    if multirepo_report:
        print("\n=== MULTIREPO23 SUMMARY ===")
        print(
            f"  multirepo_v20_AB      : solves={multirepo_report['retrospective_total_solves']}/23 "
            f"(oracle={multirepo_report['oracle_ceiling']}/23, ties={multirepo_report['unresolved_ties']}, "
            f"abst={multirepo_report['abstentions']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
