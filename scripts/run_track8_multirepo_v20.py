#!/usr/bin/env python3
"""
Track 4 (V20) — Cross-Repo Generalization Split (`pytest-dev/pytest`, `pylint-dev/pylint`, `psf/requests`)
Evaluating Promoted V20 (`710d26606`, `daily96k`):
  - Pass 1: `S1-v2` (`minimal`, `max_steps=40`) across all 23 disjoint gold-verified tasks
  - Pass 2: `S6-plan2 v2` (`plan2v2_A` seed=900, `plan2v2_B` seed=1050) + `S5-select v3`
            (zero-leakage Differential Test Synthesis) on Pass-1 misses ONLY.

Zero-Leakage Guarantee:
  - Pass 1, Stage 1 planner, Stage 2 editor, Differential Test Synthesizer, and `S5-select v3`
    NEVER see `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`, or gold `patch`.
  - Uses each task's isolated `mirror_path` and `venv_path` from the Track 4 manifest;
    NEVER modifies `m50`, `holdout50`, or cached v13 venvs.
  - All sandboxes in `/tmp/baki_swebench_sandboxes/` and `/tmp/{repro,plan_repro,diff_repro}.py`
    are cleaned up unconditionally in `finally:` blocks.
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
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

REPO_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_SCRIPTS))
import run_track2_swebench60 as t2  # noqa: E402
import run_track3_swebench80 as t3  # noqa: E402
import run_track4_swebench80_v2 as t4  # noqa: E402
import run_track5_swebench80_n100 as t5  # noqa: E402
import run_track6_swebench80_plan2_v2 as t6  # noqa: E402
import run_track7_swebench80_v20 as t7  # noqa: E402

STAGE_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_multirepo")
MANIFEST_PATH = STAGE_DIR / "swebench_verified_multirepo_manifest.json"
SANDBOX_PARENT = Path("/tmp/baki_swebench_sandboxes")


def resolve_pytest_version(task: dict[str, Any] | str | None) -> tuple[str, tuple[int, ...]]:
    """Resolve pytest version string and tuple from task metadata rather than hardcoding 7.2.0."""
    raw = task.get("version") if isinstance(task, dict) else task
    s = str(raw or "").strip()
    nums = [int(x) for x in re.findall(r"\d+", s)[:3]]
    if not nums:
        raise ValueError(f"Cannot resolve pytest version from task metadata: {raw!r}")
    while len(nums) < 3:
        nums.append(0)
    vtup = tuple(nums)
    vstr = ".".join(str(x) for x in vtup)
    return vstr, vtup


def evaluate_pytest_outcomes(
    res_map: dict[str, str],
    f2p: list[str],
    p2p: list[str],
    *,
    rc: int,
    allowed_p2p_skips: set[str] | None = None,
) -> dict[str, Any]:
    """Grade pytest outcomes strictly: skipped PASS_TO_PASS tests do NOT count as verified passes."""
    allowed_skips = allowed_p2p_skips or set()
    f2p_pass = sum(1 for t in f2p if res_map.get(t) == "PASS")
    f2p_skip = sum(1 for t in f2p if res_map.get(t) == "SKIP")
    p2p_pass = sum(1 for t in p2p if res_map.get(t) == "PASS")
    p2p_skipped = sum(1 for t in p2p if res_map.get(t) == "SKIP")
    p2p_allowed_skip = sum(1 for t in p2p if res_map.get(t) == "SKIP" and t in allowed_skips)
    p2p_missing = sum(1 for t in p2p if t not in res_map)
    p2p_failed = sum(1 for t in p2p if res_map.get(t) == "FAIL")

    # rc in (0, 1) are normal test execution outcomes; >=2 indicates usage/internal/collection/interrupt error
    rc_exec_ok = rc in (0, 1)
    all_f2p_pass = len(f2p) > 0 and f2p_pass == len(f2p)
    all_p2p_pass = (p2p_pass + p2p_allowed_skip) == len(p2p)
    resolved = rc_exec_ok and all_f2p_pass and all_p2p_pass
    return {
        "ok": rc_exec_ok,
        "rc": rc,
        "f2p_pass": f2p_pass,
        "f2p_skipped": f2p_skip,
        "f2p_total": len(f2p),
        "p2p_pass": p2p_pass,
        "p2p_skipped": p2p_skipped,
        "p2p_failed": p2p_failed,
        "p2p_missing": p2p_missing,
        "p2p_total": len(p2p),
        "all_f2p_pass": all_f2p_pass,
        "all_p2p_pass": all_p2p_pass,
        "resolved": resolved,
    }


def _export_custom(
    mirror_path: Path,
    repo_key: str,
    base_commit: str,
    dest: Path,
    *,
    task_version: str | None = None,
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    p_arc = subprocess.Popen(["git", "--git-dir", str(mirror_path), "archive", base_commit], stdout=subprocess.PIPE)
    p_tar = subprocess.Popen(["tar", "-x", "-C", str(dest)], stdin=p_arc.stdout, stderr=subprocess.PIPE)
    assert p_arc.stdout is not None
    p_arc.stdout.close()
    _, tar_err = p_tar.communicate(timeout=120)
    p_arc.wait(timeout=120)
    if p_arc.returncode != 0 or p_tar.returncode != 0:
        raise RuntimeError(f"git archive {mirror_path}@{base_commit} failed: {tar_err.decode(errors='replace')}")
    if repo_key == "pytest":
        vfile = dest / "src" / "_pytest" / "_version.py"
        if vfile.parent.is_dir() and not vfile.exists():
            if not task_version:
                raise RuntimeError("pytest export requires task_version metadata to generate _version.py")
            vstr, vtup = resolve_pytest_version(task_version)
            vfile.write_text(f'version = "{vstr}"\nversion_tuple = {vtup!r}\n', encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(dest), check=True)
    subprocess.run(["git", "config", "user.email", "eval@baki.local"], cwd=str(dest), check=True)
    subprocess.run(["git", "config", "user.name", "BAKI Eval"], cwd=str(dest), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(dest), check=True)
    subprocess.run(["git", "commit", "-q", "-m", f"base {base_commit[:12]}"], cwd=str(dest), check=True)


def _run_pytest_venv(
    venv_path: Path,
    repo_key: str,
    sandbox: Path,
    test_patch: str,
    f2p: list[str],
    p2p: list[str],
    timeout_s: int = 90,
) -> dict[str, Any]:
    vbin = venv_path / "bin"
    py = str(vbin / "python")
    env = os.environ.copy()
    env["PATH"] = f"{vbin}:{env.get('PATH', '')}"
    src_root = sandbox / "src" if (sandbox / "src").is_dir() else sandbox
    env["PYTHONPATH"] = f"{src_root}:{sandbox}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    test_files = [f for f in t2.prep.extract_test_files_from_patch(test_patch) if f.endswith(".py")]
    if not test_files:
        test_files = sorted({t.split("::")[0] for t in (f2p + p2p) if "::" in t})
    if repo_key == "pytest":
        cmd = [py, "-m", "pytest", "-rA", "--tb=short", *test_files]
    else:
        cmd = [py, "-m", "pytest", "-rA", "--tb=short", "-o", "addopts=", *test_files]
    try:
        proc = subprocess.run(cmd, cwd=str(sandbox), env=env, capture_output=True, text=True, timeout=timeout_s)
        out = proc.stdout + "\n" + proc.stderr
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout", "f2p_pass": 0, "f2p_total": len(f2p), "p2p_pass": 0, "p2p_total": len(p2p), "resolved": False}
    res_map = t2.prep.parse_pytest_results(out)
    graded = evaluate_pytest_outcomes(res_map, f2p, p2p, rc=proc.returncode)
    graded["tail"] = out[-500:]
    if not graded["ok"]:
        graded["error"] = f"pytest_rc_{proc.returncode}"
    return graded


@contextmanager
def _bind_task_env(task: dict[str, Any]) -> Iterator[None]:
    """
    Temporarily bind `prep.export_clean_sandbox`, `prep.VENVS`, and `t2.grade_patch_clean`
    for a multirepo task carrying custom `mirror_path` and `venv_path` without mutating any files.
    """
    mirror_path = Path(task["mirror_path"])
    venv_path = Path(task["venv_path"])
    repo_key = task["repo_key"]

    orig_export = t2.prep.export_clean_sandbox
    orig_grade = t2.grade_patch_clean
    orig_venvs = t2.prep.VENVS
    orig_run_repro = t5._run_repro_in_sandbox

    # Build a temporary symlink dir mapping `<tmp>/venvs/<repo_key> -> venv_path`
    tmp_vroot = Path(tempfile.mkdtemp(prefix="baki_mr_vroot_", dir="/tmp"))
    try:
        (tmp_vroot / repo_key).symlink_to(venv_path)

        def _patched_export(rk: str, bc: str, dest: Path) -> None:
            if rk == repo_key:
                _export_custom(mirror_path, rk, bc, dest, task_version=task.get("version"))
            else:
                orig_export(rk, bc, dest)

        def _patched_grade(tk: dict[str, Any], model_patch: str) -> dict[str, Any]:
            if not (model_patch or "").strip():
                return {"resolved": False, "reason": "empty_patch", "f2p_pass": 0, "f2p_total": len(tk["FAIL_TO_PASS"]), "p2p_pass": 0, "p2p_total": len(tk["PASS_TO_PASS"])}
            SANDBOX_PARENT.mkdir(parents=True, exist_ok=True)
            td = Path(tempfile.mkdtemp(prefix=f"grade_mr_{tk['instance_id']}_", dir=str(SANDBOX_PARENT)))
            try:
                _export_custom(Path(tk["mirror_path"]), tk["repo_key"], tk["base_commit"], td, task_version=tk.get("version"))
                ok_m, msg_m = t2.prep.apply_patch_str(td, model_patch)
                if not ok_m:
                    return {"resolved": False, "reason": f"model_patch_apply_failed:{msg_m[:80]}", "f2p_pass": 0, "f2p_total": len(tk["FAIL_TO_PASS"]), "p2p_pass": 0, "p2p_total": len(tk["PASS_TO_PASS"])}
                ok_t, msg_t = t2.prep.apply_patch_str(td, tk["test_patch"])
                if not ok_t:
                    return {"resolved": False, "reason": f"test_patch_apply_failed:{msg_t[:80]}", "f2p_pass": 0, "f2p_total": len(tk["FAIL_TO_PASS"]), "p2p_pass": 0, "p2p_total": len(tk["PASS_TO_PASS"])}
                res = _run_pytest_venv(Path(tk["venv_path"]), tk["repo_key"], td, tk["test_patch"], tk["FAIL_TO_PASS"], tk["PASS_TO_PASS"], timeout_s=90)
                return {
                    "resolved": bool(res.get("resolved")),
                    "reason": "ok" if res.get("resolved") else (res.get("error") or "tests_failed"),
                    "f2p_pass": res.get("f2p_pass", 0),
                    "f2p_total": res.get("f2p_total", len(tk["FAIL_TO_PASS"])),
                    "p2p_pass": res.get("p2p_pass", 0),
                    "p2p_total": res.get("p2p_total", len(tk["PASS_TO_PASS"])),
                    "all_f2p_pass": bool(res.get("all_f2p_pass")),
                    "all_p2p_pass": bool(res.get("all_p2p_pass")),
                }
            finally:
                shutil.rmtree(td, ignore_errors=True)

        def _patched_run_repro(root: Path, rk: str, script_content: str, timeout_s: int = 20) -> tuple[bool, int | None, str]:
            vbin = venv_path / "bin"
            py = str(vbin / "python")
            env = os.environ.copy()
            env["PATH"] = f"{vbin}:{env.get('PATH', '')}"
            src_root = root / "src" if (root / "src").is_dir() else root
            env["PYTHONPATH"] = f"{src_root}:{root}"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            tf = root / "_baki_tmp_repro.py"
            try:
                tf.write_text(script_content, encoding="utf-8")
                proc = subprocess.run([py, str(tf)], cwd=str(root), env=env, capture_output=True, text=True, timeout=timeout_s)
                out = (proc.stdout or "") + "\n" + (proc.stderr or "")
                return (proc.returncode == 0), proc.returncode, out[-1200:]
            except subprocess.TimeoutExpired:
                return False, None, "TIMEOUT"
            finally:
                try:
                    tf.unlink()
                except OSError:
                    pass

        t2.prep.export_clean_sandbox = _patched_export
        t2.prep.VENVS = tmp_vroot
        t2.grade_patch_clean = _patched_grade
        t5._run_repro_in_sandbox = _patched_run_repro
        yield
    finally:
        t2.prep.export_clean_sandbox = orig_export
        t2.prep.VENVS = orig_venvs
        t2.grade_patch_clean = orig_grade
        t5._run_repro_in_sandbox = orig_run_repro
        shutil.rmtree(tmp_vroot, ignore_errors=True)


def run_pass1_s1v2_multirepo(
    tasks: list[dict[str, Any]],
    out_jsonl: Path,
    guard: t2.SyncGpuGuard,
    *,
    resume: bool,
    max_steps: int = 40,
) -> dict[str, dict[str, Any]]:
    done = t4.load_jsonl_map(out_jsonl) if resume else {}
    if not resume and out_jsonl.exists():
        out_jsonl.unlink()
    for idx, task in enumerate(tasks, 1):
        iid = task["instance_id"]
        if iid in done:
            print(f"[Pass1 S1-v2 {idx:02d}/{len(tasks)}] RESUME {iid} res={done[iid]['resolved']} steps={done[iid].get('steps')}", flush=True)
            continue
        print(f"[Pass1 S1-v2 {idx:02d}/{len(tasks)}] RUN {iid} ({task['repo']}, {task['difficulty']}) ...", flush=True)
        with _bind_task_env(task):
            rec, _ = t4.run_episode_v2(
                task,
                arm="s1v2_multirepo",
                effort="minimal",
                max_steps=max_steps,
                nudge_step=16,
                urgent_step=26,
                guard=guard,
                localization_files=None,
                enable_empty_revert_guard=False,
                capture_handoff=False,
                seed_offset=0,
            )
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        done[iid] = rec
        print(
            f"[Pass1 S1-v2 {idx:02d}/{len(tasks)}] DONE {iid} res={rec['resolved']} "
            f"steps={rec.get('steps')} patch={rec.get('patch_chars')}B wall={rec.get('wall_s')}s",
            flush=True,
        )
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--out-dir", type=Path, default=STAGE_DIR)
    ap.add_argument("--summary-out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = man["tasks"]
    by_id = {t["instance_id"]: t for t in tasks}
    rt_info = t2.detect_runtime_info()
    print(f"Track 4 (V20) Cross-Repo Generalization: n={len(tasks)}, repos={man['by_repo']}", flush=True)

    guard = t2.SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)

    p1_path = args.out_dir / "multirepo_pass1_s1v2.jsonl"
    p2a_path = args.out_dir / "multirepo_pass2_plan2v2_A_s900.jsonl"
    p2b_path = args.out_dir / "multirepo_pass2_plan2v2_B_s1050.jsonl"
    diff_cache_path = args.out_dir / "multirepo_diff_synth_cache.jsonl"

    if not args.score_only:
        p1_map = run_pass1_s1v2_multirepo(tasks, p1_path, guard, resume=args.resume, max_steps=40)
    else:
        p1_map = t4.load_jsonl_map(p1_path)

    p1_misses = [t["instance_id"] for t in tasks if not p1_map.get(t["instance_id"], {}).get("resolved")]
    print(f"[Track 4] Pass 1 S1-v2 resolved: {len(tasks) - len(p1_misses)}/{len(tasks)} | Pass-1 misses: {len(p1_misses)}", flush=True)

    p2a_map = t4.load_jsonl_map(p2a_path) if (args.resume or args.score_only) else {}
    p2b_map = t4.load_jsonl_map(p2b_path) if (args.resume or args.score_only) else {}
    if not args.score_only:
        if not args.resume:
            for p in (p2a_path, p2b_path):
                if p.exists():
                    p.unlink()
        for arm_name, seed, out_p, store in (
            ("mr_plan2v2_A", 900, p2a_path, p2a_map),
            ("mr_plan2v2_B", 1050, p2b_path, p2b_map),
        ):
            for idx, iid in enumerate(p1_misses, 1):
                if iid in store:
                    print(f"[{arm_name} {idx:02d}/{len(p1_misses)}] RESUME {iid} res={store[iid]['resolved']}", flush=True)
                    continue
                task = by_id[iid]
                print(f"[{arm_name} {idx:02d}/{len(p1_misses)}] RUN {iid} ({task['repo']}) ...", flush=True)
                with _bind_task_env(task):
                    rec = t7.run_episode_s6_plan2_v2(
                        task,
                        arm=arm_name,
                        seed_offset=seed,
                        stage1_max_steps=14,
                        stage1_early_emit=12,
                        stage2_max_steps=45,
                        nudge_step=14,
                        urgent_step=28,
                        forced_edit_step1=35,
                        forced_edit_step2=40,
                        guard=guard,
                    )
                with out_p.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                store[iid] = rec
                print(
                    f"[{arm_name} {idx:02d}/{len(p1_misses)}] DONE {iid} res={rec['resolved']} "
                    f"s1={rec['stage1_steps']}s s2={rec['steps']}s patch={rec['patch_chars']}B wall={rec['wall_s']}s",
                    flush=True,
                )

    # Zero-Leakage S5-select v3 across {mr_plan2v2_A, mr_plan2v2_B} on Pass-1 misses
    diff_cache = t7._load_diff_cache(diff_cache_path)
    s1_res = {t["instance_id"]: bool(p1_map.get(t["instance_id"], {}).get("resolved")) for t in tasks}
    p2a_res = {iid: (s1_res[iid] or bool(p2a_map.get(iid, {}).get("resolved"))) for iid in s1_res}
    p2b_res = {iid: (s1_res[iid] or bool(p2b_map.get(iid, {}).get("resolved"))) for iid in s1_res}
    v2_res = dict(s1_res)
    v3_res = dict(s1_res)
    ora_res = dict(s1_res)
    decisions: dict[str, dict[str, Any]] = {}
    synth_trig = synth_valid = synth_changed = 0
    synth_e_j = 0.0

    for iid in p1_misses:
        cands = []
        if iid in p2a_map:
            cands.append(dict(p2a_map[iid], arm="mr_plan2v2_A"))
        if iid in p2b_map:
            cands.append(dict(p2b_map[iid], arm="mr_plan2v2_B"))
        if not cands:
            continue
        with _bind_task_env(by_id[iid]):
            dec_v2 = t6.select_best_candidate_zero_leakage_v2(by_id[iid], cands)
            dec_v3 = t7.select_best_candidate_zero_leakage_v3(
                by_id[iid], cands,
                diff_cache=diff_cache, diff_cache_path=diff_cache_path,
                guard=None if args.score_only else guard,
                enable_synth=(not args.score_only),
            )
        decisions[iid] = dec_v3
        if dec_v3.get("diff_synth_triggered"):
            synth_trig += 1
        if dec_v3.get("diff_synth_valid"):
            synth_valid += 1
        if dec_v3.get("diff_synth_changed_winner"):
            synth_changed += 1
        synth_e_j += float(dec_v3.get("diff_synth_energy_j") or 0.0)
        by_arm = {c["arm"]: c for c in cands}
        v2_res[iid] = bool(by_arm[dec_v2["selected_arm"]].get("resolved"))
        v3_res[iid] = bool(by_arm[dec_v3["selected_arm"]].get("resolved"))
        ora_res[iid] = any(bool(c.get("resolved")) for c in cands)

    # Energy & per-repo breakdown
    p1_e_j = sum((p1_map.get(t["instance_id"], {}).get("gpu") or {}).get("est_energy_j") or 0.0 for t in tasks)
    p2_e_j = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in p2a_map.values()) + \
             sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in p2b_map.values())
    tot_e_kj = round((p1_e_j + p2_e_j + synth_e_j) / 1000.0, 2)
    k_v3 = sum(1 for v in v3_res.values() if v)
    k_p1 = sum(1 for v in s1_res.values() if v)

    by_repo: dict[str, dict[str, Any]] = {}
    by_diff: dict[str, dict[str, Any]] = {}
    for t in tasks:
        iid = t["instance_id"]
        for tbl, key in ((by_repo, t["repo"]), (by_diff, t["difficulty"])):
            r = tbl.setdefault(key, {"total": 0, "pass1_s1v2": 0, "plan2v2_A": 0, "plan2v2_B": 0, "s5_v2": 0, "s5_v3": 0, "oracle": 0})
            r["total"] += 1
            r["pass1_s1v2"] += int(s1_res[iid])
            r["plan2v2_A"] += int(p2a_res[iid])
            r["plan2v2_B"] += int(p2b_res[iid])
            r["s5_v2"] += int(v2_res[iid])
            r["s5_v3"] += int(v3_res[iid])
            r["oracle"] += int(ora_res[iid])

    summary = {
        "runtime": rt_info,
        "dataset": {
            "name": man["name"],
            "total": len(tasks),
            "disjoint_from_m50_and_holdout50": True,
            "flask_note": man.get("flask_note", ""),
            "by_repo": man["by_repo"],
            "by_difficulty": man["by_difficulty"],
        },
        "results": {
            "pass1_s1v2": {
                **t7._wilson_dict(k_p1, len(tasks)),
                "energy_kj": round(p1_e_j / 1000.0, 2),
                "kj_per_solve": round((p1_e_j / 1000.0) / max(1, k_p1), 2),
            },
            "two_tier_plan2v2_A": t7._wilson_dict(sum(1 for v in p2a_res.values() if v), len(tasks)),
            "two_tier_plan2v2_B": t7._wilson_dict(sum(1 for v in p2b_res.values() if v), len(tasks)),
            "two_tier_s5select_v2": t7._wilson_dict(sum(1 for v in v2_res.values() if v), len(tasks)),
            "two_tier_s5select_v3": {
                **t7._wilson_dict(k_v3, len(tasks)),
                "rescues_of_misses": k_v3 - k_p1,
                "misses_total": len(p1_misses),
                "diff_synth_triggered": synth_trig,
                "diff_synth_valid": synth_valid,
                "diff_synth_changed_winner": synth_changed,
                "total_energy_kj": tot_e_kj,
                "kj_per_solve": round(tot_e_kj / max(1, k_v3), 2),
            },
            "oracle_pass1_plus_plan2v2_AB": t7._wilson_dict(sum(1 for v in ora_res.values() if v), len(tasks)),
        },
        "by_repo": by_repo,
        "by_difficulty": by_diff,
        "per_task": [
            {
                "instance_id": t["instance_id"],
                "repo": t["repo"],
                "version": t["version"],
                "difficulty": t["difficulty"],
                "pass1_resolved": s1_res[t["instance_id"]],
                "plan2v2_A_resolved": bool(p2a_map.get(t["instance_id"], {}).get("resolved")),
                "plan2v2_B_resolved": bool(p2b_map.get(t["instance_id"], {}).get("resolved")),
                "s5_v3_picked": decisions.get(t["instance_id"], {}).get("selected_arm"),
                "s5_v3_resolved": v3_res[t["instance_id"]],
                "oracle_resolved": ora_res[t["instance_id"]],
            }
            for t in tasks
        ],
    }

    out_sum = args.out_dir / "v20_track4_multirepo_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== TRACK 4 (V20) CROSS-REPO GENERALIZATION SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
