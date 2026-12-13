#!/usr/bin/env python3
"""
Build a strictly disjoint, 100% gold-verified `blind25` SWE-bench Verified manifest
(`n = 25`, 0 overlap with `m50`, `holdout50`, and `multirepo23`).

Strict Gold-Verification Gate (CPU-only, zero network, zero venv mutation):
  1. Uses existing verified mirrors & venvs (v13 swebench_work + v20 stage_multirepo).
  2. Resolves pytest `_version.py` strictly from `task["version"]` metadata.
  3. Requires EVERY `FAIL_TO_PASS` test to FAIL on unpatched `base_commit`
     (and PASS on `base_commit + gold patch`).
  4. Requires EVERY `PASS_TO_PASS` test to genuinely PASS (never `SKIP`!) on BOTH
     unpatched `base_commit` AND `base_commit + gold patch`.
  5. Cleans up all temporary sandboxes unconditionally in `finally:`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import types

# Pure CPU manifest builder: prevent hermes_bootstrap from re-execing into another Python
sys.modules.setdefault("hermes_bootstrap", types.ModuleType("hermes_bootstrap"))
_h_pkg = types.ModuleType("hermes_cli")
_h_mw = types.ModuleType("hermes_cli.middleware")
_h_mw.apply_llm_request_middleware = lambda payload, **kw: types.SimpleNamespace(payload=payload, trace=[])
_h_pkg.middleware = _h_mw
sys.modules.setdefault("hermes_cli", _h_pkg)
sys.modules.setdefault("hermes_cli.middleware", _h_mw)

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_track2_swebench60 as t2  # noqa: E402
import run_track8_multirepo_v20 as t8  # noqa: E402
import run_track9_s5select_v4 as t9  # noqa: E402

PQ_PATH = Path(
    "/home/asens/.cache/huggingface/hub/datasets--princeton-nlp--SWE-bench_Verified/"
    "snapshots/c104f840cc67f8b6eec6f759ebc8b2693d585d4a/data/test-00000-of-00001.parquet"
)
M50_PATH = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work/swebench_verified_50_manifest.json")
H50_PATH = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v17-staging/stage_swebench80_v2/swebench_verified_holdout_50_manifest.json")
MR23_PATH = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_multirepo/swebench_verified_multirepo_manifest.json")

V13_WORK = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work")
V20_MR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_multirepo")
DEFAULT_OUT = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v21-staging/stage_blind25/swebench_verified_blind25_manifest.json")
SANDBOX_PARENT = Path("/tmp/baki_swebench_sandboxes")

REPO_MAP: dict[str, dict[str, Any]] = {
    "django/django": {
        "repo_key": "django",
        "mirror_path": str(V13_WORK / "mirrors" / "django.git"),
        "venv_path": str(V13_WORK / "venvs" / "django"),
        "min_ver": (4, 0),
        "quota": 11,
        "diff_quota": {"<15 min fix": 4, "15 min - 1 hour": 5, "1-4 hours": 2},
    },
    "sympy/sympy": {
        "repo_key": "sympy",
        "mirror_path": str(V13_WORK / "mirrors" / "sympy.git"),
        "venv_path": str(V13_WORK / "venvs" / "sympy"),
        "min_ver": (1, 8),
        "quota": 6,
        "diff_quota": {"<15 min fix": 2, "15 min - 1 hour": 3, "1-4 hours": 1},
    },
    "sphinx-doc/sphinx": {
        "repo_key": "sphinx",
        "mirror_path": str(V13_WORK / "mirrors" / "sphinx.git"),
        "venv_path": str(V13_WORK / "venvs" / "sphinx"),
        "min_ver": (4, 3),
        "quota": 4,
        "diff_quota": {"<15 min fix": 2, "15 min - 1 hour": 2},
    },
    "pytest-dev/pytest": {
        "repo_key": "pytest",
        "mirror_path": str(V13_WORK / "mirrors" / "pytest.git"),
        "venv_path": str(V20_MR / "venvs" / "pytest") if (V20_MR / "venvs" / "pytest").is_dir() else str(V13_WORK / "venvs" / "pytest"),
        "min_ver": (5, 0),
        "quota": 2,
        "diff_quota": {},
    },
    "pylint-dev/pylint": {
        "repo_key": "pylint",
        "mirror_path": str(V13_WORK / "mirrors" / "pylint.git"),
        "venv_path": str(V20_MR / "venvs" / "pylint") if (V20_MR / "venvs" / "pylint").is_dir() else str(V13_WORK / "venvs" / "pylint"),
        "min_ver": (2, 10),
        "quota": 1,
        "diff_quota": {},
    },
    "psf/requests": {
        "repo_key": "requests",
        "mirror_path": str(V20_MR / "mirrors" / "requests.git"),
        "venv_path": str(V20_MR / "venvs" / "requests"),
        "min_ver": (2, 0),
        "quota": 1,
        "diff_quota": {},
    },
}


def _ver_tuple(v: str) -> tuple[int, ...]:
    return t2.prep.ver_tuple(str(v or "0"))


def _parse_json_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str):
        return [str(x) for x in json.loads(val)]
    return []


def grade_task_strict(task: dict[str, Any], model_patch: str, *, timeout_s: int = 90) -> dict[str, Any]:
    """
    Strict official test grader:
      - NEVER counts SKIP as PASS for FAIL_TO_PASS or PASS_TO_PASS.
      - Uses task's exact mirror_path, venv_path, and metadata-derived pytest version.
      - Cleans up private scratch & sandbox unconditionally.
    """
    SANDBOX_PARENT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"sgrade_{task['instance_id']}_", dir=str(SANDBOX_PARENT)))
    scr = Path(tempfile.mkdtemp(prefix=f"sgradescr_{task['instance_id']}_", dir=str(SANDBOX_PARENT)))
    f2p = task["FAIL_TO_PASS"]
    p2p = task["PASS_TO_PASS"]
    try:
        t9._export_task_sandbox(task, td)
        if model_patch.strip():
            ok_m, msg_m = t2.prep.apply_patch_str(td, model_patch)
            if not ok_m:
                return {"ok": False, "resolved": False, "reason": f"model_patch_apply_failed:{msg_m[:80]}", "f2p_pass": 0, "f2p_total": len(f2p), "p2p_pass": 0, "p2p_total": len(p2p), "p2p_skipped": 0}
        ok_t, msg_t = t2.prep.apply_patch_str(td, task["test_patch"])
        if not ok_t:
            return {"ok": False, "resolved": False, "reason": f"test_patch_apply_failed:{msg_t[:80]}", "f2p_pass": 0, "f2p_total": len(f2p), "p2p_pass": 0, "p2p_total": len(p2p), "p2p_skipped": 0}

        py, env = t9._task_python_env(task, td, scr)
        rk = task["repo_key"]
        test_files = [f for f in t2.prep.extract_test_files_from_patch(task["test_patch"]) if f.endswith(".py")]

        if rk == "django":
            labels = t2.prep.django_test_labels_from_patch(task["test_patch"])
            if not labels:
                return {"ok": False, "resolved": False, "reason": "no_django_labels", "f2p_pass": 0, "f2p_total": len(f2p), "p2p_pass": 0, "p2p_total": len(p2p), "p2p_skipped": 0}
            cmd = [py, "tests/runtests.py", "--verbosity", "2", "--parallel", "1", *labels]
            rc, out, timed_out = t9._run_subprocess_isolated(cmd, cwd=td, env=env, timeout_s=timeout_s)
            if timed_out:
                return {"ok": False, "resolved": False, "reason": "timeout", "f2p_pass": 0, "f2p_total": len(f2p), "p2p_pass": 0, "p2p_total": len(p2p), "p2p_skipped": 0}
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
                "all_f2p_pass": len(f2p) > 0 and f2p_pass == len(f2p),
                "all_p2p_pass": p2p_pass == len(p2p),
            }

        if not test_files:
            test_files = sorted({t.split("::")[0] for t in (f2p + p2p) if "::" in t})
        if rk == "pytest":
            cmd = [py, "-m", "pytest", "-rA", "--tb=short", *test_files]
        else:
            cmd = [py, "-m", "pytest", "-rA", "--tb=short", "-o", "addopts=", *test_files]
        rc, out, timed_out = t9._run_subprocess_isolated(cmd, cwd=td, env=env, timeout_s=timeout_s)
        if timed_out:
            return {"ok": False, "resolved": False, "reason": "timeout", "f2p_pass": 0, "f2p_total": len(f2p), "p2p_pass": 0, "p2p_total": len(p2p), "p2p_skipped": 0}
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


def gold_verify_candidate(task: dict[str, Any]) -> tuple[bool, str]:
    """Strict 2-step gold verification: base fails F2P + passes 100% P2P; gold passes 100% F2P + 100% P2P."""
    base_res = grade_task_strict(task, "", timeout_s=75)
    if not base_res.get("ok"):
        return False, f"base_not_ok:{base_res.get('reason')}"
    if base_res["f2p_pass"] != 0:
        return False, f"base_f2p_passed:{base_res['f2p_pass']}/{base_res['f2p_total']}"
    if not base_res.get("all_p2p_pass"):
        return False, f"base_p2p_failed:{base_res['p2p_pass']}/{base_res['p2p_total']}(skip={base_res.get('p2p_skipped', 0)})"

    gold_res = grade_task_strict(task, task["patch"], timeout_s=75)
    if not gold_res.get("resolved"):
        return False, (
            f"gold_failed:f2p={gold_res['f2p_pass']}/{gold_res['f2p_total']},"
            f"p2p={gold_res['p2p_pass']}/{gold_res['p2p_total']}(skip={gold_res.get('p2p_skipped', 0)},rc={gold_res.get('rc')})"
        )
    return True, "gold_verified_strict"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build strict gold-verified disjoint blind25 manifest")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--target-n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    t0 = time.monotonic()
    m50 = {t["instance_id"] for t in json.loads(M50_PATH.read_text())["tasks"]}
    h50 = {t["instance_id"] for t in json.loads(H50_PATH.read_text())["tasks"]}
    mr23 = {t["instance_id"] for t in json.loads(MR23_PATH.read_text())["tasks"]}
    used = m50 | h50 | mr23

    raw_rows = pq.read_table(PQ_PATH).to_pylist()
    rng = random.Random(args.seed)

    # Group eligible unused candidates per repo
    cands_by_repo: dict[str, list[dict[str, Any]]] = {r: [] for r in REPO_MAP}
    for row in raw_rows:
        repo = row["repo"]
        iid = row["instance_id"]
        if repo not in REPO_MAP or iid in used:
            continue
        spec = REPO_MAP[repo]
        if not Path(spec["mirror_path"]).exists() or not Path(spec["venv_path"]).exists():
            continue
        if _ver_tuple(row["version"]) < spec["min_ver"]:
            continue
        f2p = _parse_json_list(row["FAIL_TO_PASS"])
        p2p = _parse_json_list(row["PASS_TO_PASS"])
        if not f2p:
            continue
        cands_by_repo[repo].append({
            "instance_id": iid,
            "split": "blind25",
            "repo": repo,
            "repo_key": spec["repo_key"],
            "version": str(row["version"]),
            "base_commit": str(row["base_commit"]),
            "difficulty": str(row.get("difficulty") or "unknown"),
            "problem_statement": str(row["problem_statement"]),
            "patch": str(row["patch"]),
            "test_patch": str(row["test_patch"]),
            "FAIL_TO_PASS": f2p,
            "PASS_TO_PASS": p2p,
            "mirror_path": spec["mirror_path"],
            "venv_path": spec["venv_path"],
        })

    for repo in cands_by_repo:
        cands_by_repo[repo].sort(key=lambda x: x["instance_id"])
        rng.shuffle(cands_by_repo[repo])

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    rejected_log: list[dict[str, str]] = []

    # Pass 1: Fill per-repo & per-difficulty stratified quotas
    for repo, spec in REPO_MAP.items():
        quota = spec["quota"]
        diff_q = dict(spec.get("diff_quota") or {})
        got_repo = 0
        got_diff: Counter[str] = Counter()
        print(f"[blind25] Verifying {repo} (target={quota}, pool={len(cands_by_repo[repo])})...", flush=True)

        # First pass respecting difficulty quotas
        remaining_for_repo = []
        for cand in cands_by_repo[repo]:
            if got_repo >= quota:
                break
            d = cand["difficulty"]
            if diff_q and got_diff[d] >= diff_q.get(d, 0):
                remaining_for_repo.append(cand)
                continue
            ok, reason = gold_verify_candidate(cand)
            if ok:
                selected.append(cand)
                selected_ids.add(cand["instance_id"])
                got_repo += 1
                got_diff[d] += 1
                print(f"  PASS [{len(selected):2d}/{args.target_n}] {cand['instance_id']} ({d})", flush=True)
            else:
                rejected_log.append({"instance_id": cand["instance_id"], "repo": repo, "reason": reason})
                print(f"  skip {cand['instance_id']}: {reason}", flush=True)

        # Backfill within repo if any difficulty bucket ran short
        for cand in remaining_for_repo:
            if got_repo >= quota:
                break
            ok, reason = gold_verify_candidate(cand)
            if ok:
                selected.append(cand)
                selected_ids.add(cand["instance_id"])
                got_repo += 1
                print(f"  PASS [{len(selected):2d}/{args.target_n}] {cand['instance_id']} ({cand['difficulty']}, backfill)", flush=True)
            else:
                rejected_log.append({"instance_id": cand["instance_id"], "repo": repo, "reason": reason})

    # Backfill from django/sympy/sphinx if any small repo couldn't hit quota
    for repo in ("django/django", "sympy/sympy", "sphinx-doc/sphinx"):
        if len(selected) >= args.target_n:
            break
        for cand in cands_by_repo[repo]:
            if len(selected) >= args.target_n:
                break
            if cand["instance_id"] in selected_ids or any(r["instance_id"] == cand["instance_id"] for r in rejected_log):
                continue
            ok, reason = gold_verify_candidate(cand)
            if ok:
                selected.append(cand)
                selected_ids.add(cand["instance_id"])
                print(f"  PASS [{len(selected):2d}/{args.target_n}] {cand['instance_id']} (global backfill)", flush=True)
            else:
                rejected_log.append({"instance_id": cand["instance_id"], "repo": repo, "reason": reason})

    if len(selected) != args.target_n:
        raise RuntimeError(f"Could only verify {len(selected)}/{args.target_n} tasks")

    # Strict disjointness & completeness assertion
    t9.validate_manifest_tasks(
        selected,
        split_groups={
            "m50": m50,
            "holdout50": h50,
            "multirepo23": mr23,
            "blind25": selected_ids,
        },
    )

    manifest = {
        "name": "SWE-bench Verified Disjoint Blind Split (blind25, 100% strict gold-verified, SKIP != PASS)",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "total": len(selected),
        "disjoint_from": ["m50", "holdout50", "multirepo23"],
        "by_repo": dict(Counter(t["repo"] for t in selected)),
        "by_difficulty": dict(Counter(t["difficulty"] for t in selected)),
        "rejected_during_verification_count": len(rejected_log),
        "tasks": selected,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_txt = json.dumps(manifest, indent=2) + "\n"
    args.out.write_text(raw_txt, encoding="utf-8")
    msha = hashlib.sha256(raw_txt.encode("utf-8")).hexdigest()
    print(f"\n[blind25] FROZEN manifest saved to {args.out} ({round(time.monotonic() - t0, 1)}s)", flush=True)
    print(f"  SHA-256: {msha}", flush=True)
    print(f"  by_repo: {manifest['by_repo']}", flush=True)
    print(f"  by_difficulty: {manifest['by_difficulty']}", flush=True)
    print(f"  rejected_during_verification: {len(rejected_log)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
