#!/usr/bin/env python3
"""
Build a strictly disjoint, 100% gold-verified `trackb30` SWE-bench Verified manifest
(`n = 30`, 0 overlap with `m50`, `holdout50`, `multirepo23`, and `blind25`).

Strict Gold-Verification Gate (CPU-only, zero network, zero venv mutation):
  1. Reuses `build_blind25_manifest.py` strict `SKIP != PASS` gold verifier.
  2. Excludes every instance_id from `m50`, `holdout50`, `multirepo23`, and `blind25`.
  3. Requires EVERY `FAIL_TO_PASS` test to FAIL on unpatched `base_commit`
     and PASS on `base_commit + gold patch`.
  4. Requires EVERY `PASS_TO_PASS` test to genuinely PASS (never `SKIP`!) on BOTH
     unpatched `base_commit` AND `base_commit + gold patch`.
  5. Cleans up all temporary sandboxes unconditionally.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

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

import build_blind25_manifest as b25  # noqa: E402
import run_track9_s5select_v4 as t9  # noqa: E402

BLIND25_PATH = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v21-staging/stage_blind25/swebench_verified_blind25_manifest.json")
DEFAULT_OUT = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v22-trackb/swebench_verified_trackb30_manifest.json")

TRACKB30_QUOTAS: dict[str, dict[str, Any]] = {
    "django/django": {
        "quota": 16,
        "min_ver": (3, 0),
        "diff_quota": {"<15 min fix": 5, "15 min - 1 hour": 8, "1-4 hours": 3},
    },
    "sympy/sympy": {
        "quota": 8,
        "min_ver": (1, 0),
        "diff_quota": {"<15 min fix": 3, "15 min - 1 hour": 4, "1-4 hours": 1},
    },
    "sphinx-doc/sphinx": {
        "quota": 4,
        "min_ver": (3, 0),
        "diff_quota": {"<15 min fix": 2, "15 min - 1 hour": 2},
    },
    "pytest-dev/pytest": {
        "quota": 1,
        "min_ver": (4, 0),
        "venv_override": str(b25.V20_MR / "venvs" / "pytest_py39"),
        "diff_quota": {},
    },
    "pylint-dev/pylint": {
        "quota": 1,
        "min_ver": (2, 0),
        "venv_override": str(b25.V20_MR / "venvs" / "pylint_30"),
        "diff_quota": {},
    },
}


def _load_ids(path: Path) -> set[str]:
    d = json.loads(path.read_text(encoding="utf-8"))
    items = d if isinstance(d, list) else d.get("tasks", d.get("instances", []))
    return {str(x["instance_id"]) for x in items}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build disjoint gold-verified trackb30 manifest")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--target-n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    t0 = time.monotonic()
    m50 = _load_ids(b25.M50_PATH)
    h50 = _load_ids(b25.H50_PATH)
    mr23 = _load_ids(b25.MR23_PATH)
    bl25 = _load_ids(BLIND25_PATH)
    excluded = m50 | h50 | mr23 | bl25
    print(f"[trackb30] Excluded prior splits: m50={len(m50)} h50={len(h50)} mr23={len(mr23)} blind25={len(bl25)} union={len(excluded)}", flush=True)

    rows = pq.read_table(b25.PQ_PATH).to_pylist()
    rng = random.Random(args.seed)

    cands_by_repo: dict[str, list[dict[str, Any]]] = {r: [] for r in TRACKB30_QUOTAS}
    for row in rows:
        repo = str(row["repo"])
        if repo not in b25.REPO_MAP or repo not in TRACKB30_QUOTAS:
            continue
        iid = str(row["instance_id"])
        if iid in excluded:
            continue
        spec = b25.REPO_MAP[repo]
        qspec = TRACKB30_QUOTAS[repo]
        venv_path = qspec.get("venv_override") if qspec.get("venv_override") and Path(qspec["venv_override"]).is_dir() else spec["venv_path"]
        if not Path(spec["mirror_path"]).exists() or not Path(venv_path).exists():
            continue
        if b25._ver_tuple(row["version"]) < qspec.get("min_ver", spec["min_ver"]):
            continue
        f2p = b25._parse_json_list(row["FAIL_TO_PASS"])
        p2p = b25._parse_json_list(row["PASS_TO_PASS"])
        if not f2p:
            continue
        cands_by_repo[repo].append({
            "instance_id": iid,
            "split": "trackb30",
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
            "venv_path": venv_path,
        })

    for repo in cands_by_repo:
        cands_by_repo[repo].sort(key=lambda x: x["instance_id"])
        rng.shuffle(cands_by_repo[repo])

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    rejected_log: list[dict[str, str]] = []
    rejected_ids: set[str] = set()

    for repo, qspec in TRACKB30_QUOTAS.items():
        quota = int(qspec["quota"])
        diff_q = dict(qspec.get("diff_quota") or {})
        got_repo = 0
        got_diff: Counter[str] = Counter()
        print(f"[trackb30] Verifying {repo} (target={quota}, pool={len(cands_by_repo[repo])})...", flush=True)

        remaining_for_repo: list[dict[str, Any]] = []
        for cand in cands_by_repo[repo]:
            if got_repo >= quota:
                break
            d = cand["difficulty"]
            if diff_q and got_diff[d] >= diff_q.get(d, 0):
                remaining_for_repo.append(cand)
                continue
            ok, reason = b25.gold_verify_candidate(cand)
            if ok:
                selected.append(cand)
                selected_ids.add(cand["instance_id"])
                got_repo += 1
                got_diff[d] += 1
                print(f"  PASS [{len(selected):2d}/{args.target_n}] {cand['instance_id']} ({d})", flush=True)
            else:
                rejected_log.append({"instance_id": cand["instance_id"], "repo": repo, "reason": reason})
                rejected_ids.add(cand["instance_id"])
                print(f"  skip {cand['instance_id']}: {reason}", flush=True)

        for cand in remaining_for_repo:
            if got_repo >= quota:
                break
            ok, reason = b25.gold_verify_candidate(cand)
            if ok:
                selected.append(cand)
                selected_ids.add(cand["instance_id"])
                got_repo += 1
                print(f"  PASS [{len(selected):2d}/{args.target_n}] {cand['instance_id']} ({cand['difficulty']}, backfill)", flush=True)
            else:
                rejected_log.append({"instance_id": cand["instance_id"], "repo": repo, "reason": reason})
                rejected_ids.add(cand["instance_id"])

    # Global backfill if smaller repos ran short under strict SKIP != PASS verification
    for repo in ("django/django", "sympy/sympy", "sphinx-doc/sphinx"):
        if len(selected) >= args.target_n:
            break
        for cand in cands_by_repo[repo]:
            if len(selected) >= args.target_n:
                break
            if cand["instance_id"] in selected_ids or cand["instance_id"] in rejected_ids:
                continue
            ok, reason = b25.gold_verify_candidate(cand)
            if ok:
                selected.append(cand)
                selected_ids.add(cand["instance_id"])
                print(f"  PASS [{len(selected):2d}/{args.target_n}] {cand['instance_id']} (global backfill)", flush=True)
            else:
                rejected_log.append({"instance_id": cand["instance_id"], "repo": repo, "reason": reason})
                rejected_ids.add(cand["instance_id"])

    if len(selected) != args.target_n:
        raise RuntimeError(f"Could only verify {len(selected)}/{args.target_n} tasks")

    t9.validate_manifest_tasks(
        selected,
        split_groups={
            "m50": m50,
            "holdout50": h50,
            "multirepo23": mr23,
            "blind25": bl25,
            "trackb30": selected_ids,
        },
    )

    manifest = {
        "name": "SWE-bench Verified Disjoint Track B Split (trackb30, 100% strict gold-verified, SKIP != PASS)",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "total": len(selected),
        "disjoint_from": ["m50", "holdout50", "multirepo23", "blind25"],
        "by_repo": dict(Counter(t["repo"] for t in selected)),
        "by_difficulty": dict(Counter(t["difficulty"] for t in selected)),
        "rejected_during_verification_count": len(rejected_log),
        "tasks": selected,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_txt = json.dumps(manifest, indent=2) + "\n"
    args.out.write_text(raw_txt, encoding="utf-8")
    msha = hashlib.sha256(raw_txt.encode("utf-8")).hexdigest()
    print(f"\n[trackb30] FROZEN manifest saved to {args.out} ({round(time.monotonic() - t0, 1)}s)", flush=True)
    print(f"  SHA-256: {msha}", flush=True)
    print(f"  by_repo: {manifest['by_repo']}", flush=True)
    print(f"  by_difficulty: {manifest['by_difficulty']}", flush=True)
    print(f"  rejected_during_verification: {len(rejected_log)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
