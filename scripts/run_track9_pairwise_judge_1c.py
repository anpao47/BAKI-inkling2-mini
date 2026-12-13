#!/usr/bin/env python3
"""
Component 1C — Zero-Leakage Position-Swapped Pairwise Diff-Judge Tournament (`judge_v4`)
Layered on top of Track 1A CPU-only frozen execution-first tie sets.

Strict Guarantees:
  1. Zero Leakage: The judge ONLY sees `problem_statement`, unified diffs of
     Patch 1 and Patch 2 (complete hunks or explicitly flagged truncation),
     unmodified `base_commit` context (+/-40 lines around edited hunks), and
     zero-leakage Track 1A execution summaries (repro & base-module test counts).
     NEVER exposes `resolved`, `grade`, `test_patch`, `FAIL_TO_PASS`,
     `PASS_TO_PASS`, gold `patch`, or arm names.
  2. Position-Swap De-Biasing: Every unordered pair `(sha_a, sha_b)` runs TWO
     fresh single-turn `high`-effort calls (Pass A `(a, b)` and Pass B `(b, a)`).
     Both verdicts are mapped to canonical `tree_sha` hashes; a `+1` win is
     awarded ONLY when both orders agree on the same `tree_sha`.
  3. Safe Cycle & Error Handling: Disagreements, ties, and invalid outputs score
     `0`. Three-way cycles (`A > B > C > A`) are detected explicitly and fall
     back cleanly to Track 1A's frozen deterministic tie-breaker.
  4. Thermal/VRAM Safety & Offline Replay: Uses `SyncGpuGuard` with PCI identity
     (`0000:03:00.0`), `min_vram_free_mib >= 1900 MiB`, thermal pause/abort,
     and append-only JSONL caching keyed by `(instance_id, sha_a, sha_b, model,
     prompt_version)`.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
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

PROMPT_VERSION = "judge_v4_1c_2026_12_12"
DEFAULT_STAGE_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v21-staging/cpu_audit_v21")
DEFAULT_TRACK1A_REPORT = DEFAULT_STAGE_DIR / "track1a_cpu_comparison_report.json"
DEFAULT_CACHE_PATH = DEFAULT_STAGE_DIR / "pairwise_judge_v4_cache.jsonl"
BASE_URL = "http://127.0.0.1:8091/v1"
MODEL = "Inkling-2-Mini-GSQ-RCO-IQ3_S"
MAX_DIFF_CHARS = 16000
MAX_CONTEXT_CHARS = 12000

JUDGE_SYSTEM_PROMPT = (
    "You are a rigorous senior software engineer performing a blinded pairwise code review of two "
    "candidate patches (Patch 1 and Patch 2) for a bug report in a Python repository.\n"
    "You are given ONLY the problem statement, relevant unmodified base-commit code context, "
    "zero-leakage local execution counts, and the unified diffs of Patch 1 and Patch 2.\n"
    "Evaluate which patch more accurately, completely, and safely fixes the root cause described "
    "in the problem statement without introducing edge-case bugs, regressions, or unintended side effects.\n"
    "Output ONLY a single JSON object with exact keys:\n"
    '{"winner": "1" | "2" | "tie", "reason": "concise 1-3 sentence technical justification"}\n'
    "Use \"tie\" if both patches are equivalently flawed or indistinguishable. Do not output any text outside the JSON."
)


def parse_judge_verdict(raw_text: str) -> dict[str, Any]:
    """Strictly parse `{"winner": "1"|"2"|"tie", "reason": "..."}` from model output."""
    txt = (raw_text or "").strip()
    if not txt:
        return {"winner": "invalid", "reason": "empty_output"}

    # Try fenced json block first, then last JSON object in output, then raw text
    candidates: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1))
    candidates.append(txt)
    # Fallback: scan balanced {...} substrings from right to left
    depth = 0
    end_idx = -1
    for i in range(len(txt) - 1, -1, -1):
        ch = txt[i]
        if ch == "}":
            if depth == 0:
                end_idx = i
            depth += 1
        elif ch == "{":
            if depth > 0:
                depth -= 1
                if depth == 0 and end_idx > i:
                    candidates.append(txt[i : end_idx + 1])
                    break

    for blob in candidates:
        try:
            obj = json.loads(blob)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        raw_w = obj.get("winner")
        if raw_w is None:
            continue
        w = str(raw_w).strip().lower()
        if w in ("1", "patch 1", "patch_1"):
            return {"winner": "1", "reason": str(obj.get("reason") or "")[:400]}
        if w in ("2", "patch 2", "patch_2"):
            return {"winner": "2", "reason": str(obj.get("reason") or "")[:400]}
        if w == "tie":
            return {"winner": "tie", "reason": str(obj.get("reason") or "")[:400]}
        return {"winner": "invalid", "reason": f"invalid_winner_value:{w[:40]}"}

    return {"winner": "invalid", "reason": "unparseable_json"}


def reconcile_swapped_verdicts(
    sha_a: str,
    sha_b: str,
    verdict_ab: dict[str, Any],
    verdict_ba: dict[str, Any],
) -> dict[str, Any]:
    """
    Map Pass A `(1=sha_a, 2=sha_b)` and Pass B `(1=sha_b, 2=sha_a)` verdicts to
    canonical `tree_sha` hashes and require exact agreement for a win.
    """
    wa = str(verdict_ab.get("winner") or "invalid")
    wb = str(verdict_ba.get("winner") or "invalid")

    def _map_pass_a(w: str) -> str:
        if w == "1":
            return sha_a
        if w == "2":
            return sha_b
        return w  # "tie" or "invalid"

    def _map_pass_b(w: str) -> str:
        if w == "1":
            return sha_b
        if w == "2":
            return sha_a
        return w  # "tie" or "invalid"

    mapped_a = _map_pass_a(wa)
    mapped_b = _map_pass_b(wb)

    if mapped_a == "invalid" or mapped_b == "invalid":
        return {
            "winner_sha": "",
            "outcome": "invalid_output",
            "pass_a_mapped": mapped_a,
            "pass_b_mapped": mapped_b,
            "consistent": False,
        }
    if mapped_a == sha_a and mapped_b == sha_a:
        return {
            "winner_sha": sha_a,
            "outcome": "consistent_win",
            "pass_a_mapped": mapped_a,
            "pass_b_mapped": mapped_b,
            "consistent": True,
        }
    if mapped_a == sha_b and mapped_b == sha_b:
        return {
            "winner_sha": sha_b,
            "outcome": "consistent_win",
            "pass_a_mapped": mapped_a,
            "pass_b_mapped": mapped_b,
            "consistent": True,
        }
    if mapped_a == "tie" and mapped_b == "tie":
        return {
            "winner_sha": "",
            "outcome": "consistent_tie",
            "pass_a_mapped": mapped_a,
            "pass_b_mapped": mapped_b,
            "consistent": True,
        }
    return {
        "winner_sha": "",
        "outcome": "position_disagreement",
        "pass_a_mapped": mapped_a,
        "pass_b_mapped": mapped_b,
        "consistent": False,
    }


def rank_top_tier_with_pairwise_tournament(
    top_tier_shas: list[str],
    pair_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Aggregate pairwise consistent wins across `top_tier_shas` (ordered by Track 1A's
    frozen tie-breaker). Detects 3-way cycles and falls back cleanly to Track 1A order.
    """
    if not top_tier_shas:
        return {
            "selected_tree_sha": "",
            "changed_from_track1a": False,
            "cycle_detected": False,
            "wins": {},
            "losses": {},
            "ordered_shas": [],
        }

    wins: dict[str, int] = {s: 0 for s in top_tier_shas}
    losses: dict[str, int] = {s: 0 for s in top_tier_shas}
    edges: set[tuple[str, str]] = set()

    for pr in pair_results:
        sa = pr["sha_a"]
        sb = pr["sha_b"]
        if sa not in wins or sb not in wins:
            continue
        w = pr.get("winner_sha") or ""
        if w == sa:
            wins[sa] += 1
            losses[sb] += 1
            edges.add((sa, sb))
        elif w == sb:
            wins[sb] += 1
            losses[sa] += 1
            edges.add((sb, sa))

    # Detect directed 3-cycle among top_tier_shas
    cycle_detected = False
    for a, b, c in itertools.permutations(top_tier_shas, 3):
        if (a, b) in edges and (b, c) in edges and (c, a) in edges:
            cycle_detected = True
            break

    base_order = {s: idx for idx, s in enumerate(top_tier_shas)}
    ordered = sorted(
        top_tier_shas,
        key=lambda s: (wins[s], -losses[s], -base_order[s]),
        reverse=True,
    )
    selected = ordered[0]
    return {
        "selected_tree_sha": selected,
        "changed_from_track1a": (selected != top_tier_shas[0]),
        "cycle_detected": cycle_detected,
        "wins": wins,
        "losses": losses,
        "ordered_shas": ordered,
    }


def _extract_hunk_ranges(diff_text: str) -> dict[str, list[tuple[int, int]]]:
    """Parse `+++ b/<file>` and `@@ -a,b +c,d @@` ranges from a unified diff."""
    ranges: dict[str, list[tuple[int, int]]] = {}
    cur_file: str | None = None
    for ln in (diff_text or "").splitlines():
        if ln.startswith("+++ b/"):
            cur_file = ln[6:].strip()
        elif ln.startswith("--- a/") and cur_file is None:
            cur_file = ln[6:].strip()
        elif ln.startswith("@@ ") and cur_file:
            m = re.search(r"-(\d+)(?:,(\d+))?", ln)
            if m:
                start = int(m.group(1))
                length = int(m.group(2)) if m.group(2) is not None else 1
                ranges.setdefault(cur_file, []).append((max(1, start - 40), start + max(1, length) + 40))
    return ranges


def extract_base_commit_context(
    task: dict[str, Any],
    patch_1: str,
    patch_2: str,
    *,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> tuple[str, bool]:
    """Export clean base_commit once and extract +/-40 lines around edited hunks."""
    ranges: dict[str, list[tuple[int, int]]] = {}
    for p in (patch_1, patch_2):
        for f, rlist in _extract_hunk_ranges(p).items():
            ranges.setdefault(f, []).extend(rlist)
    if not ranges:
        return "(no base context lines found)", False

    t9.SANDBOX_PARENT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"ctx1c_{task['instance_id']}_", dir=str(t9.SANDBOX_PARENT)))
    try:
        t9._export_task_sandbox(task, td)
        parts: list[str] = []
        for rel in sorted(ranges.keys()):
            fp = td / rel
            if not fp.is_file():
                continue
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            # Merge overlapping line intervals
            ivs = sorted(ranges[rel])
            merged: list[tuple[int, int]] = []
            for lo, hi in ivs:
                lo_c = max(1, lo)
                hi_c = min(len(lines), hi)
                if merged and lo_c <= merged[-1][1] + 5:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], hi_c))
                else:
                    merged.append((lo_c, hi_c))
            for lo, hi in merged:
                snippet = "\n".join(f"{i}: {lines[i - 1]}" for i in range(lo, hi + 1))
                parts.append(f"### Base File `{rel}` (lines {lo}-{hi} of {len(lines)})\n```python\n{snippet}\n```")
        full = "\n\n".join(parts)
        if len(full) > max_chars:
            return full[:max_chars] + "\n...[BASE_CONTEXT_TRUNCATED]", True
        return full, False
    finally:
        t9._clean_rmtree(td)


def format_diff_with_flag(diff_text: str, max_chars: int = MAX_DIFF_CHARS) -> tuple[str, bool]:
    txt = (diff_text or "").strip()
    if len(txt) <= max_chars:
        return txt, False
    return txt[:max_chars] + f"\n...[DIFF_TRUNCATED: showing {max_chars} of {len(txt)} chars]", True


def build_pairwise_judge_messages(
    clean_task: dict[str, Any],
    base_context: str,
    patch_1: str,
    meta_1: dict[str, Any],
    patch_2: str,
    meta_2: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, bool]]:
    d1, trunc_1 = format_diff_with_flag(patch_1)
    d2, trunc_2 = format_diff_with_flag(patch_2)

    def _exec_summary(m: dict[str, Any]) -> str:
        return (
            f"repros_passed={m.get('valid_repros_passed', 0)}/{m.get('valid_repros_total', 0)}, "
            f"base_tests_checked={m.get('base_passing_tests_count', 0)}, "
            f"new_base_regressions={m.get('new_regression_count', 0)}"
        )

    user_msg = (
        f"Repository: `{clean_task['repo']}` (version {clean_task.get('version', 'unknown')})\n\n"
        f"### Problem Statement\n{clean_task.get('problem_statement', '')}\n\n"
        f"### Unmodified Base-Commit Code Context\n{base_context}\n\n"
        f"### Candidate Patch 1\n"
        f"- Zero-leakage execution summary: {_exec_summary(meta_1)}\n"
        f"```diff\n{d1}\n```\n\n"
        f"### Candidate Patch 2\n"
        f"- Zero-leakage execution summary: {_exec_summary(meta_2)}\n"
        f"```diff\n{d2}\n```\n\n"
        "Compare Patch 1 and Patch 2 carefully against the problem statement and unmodified base context. "
        'Return ONLY JSON: {"winner": "1" | "2" | "tie", "reason": "..."}'
    )
    return (
        [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        {"diff_1_truncated": trunc_1, "diff_2_truncated": trunc_2},
    )


def _post_single_turn_judge(
    messages: list[dict[str, Any]],
    *,
    seed: int,
    base_url: str = BASE_URL,
    model: str = MODEL,
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    """Single-turn high-effort blinded judge call (no tools, no coding edit nudges)."""
    wire = {
        "model": model,
        "messages": messages,
        "reasoning_effort": "high",
        "reasoning_budget_tokens": 2048,
        "reasoning_budget_message": "\nOkay, I have thought enough. Let me output the final JSON verdict now.",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 40,
        "max_tokens": 3584,
        "seed": seed,
        "stream": False,
        "cache_prompt": False,
    }
    body = json.dumps(wire).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local-test-only"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def pair_cache_key(instance_id: str, sha_a: str, sha_b: str, *, model: str = MODEL) -> str:
    s1, s2 = sorted([sha_a, sha_b])
    return f"{instance_id}__{s1}__{s2}__{model}__{PROMPT_VERSION}"


def load_judge_cache(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
            k = rec.get("cache_key")
            if k:
                out[k] = rec
        except Exception:
            pass
    return out


def judge_pair_position_swapped(
    clean_task: dict[str, Any],
    sha_a: str,
    patch_a: str,
    meta_a: dict[str, Any],
    sha_b: str,
    patch_b: str,
    meta_b: dict[str, Any],
    *,
    cache: dict[str, dict[str, Any]],
    cache_path: Path | None,
    guard: t2.SyncGpuGuard | None,
    enable_gpu: bool,
    base_url: str = BASE_URL,
    model: str = MODEL,
) -> dict[str, Any]:
    """Run (or replay from cache) position-swapped Pass A + Pass B pairwise judge."""
    # Canonical ordering by tree_sha so cache hits across pools identically
    if sha_b < sha_a:
        sha_a, sha_b = sha_b, sha_a
        patch_a, patch_b = patch_b, patch_a
        meta_a, meta_b = meta_b, meta_a

    ckey = pair_cache_key(clean_task["instance_id"], sha_a, sha_b, model=model)
    if ckey in cache:
        rec = dict(cache[ckey])
        rec["from_cache"] = True
        return rec

    if (not enable_gpu) or (guard is None):
        return {
            "cache_key": ckey,
            "instance_id": clean_task["instance_id"],
            "sha_a": sha_a,
            "sha_b": sha_b,
            "winner_sha": "",
            "outcome": "cache_miss_offline",
            "consistent": False,
            "energy_j": 0.0,
            "wall_s": 0.0,
            "from_cache": False,
            "cache_miss": True,
        }

    base_ctx, ctx_trunc = extract_base_commit_context(clean_task, patch_a, patch_b)
    msgs_ab, tr_ab = build_pairwise_judge_messages(clean_task, base_ctx, patch_a, meta_a, patch_b, meta_b)
    msgs_ba, _tr_ba = build_pairwise_judge_messages(clean_task, base_ctx, patch_b, meta_b, patch_a, meta_a)

    base_seed = 4000 + (int(hashlib.sha256(ckey.encode("utf-8")).hexdigest()[:6], 16) % 10000)

    def _run_call(msgs: list[dict[str, Any]], seed: int) -> tuple[dict[str, Any], float, float, dict[str, Any]]:
        s0 = guard.wait_if_hot()
        t0 = time.monotonic()
        resp = _post_single_turn_judge(msgs, seed=seed, base_url=base_url, model=model)
        wall = round(time.monotonic() - t0, 3)
        s1 = guard.snap()
        p_vals = [x for x in (s0.get("power_w"), s1.get("power_w")) if x is not None]
        e_j = round((sum(p_vals) / len(p_vals)) * wall, 2) if p_vals else 0.0
        ch = (resp.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        ct = str(msg.get("content") or "")
        verdict = parse_judge_verdict(ct)
        tm = resp.get("timings") or {}
        meta = {
            "prompt_n": tm.get("prompt_n"),
            "predicted_n": tm.get("predicted_n"),
            "tg_tok_s": round(float(tm.get("predicted_per_second") or 0.0), 2),
            "wall_s": wall,
            "energy_j": e_j,
            "vram_free_mib": s1.get("vram_free_mib"),
            "junction_c": s1.get("junction_c"),
        }
        return verdict, wall, e_j, meta

    verdict_ab, wall_ab, e_ab, meta_ab = _run_call(msgs_ab, base_seed)
    verdict_ba, wall_ba, e_ba, meta_ba = _run_call(msgs_ba, base_seed + 1)
    reconciled = reconcile_swapped_verdicts(sha_a, sha_b, verdict_ab, verdict_ba)

    rec = {
        "cache_key": ckey,
        "instance_id": clean_task["instance_id"],
        "sha_a": sha_a,
        "sha_b": sha_b,
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "pass_a_verdict": verdict_ab,
        "pass_b_verdict": verdict_ba,
        **reconciled,
        "base_context_truncated": ctx_trunc,
        "diff_a_truncated": tr_ab["diff_1_truncated"],
        "diff_b_truncated": tr_ab["diff_2_truncated"],
        "wall_s": round(wall_ab + wall_ba, 3),
        "energy_j": round(e_ab + e_ba, 2),
        "pass_a_meta": meta_ab,
        "pass_b_meta": meta_ba,
        "from_cache": False,
        "cache_miss": False,
    }
    cache[ckey] = rec
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    return rec


def _build_arm_patch_lookup(
    all_tasks: list[dict[str, Any]],
    p1_misses: list[str],
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, list[tuple[str, dict[str, dict[str, Any]]]]]]:
    v18_maps = t6._load_v18_candidates(p1_misses)
    v19_maps = t7._load_v19_candidates(p1_misses)
    v20_stage = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_swebench80_v20")
    v20_maps = {
        "plan2v2_A": {k: dict(v, arm="plan2v2_A") for k, v in t4.load_jsonl_map(v20_stage / "s6plan2v2_A_s900.jsonl").items() if k in set(p1_misses)},
        "plan2v2_B": {k: dict(v, arm="plan2v2_B") for k, v in t4.load_jsonl_map(v20_stage / "s6plan2v2_B_s1050.jsonl").items() if k in set(p1_misses)},
    }
    all_arms = {**v18_maps, **v19_maps, **v20_maps}
    pools = {
        "v20_AB_2arm": [("plan2v2_A", v20_maps["plan2v2_A"]), ("plan2v2_B", v20_maps["plan2v2_B"])],
        "v19_pool_5arm": [
            ("v18_cand_B", v18_maps["v18_cand_B"]),
            ("v18_cand_C", v18_maps["v18_cand_C"]),
            ("v18_cand_D", v18_maps["v18_cand_D"]),
            ("v19_plan2_A", v19_maps["v19_plan2_A"]),
            ("v19_plan2_B", v19_maps["v19_plan2_B"]),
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
    return all_arms, pools


def main() -> int:
    ap = argparse.ArgumentParser(description="Component 1C Position-Swapped Pairwise Judge on Track 1A Ties")
    ap.add_argument("--track1a-report", type=Path, default=DEFAULT_TRACK1A_REPORT)
    ap.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_STAGE_DIR)
    ap.add_argument("--pools", type=str, default="seven_arm_v21_ref,v19_pool_5arm,v20_AB_2arm")
    ap.add_argument("--max-top-tier", type=int, default=3)
    ap.add_argument("--ties-snapshot", type=Path, default=DEFAULT_STAGE_DIR / "track1a_ties_snapshot.json")
    ap.add_argument("--prepare-ties-only", action="store_true", help="Precompute Track 1A top-tier snapshots on CPU without GPU")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--score-only", action="store_true", help="Replay strictly from cache with GPU disabled")
    args = ap.parse_args()

    t_start = time.monotonic()
    t1a_rep = json.loads(args.track1a_report.read_text(encoding="utf-8"))
    all_tasks, by_id, s1_all, _s4_all = t5.load_n100_universe()
    all_ids = [t["instance_id"] for t in all_tasks]
    p1_misses = [iid for iid in all_ids if not s1_all[iid]["resolved"]]
    p1_pass_map = {iid: bool(s1_all[iid]["resolved"]) for iid in all_ids}
    all_arms, pool_specs = _build_arm_patch_lookup(all_tasks, p1_misses)
    selected_pools = [p.strip() for p in args.pools.split(",") if p.strip()]

    # Build or load CPU-only Track 1A top-tier snapshot so GPU is never held idle during CPU tests
    ties_snap: dict[str, dict[str, Any]] = {}
    if args.ties_snapshot.exists() and not args.prepare_ties_only:
        ties_snap = json.loads(args.ties_snapshot.read_text(encoding="utf-8"))
    else:
        import concurrent.futures
        tied_iids = sorted({
            r["instance_id"]
            for pname in selected_pools
            for r in t1a_rep["n100_pools"][pname]["per_task"]
            if r["unresolved_tie"] and not r["abstained"]
        })
        work = []
        for iid in tied_iids:
            pmap = {
                pname: [dict(d[iid], arm=aname) for aname, d in pool_specs[pname] if iid in d]
                for pname in selected_pools
            }
            work.append((by_id[iid], pmap))
        print(f"[1C Prep CPU] Reconstructing Track 1A top-tier tie sets for {len(work)} unique tied tasks (workers={args.workers})...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for iid, res_map in ex.map(t9._eval_one_task_across_pools, work):
                ties_snap[iid] = res_map
        args.ties_snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.ties_snapshot.write_text(json.dumps(ties_snap, indent=2) + "\n", encoding="utf-8")
        print(f"[1C Prep CPU] Saved tie snapshot to {args.ties_snapshot} ({round(time.monotonic() - t_start, 2)}s)", flush=True)
        if args.prepare_ties_only:
            return 0

    cache = load_judge_cache(args.cache_path)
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
        snap0 = guard.wait_if_hot()
        print(f"[1C Preflight] PCI=0000:03:00.0 verified, snap={snap0}", flush=True)

    pool_results_out: dict[str, Any] = {}
    exec_cache_by_iid: dict[str, dict[str, Any]] = {}

    for pname in selected_pools:
        arm_list = pool_specs[pname]
        t1a_pool = t1a_rep["n100_pools"][pname]
        t1a_by_iid = {r["instance_id"]: r for r in t1a_pool["per_task"]}

        map_1a = dict(p1_pass_map)
        map_1ac = dict(p1_pass_map)
        pairs_evaluated = 0
        pairs_from_cache = 0
        pairs_consistent_win = 0
        pairs_consistent_tie = 0
        pairs_disagreed = 0
        pairs_invalid = 0
        pairs_cache_miss = 0
        cycles = 0
        changed_tasks = 0
        gained_ids: list[str] = []
        regressed_ids: list[str] = []
        inc_energy_j = 0.0
        inc_wall_s = 0.0
        per_task_out: list[dict[str, Any]] = []

        print(f"\n=== [1C Pairwise Judge] Pool: {pname} (ties={t1a_pool['unresolved_ties']}) ===", flush=True)
        for iid in p1_misses:
            row1a = t1a_by_iid[iid]
            map_1a[iid] = bool(row1a["selected_resolved"])
            map_1ac[iid] = bool(row1a["selected_resolved"])

            if (not row1a["unresolved_tie"]) or row1a["abstained"]:
                per_task_out.append({
                    "instance_id": iid,
                    "was_tied": False,
                    "track1a_arm": row1a["selected_arm"],
                    "track1ac_arm": row1a["selected_arm"],
                    "track1a_resolved": bool(row1a["selected_resolved"]),
                    "track1ac_resolved": bool(row1a["selected_resolved"]),
                })
                continue

            # Load precomputed Track 1A ranked top_tier (or compute on demand if absent)
            if iid in ties_snap and pname in ties_snap[iid]:
                dec1a = ties_snap[iid][pname]
            else:
                cands = [dict(d[iid], arm=aname) for aname, d in arm_list if iid in d]
                ec = exec_cache_by_iid.setdefault(iid, {})
                dec1a = t9.select_track1a_cpu(by_id[iid], cands, exec_cache=ec)
            top_shas = dec1a["top_tier_tree_shas"][: args.max_top_tier]

            # Build strictly zero-leakage patch + meta lookup per tree_sha
            ranked_by_sha = {r["tree_sha"]: r for r in dec1a["ranked"]}
            sha_to_patch: dict[str, str] = {}
            sha_to_arms: dict[str, list[str]] = {}
            arm_lookup = {aname: d[iid] for aname, d in arm_list if iid in d}
            for s in top_shas:
                rep_arm = ranked_by_sha[s]["representative_arm"]
                sha_to_patch[s] = arm_lookup[rep_arm]["model_patch"]
                sha_to_arms[s] = list(ranked_by_sha[s]["arms"])

            clean_task, _ = t9.sanitize_for_selection(by_id[iid], [])
            pair_recs: list[dict[str, Any]] = []
            for sa, sb in itertools.combinations(top_shas, 2):
                meta_a = {
                    "valid_repros_passed": ranked_by_sha[sa]["valid_repros_passed"],
                    "valid_repros_total": dec1a["valid_repros_total"],
                    "base_passing_tests_count": dec1a["base_passing_tests_count"],
                    "new_regression_count": ranked_by_sha[sa]["new_regression_count"],
                }
                meta_b = {
                    "valid_repros_passed": ranked_by_sha[sb]["valid_repros_passed"],
                    "valid_repros_total": dec1a["valid_repros_total"],
                    "base_passing_tests_count": dec1a["base_passing_tests_count"],
                    "new_regression_count": ranked_by_sha[sb]["new_regression_count"],
                }
                pr = judge_pair_position_swapped(
                    clean_task,
                    sa, sha_to_patch[sa], meta_a,
                    sb, sha_to_patch[sb], meta_b,
                    cache=cache,
                    cache_path=args.cache_path,
                    guard=guard,
                    enable_gpu=(not args.score_only),
                )
                pair_recs.append(pr)
                pairs_evaluated += 1
                if pr.get("from_cache"):
                    pairs_from_cache += 1
                if pr.get("cache_miss"):
                    pairs_cache_miss += 1
                outc = pr.get("outcome")
                if outc == "consistent_win":
                    pairs_consistent_win += 1
                elif outc == "consistent_tie":
                    pairs_consistent_tie += 1
                elif outc == "position_disagreement":
                    pairs_disagreed += 1
                elif outc == "invalid_output":
                    pairs_invalid += 1
                inc_energy_j += float(pr.get("energy_j") or 0.0)
                inc_wall_s += float(pr.get("wall_s") or 0.0)

            tourn = rank_top_tier_with_pairwise_tournament(top_shas, pair_recs)
            if tourn["cycle_detected"]:
                cycles += 1
            if tourn["changed_from_track1a"]:
                changed_tasks += 1

            win_sha = tourn["selected_tree_sha"]
            win_arm = ranked_by_sha[win_sha]["representative_arm"]
            win_resolved = bool(arm_lookup[win_arm].get("resolved"))
            old_resolved = bool(row1a["selected_resolved"])
            map_1ac[iid] = win_resolved

            if win_resolved and not old_resolved:
                gained_ids.append(iid)
            elif old_resolved and not win_resolved:
                regressed_ids.append(iid)

            print(
                f"  [{pname}] {iid}: 1A={row1a['selected_arm']}(ok={int(old_resolved)}) -> "
                f"1A+1C={win_arm}(ok={int(win_resolved)}) pairs={len(pair_recs)} "
                f"wins={tourn['wins']} cycle={tourn['cycle_detected']}",
                flush=True,
            )
            per_task_out.append({
                "instance_id": iid,
                "was_tied": True,
                "top_tier_evaluated": len(top_shas),
                "pairs_evaluated": len(pair_recs),
                "pair_outcomes": [p["outcome"] for p in pair_recs],
                "cycle_detected": tourn["cycle_detected"],
                "changed_from_track1a": tourn["changed_from_track1a"],
                "track1a_arm": row1a["selected_arm"],
                "track1ac_arm": win_arm,
                "track1a_resolved": old_resolved,
                "track1ac_resolved": win_resolved,
                "oracle_resolved": bool(row1a["oracle_resolved"]),
            })

        k_1a = sum(1 for v in map_1a.values() if v)
        k_1ac = sum(1 for v in map_1ac.values() if v)
        net_gain = k_1ac - k_1a
        mcnemar = t3.paired_mcnemar(map_1a, map_1ac)
        inc_kj = round(inc_energy_j / 1000.0, 2)
        base_kj = float(t1a_pool["estimated_total_energy_kj"])
        tot_kj = round(base_kj + inc_kj, 2)
        pool_results_out[pname] = {
            "track1a_solves": t7._wilson_dict(k_1a, len(all_ids)),
            "track1ac_solves": t7._wilson_dict(k_1ac, len(all_ids)),
            "oracle_solves": t1a_pool["oracle_ceiling_n100"],
            "net_gain": net_gain,
            "gained_ids": gained_ids,
            "regressed_ids": regressed_ids,
            "changed_tasks": changed_tasks,
            "paired_mcnemar_1ac_vs_1a": mcnemar,
            "pairs_evaluated": pairs_evaluated,
            "pairs_from_cache": pairs_from_cache,
            "pairs_consistent_win": pairs_consistent_win,
            "pairs_consistent_tie": pairs_consistent_tie,
            "pairs_position_disagreement": pairs_disagreed,
            "pairs_invalid_output": pairs_invalid,
            "pairs_cache_miss": pairs_cache_miss,
            "cycles_detected": cycles,
            "position_swap_agreement_rate_pct": round(
                (pairs_consistent_win + pairs_consistent_tie) / max(1, pairs_evaluated - pairs_cache_miss) * 100.0, 2
            ),
            "incremental_judge_wall_s": round(inc_wall_s, 2),
            "incremental_judge_energy_kj": inc_kj,
            "incremental_kj_per_net_gain": round(inc_kj / net_gain, 2) if net_gain > 0 else None,
            "total_energy_kj": tot_kj,
            "total_kj_per_solve": round(tot_kj / max(1, k_1ac), 2),
            "per_task": per_task_out,
        }

    report = {
        "mode": "1c_pairwise_judge_score_only" if args.score_only else "1c_pairwise_judge_gpu",
        "model": MODEL,
        "prompt_version": PROMPT_VERSION,
        "max_top_tier": args.max_top_tier,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "gpu_guard_summary": guard.summary() if guard is not None else None,
        "pools": pool_results_out,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "track1c_pairwise_judge_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[1C Pairwise Judge] Saved report to {out_path} ({report['elapsed_s']}s)", flush=True)
    for pname, pr in pool_results_out.items():
        print(
            f"  {pname:20s}: 1A={pr['track1a_solves']['resolved']}/100 -> "
            f"1A+1C={pr['track1ac_solves']['resolved']}/100 "
            f"(net={pr['net_gain']:+d}, +{len(pr['gained_ids'])}/-{len(pr['regressed_ids'])}, "
            f"agree={pr['position_swap_agreement_rate_pct']}%, invalid={pr['pairs_invalid_output']}, "
            f"cycles={pr['cycles_detected']}, inc_E={pr['incremental_judge_energy_kj']} kJ, "
            f"total={pr['total_kj_per_solve']} kJ/solve)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
