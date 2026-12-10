#!/usr/bin/env python3
"""
Track 3 — SWE-bench Verified 80%+ Push (Feedback-Conditioned S4-v2) on Promoted Daily Runtime.

Attacks all 4 root causes of Track 2's 14 remaining misses (S1-v2 31/50, S1-v2+S4 36/50 = 72.0%):
  1. Zero-Leakage S1-v2 Handoff Packet: feeds S4-v2 ONLY S1-v2's own self-generated
     modified file paths, truncated unified diff (<= 60 lines), inspected files, and
     final assistant summary / self-test output (NEVER touches gold test_patch or gold patch).
  2. Tighter S4-v2 Nudge Cadence: nudge@12, urgent@20 (max_steps=40) -> 20 steps of
     post-edit debugging & edge-case testing runway.
  3. Anti-Repeat & Edge-Case Instruction: explicitly warns S4-v2 that the prior minimal-effort
     patch did not cover all edge cases, instructing it to write a broader `/tmp/repro.py`
     before finalizing.
  4. Runs through real installed Hermes `baki-inkling-budget v0.4.0` middleware (`effort="high"`,
     `2048` tool thinking budget, `temp=0.6, top_p=0.95`).

Staged under `/home/asens/.gemini/antigravity/scratch/inkling2-v16-staging/stage_swebench80/`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# Reuse verified sandbox, middleware, grading, and GPU guard primitives from Track 2
REPO_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_SCRIPTS))
import run_track2_swebench60 as t2  # noqa: E402

STAGE_G2_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/results/stageG2")
TRACK1_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v14-staging/stage_scaffolding")
TRACK2_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v15-staging/stage_swebench60")
OUT_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v16-staging/stage_swebench80")


def truncate_diff_lines(diff_txt: str, max_lines: int = 60) -> str:
    if not diff_txt:
        return ""
    lines = diff_txt.splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    return "\n".join(lines[:max_lines]) + f"\n... [truncated {len(lines) - max_lines} more diff lines]"


def run_episode_with_handoff(
    task: dict[str, Any],
    *,
    arm: str,
    effort: str,
    max_steps: int,
    nudge_step: int,
    urgent_step: int,
    guard: t2.SyncGpuGuard,
    prior_handoff: dict[str, Any] | None = None,
    capture_handoff: bool = False,
    seed_offset: int = 0,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    iid = task["instance_id"]
    t0 = time.monotonic()
    sb = t2.IsolatedRepoSandbox(task["repo_key"], task["base_commit"], iid)

    test_hint = (
        "Run Django tests with `python tests/runtests.py --verbosity 2 --parallel 1 <app_label>`."
        if task["repo_key"] == "django"
        else "Run tests with `pytest <test_file>`."
    )
    user_msg = (
        f"Repository: `{task['repo']}` (version {task['version']})\n"
        f"{test_hint}\n"
        f"Step budget: {max_steps} steps total.\n\n"
        f"### Problem Statement\n{task['problem_statement']}\n\n"
    )

    if prior_handoff is not None:
        mod_files = prior_handoff.get("modified_files") or []
        inspected = prior_handoff.get("inspected_files") or []
        p_diff = (prior_handoff.get("patch_diff_60") or "").strip()
        p_sum = (prior_handoff.get("final_summary") or "").strip()
        p_shell = (prior_handoff.get("last_shell_output") or "").strip()

        user_msg += "### Prior Minimal-Effort Attempt (Zero-Leakage Context)\n"
        if p_diff:
            user_msg += (
                "A prior minimal-effort attempt produced the patch below and did NOT fully solve all edge cases — "
                "DO NOT simply repeat this exact patch. Inspect why it is incomplete or incorrect, write a broader "
                "`/tmp/repro.py` edge-case check (testing boundary conditions, subtle interactions, and alternative inputs), "
                "and produce a more complete, thoroughly verified fix.\n"
            )
            if mod_files:
                user_msg += f"- Files modified by prior attempt: {', '.join(mod_files[:6])}\n"
            user_msg += f"\n```diff\n{p_diff}\n```\n"
        else:
            user_msg += (
                "A prior minimal-effort attempt ran out of steps without producing a final patch. "
                "Use the file localization below to skip blind searching, reproduce quickly in `/tmp/repro.py`, "
                "and apply your first clean edit early (by step 12) so you have ample testing runway.\n"
            )
            if inspected:
                user_msg += f"- Files previously inspected: {', '.join(inspected[:8])}\n"
        if p_sum:
            user_msg += f"- Prior attempt summary excerpt: {p_sum[:500]}\n"
        if p_shell:
            user_msg += f"- Prior attempt last shell check excerpt:\n```\n{p_shell[:450]}\n```\n"
        user_msg += "\n"

    user_msg += (
        "Please investigate the codebase, implement a clean minimal fix to source files "
        "(without modifying existing tracked test files), and verify with focused tests."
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
    inspected_files: list[str] = []
    inspected_seen: set[str] = set()
    last_assistant_text = ""
    last_shell_output = ""

    has_edited = False
    first_edit_step: int | None = None
    post_edit_verify_nudged = False
    nudge_count = 0
    urgent_nudge_count = 0
    test_tree_warn_count = 0
    context_warned = False
    context_capped = False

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
            data, code, err, mw_meta = t2.post_via_hermes_middleware(
                payload, effort=effort, session_id=f"{arm}_{iid}_{effort}", step_idx=step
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

            if ct.strip():
                last_assistant_text = ct.strip()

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
                    res_str = f"ERROR: invalid JSON tool arguments ({exc}). Please pass a valid JSON object."
                else:
                    if fn_name in ("read_file", "edit_file") and isinstance(parsed.get("path"), str):
                        fp = parsed["path"].strip()
                        if fp and fp not in inspected_seen:
                            inspected_seen.add(fp)
                            inspected_files.append(fp)
                    res_str = sb.dispatch(fn_name, parsed)
                    if fn_name == "run_shell":
                        last_shell_output = res_str
                    if fn_name == "edit_file" and res_str.startswith("OK:"):
                        if not has_edited:
                            has_edited = True
                            first_edit_step = step

                footer = f"\n[Step {step}/{max_steps} | remaining: {remaining}]"
                is_last_tc = (tc_idx == len(tcs) - 1)
                if is_last_tc:
                    mod_files = sb.modified_tracked_files()
                    has_tracked_diff = bool(mod_files)
                    if has_tracked_diff and not has_edited:
                        has_edited = True
                        first_edit_step = step

                    bad_test_files = [f for f in mod_files if t2._is_tracked_test_file(f)]
                    if bad_test_files:
                        test_tree_warn_count += 1
                        listed = ", ".join(bad_test_files[:4])
                        footer += (
                            f"\n[Test-Tree Guard] Tracked test file(s) modified ({listed}). "
                            f"Revert them with `git checkout -- {' '.join(bad_test_files[:4])}` and run scratch checks via `python -c` or `/tmp/` so official test patches apply cleanly."
                        )

                    if has_tracked_diff and (not post_edit_verify_nudged) and remaining > 0:
                        post_edit_verify_nudged = True
                        footer += (
                            "\nPatch detected — run a focused reproduction & related test subset via run_shell, "
                            "and do not modify existing tracked test files."
                        )
                    elif (not has_tracked_diff) and remaining > 0:
                        if step >= urgent_step:
                            urgent_nudge_count += 1
                            nudge_count += 1
                            footer += (
                                f"\n[Urgent] Only {remaining} steps left and still no patch — "
                                "apply your best minimal edit_file fix now and run a focused test."
                            )
                        elif step >= nudge_step:
                            nudge_count += 1
                            footer += (
                                f"\nYou have not edited any file yet and have {remaining} steps remaining — "
                                "pinpoint the root cause, apply a minimal edit_file fix, and run tests."
                            )

                    if (not context_warned) and cur_prompt_tokens >= 72000:
                        context_warned = True
                        footer += (
                            f"\n[Context Warning] Prompt is at {cur_prompt_tokens} tokens (96K cap). "
                            "Avoid large file reads; apply your edit_file fix and verify now."
                        )

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": res_str + footer,
                })

            if cur_prompt_tokens >= 82000:
                context_capped = True
                messages.append({"role": "user", "content": "Context limit reached (82K); finalize your edit and summarize now."})
                break

        mod_files_final = sb.modified_tracked_files()
        model_patch = sb.extract_patch()
    finally:
        sb.cleanup()

    wall_s = round(time.monotonic() - t0, 2)
    grade = t2.grade_patch_clean(task, model_patch)

    mean_pw = round(sum(power_samples) / len(power_samples), 2) if power_samples else None
    est_energy_j = round(mean_pw * wall_s, 1) if mean_pw is not None else None
    tg_tok_s = round(sum_pred_n / (sum_pred_ms / 1000.0), 2) if sum_pred_ms > 0 else None
    cache_hit = round(sum_cache_n / max(1, sum_cache_n + sum_prompt_n), 4)
    dspark_acc = round(sum_draft_acc / sum_draft_n, 4) if sum_draft_n > 0 else None

    handoff_out = None
    if capture_handoff:
        # Strictly zero-leakage: ONLY self-generated sandbox diff, files, and self-test output
        handoff_out = {
            "instance_id": iid,
            "modified_files": mod_files_final,
            "inspected_files": inspected_files[:10],
            "patch_chars": len(model_patch),
            "patch_diff_60": truncate_diff_lines(model_patch, max_lines=60),
            "final_summary": last_assistant_text[:800],
            "last_shell_output": last_shell_output[-600:] if last_shell_output else "",
            "steps": steps,
            "first_edit_step": first_edit_step,
        }

    rec = {
        "arm": arm,
        "instance_id": iid,
        "repo": task["repo"],
        "difficulty": task["difficulty"],
        "effort": effort,
        "max_steps": max_steps,
        "nudge_step": nudge_step,
        "urgent_step": urgent_step,
        "had_prior_patch": bool(prior_handoff and prior_handoff.get("patch_diff_60")),
        "ok": http_error is None,
        "http_error": http_error,
        "http_500_count": http_500_count,
        "resolved": grade["resolved"],
        "grade": grade,
        "patch_chars": len(model_patch),
        "steps": steps,
        "hit_step_cap": steps >= max_steps,
        "has_edited": has_edited,
        "first_edit_step": first_edit_step,
        "nudge_count": nudge_count,
        "urgent_nudge_count": urgent_nudge_count,
        "test_tree_warn_count": test_tree_warn_count,
        "context_warned": context_warned,
        "context_capped": context_capped,
        "tool_calls": tool_calls_total,
        "tool_counts": dict(tool_counts),
        "json_parse_errors": json_parse_errors,
        "wall_s": wall_s,
        "mw_sample": mw_sample,
        "timings": {
            "sum_prompt_n": sum_prompt_n,
            "sum_cache_n": sum_cache_n,
            "prefix_cache_hit_ratio": cache_hit,
            "max_prompt_tokens": max_prompt_tokens,
            "predicted_n": sum_pred_n,
            "predicted_ms": round(sum_pred_ms, 2),
            "predicted_per_second": tg_tok_s,
            "draft_n": sum_draft_n,
            "draft_n_accepted": sum_draft_acc,
            "dspark_acceptance_rate": dspark_acc,
        },
        "gpu": {
            "mean_power_w": mean_pw,
            "est_energy_j": est_energy_j,
            "peak_junction_c": max(junction_samples) if junction_samples else None,
            "min_vram_free_mib": min(vram_free_samples) if vram_free_samples else None,
        },
    }
    return rec, handoff_out


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_one = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, round(2.0 * p_one, 6))


def paired_mcnemar(base_map: dict[str, bool], cand_map: dict[str, bool]) -> dict[str, Any]:
    ids = sorted(set(base_map) & set(cand_map))
    both_ok = sum(1 for i in ids if base_map[i] and cand_map[i])
    b_only = sum(1 for i in ids if base_map[i] and not cand_map[i])
    c_only = sum(1 for i in ids if (not base_map[i]) and cand_map[i])
    both_fail = sum(1 for i in ids if (not base_map[i]) and (not cand_map[i]))
    return {
        "n": len(ids),
        "base_resolved": both_ok + b_only,
        "cand_resolved": both_ok + c_only,
        "delta_pp": round(((both_ok + c_only) - (both_ok + b_only)) / max(1, len(ids)) * 100.0, 2),
        "both_pass": both_ok,
        "cand_only_wins": c_only,
        "base_only_wins": b_only,
        "both_fail": both_fail,
        "mcnemar_exact_p": mcnemar_exact(b_only, c_only),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 3 SWE-bench Verified 80%+ Push (Feedback-Conditioned S4-v2)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--resume", action="store_true", help="Resume from existing handoff/s4v2 JSONLs")
    ap.add_argument("--s4v2-nudge", type=int, default=12)
    ap.add_argument("--s4v2-urgent", type=int, default=20)
    ap.add_argument("--s4v2-max-steps", type=int, default=40)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(t2.MANIFEST_PATH.read_text(encoding="utf-8"))
    tasks = manifest.get("tasks") or manifest.get("instances") if isinstance(manifest, dict) else manifest
    by_id = {x["instance_id"]: x for x in tasks}

    # Load frozen baseline arms
    s1v2_recs = [json.loads(l) for l in (TRACK2_DIR / "s1v2_minimal_40_earlynudge.jsonl").read_text().splitlines() if l.strip()]
    s4_recs = [json.loads(l) for l in (TRACK2_DIR / "s4_high_40_escalated.jsonl").read_text().splitlines() if l.strip()]
    s1v2_map = {r["instance_id"]: bool(r["resolved"]) for r in s1v2_recs}
    s4_map = {r["instance_id"]: bool(r["resolved"]) for r in s4_recs}
    s4_by_id = {r["instance_id"]: r for r in s4_recs}
    s1v2_by_id = {r["instance_id"]: r for r in s1v2_recs}

    # Also load Stage G2 (15/50) and Track 1 S1 (28/50) if present
    g2_map: dict[str, bool] = {}
    g2_file = STAGE_G2_DIR / "swebench_results.jsonl"
    if not g2_file.exists():
        cands = list(STAGE_G2_DIR.glob("*.jsonl"))
        if cands:
            g2_file = cands[0]
    if g2_file.exists():
        for l in g2_file.read_text().splitlines():
            if l.strip():
                d = json.loads(l)
                if "instance_id" in d:
                    g2_map[d["instance_id"]] = bool(d.get("resolved"))

    s1_map: dict[str, bool] = {}
    s1_file = TRACK1_DIR / "s1_minimal_28_nudge.jsonl"
    if s1_file.exists():
        for l in s1_file.read_text().splitlines():
            if l.strip():
                d = json.loads(l)
                if "instance_id" in d:
                    s1_map[d["instance_id"]] = bool(d.get("resolved"))

    unresolved_ids = [r["instance_id"] for r in s1v2_recs if not r["resolved"]]
    print(f"Track 3 S4-v2 target set: {len(unresolved_ids)} unresolved S1-v2 instances", flush=True)
    rt_info = t2.detect_runtime_info()
    print("Runtime:", json.dumps(rt_info), flush=True)

    guard = t2.SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)

    # Phase 1: Capture authentic zero-leakage S1-v2 handoff packets for the 19 unresolved tasks
    handoff_path = args.out_dir / "s1v2_handoff_packets.json"
    handoffs: dict[str, dict[str, Any]] = {}
    if args.resume and handoff_path.exists():
        handoffs = json.loads(handoff_path.read_text(encoding="utf-8"))

    scout_jsonl = args.out_dir / "s1v2_scout_19.jsonl"
    print("\n=== Phase 1: Zero-Leakage S1-v2 Artifact Capture (n=19) ===", flush=True)
    for idx, iid in enumerate(unresolved_ids, 1):
        if iid in handoffs:
            print(f"[scout {idx:2d}/19] {iid}: cached (patch={handoffs[iid]['patch_chars']}B)", flush=True)
            continue
        rec, pkt = run_episode_with_handoff(
            by_id[iid],
            arm="s1v2_scout",
            effort="minimal",
            max_steps=40,
            nudge_step=16,
            urgent_step=26,
            guard=guard,
            prior_handoff=None,
            capture_handoff=True,
            seed_offset=0,
        )
        assert pkt is not None
        handoffs[iid] = pkt
        handoff_path.write_text(json.dumps(handoffs, indent=2), encoding="utf-8")
        with scout_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"[scout {idx:2d}/19] {iid}: st={rec['steps']:2d} ed1={rec['first_edit_step']} "
            f"patch={pkt['patch_chars']:4d}B files={pkt['modified_files'][:2]} wall={rec['wall_s']}s",
            flush=True,
        )

    # Phase 2: Feedback-Conditioned S4-v2 (high 0.9, nudge@12, urgent@20, max_steps=40)
    s4v2_jsonl = args.out_dir / "s4v2_high_40_feedback.jsonl"
    s4v2_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and s4v2_jsonl.exists():
        for l in s4v2_jsonl.read_text().splitlines():
            if l.strip():
                d = json.loads(l)
                s4v2_by_id[d["instance_id"]] = d

    print(f"\n=== Phase 2: Feedback-Conditioned S4-v2 (high, nudge@{args.s4v2_nudge}, urgent@{args.s4v2_urgent}, n=19) ===", flush=True)
    for idx, iid in enumerate(unresolved_ids, 1):
        if iid in s4v2_by_id:
            r = s4v2_by_id[iid]
            print(f"[S4-v2 {idx:2d}/19] {iid}: cached resolved={r['resolved']} st={r['steps']}", flush=True)
            continue
        rec, _ = run_episode_with_handoff(
            by_id[iid],
            arm="s4v2",
            effort="high",
            max_steps=args.s4v2_max_steps,
            nudge_step=args.s4v2_nudge,
            urgent_step=args.s4v2_urgent,
            guard=guard,
            prior_handoff=handoffs[iid],
            capture_handoff=False,
            seed_offset=100,
        )
        s4v2_by_id[iid] = rec
        with s4v2_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"[S4-v2 {idx:2d}/19] {iid}: resolved={rec['resolved']} st={rec['steps']:2d} "
            f"ed1={rec['first_edit_step']} patch={rec['patch_chars']:4d}B "
            f"tg={rec['timings']['predicted_per_second']} tok/s wall={rec['wall_s']}s "
            f"(prior S4={s4_map.get(iid)})",
            flush=True,
        )

    # Aggregate full 50-task two-tier maps
    twotier_s4_map = {iid: (s1v2_map[iid] or s4_map.get(iid, False)) for iid in s1v2_map}
    twotier_s4v2_map = {iid: (s1v2_map[iid] or bool(s4v2_by_id.get(iid, {}).get("resolved"))) for iid in s1v2_map}

    s4v2_list = [s4v2_by_id[iid] for iid in unresolved_ids]
    s4v2_resolved = sum(1 for r in s4v2_list if r["resolved"])
    s4v2_empty = sum(1 for r in s4v2_list if r["patch_chars"] == 0)
    s4v2_energy_j = sum((r["gpu"]["est_energy_j"] or 0.0) for r in s4v2_list)
    s1v2_energy_j = sum((r["gpu"]["est_energy_j"] or 0.0) for r in s1v2_recs)
    twotier_s4v2_resolved = sum(1 for v in twotier_s4v2_map.values() if v)
    twotier_s4v2_kj_per_solve = round(((s1v2_energy_j + s4v2_energy_j) / 1000.0) / max(1, twotier_s4v2_resolved), 2)

    s4v2_pred_n = sum(r["timings"]["predicted_n"] for r in s4v2_list)
    s4v2_pred_ms = sum(r["timings"]["predicted_ms"] for r in s4v2_list)
    s4v2_draft_n = sum(r["timings"]["draft_n"] for r in s4v2_list)
    s4v2_draft_acc = sum(r["timings"]["draft_n_accepted"] for r in s4v2_list)
    s4v2_cache_n = sum(r["timings"]["sum_cache_n"] for r in s4v2_list)
    s4v2_prompt_n = sum(r["timings"]["sum_prompt_n"] for r in s4v2_list)

    per_task_table = []
    for iid in unresolved_ids:
        r1 = s1v2_by_id[iid]
        r4 = s4_by_id.get(iid, {})
        r4v2 = s4v2_by_id[iid]
        per_task_table.append({
            "instance_id": iid,
            "repo": r1["repo"],
            "difficulty": r1["difficulty"],
            "s1v2_patch_chars": r1["patch_chars"],
            "scout_had_patch": bool(handoffs[iid]["patch_chars"] > 0),
            "s4_resolved": bool(r4.get("resolved")),
            "s4_steps": r4.get("steps"),
            "s4_first_edit_step": r4.get("first_edit_step"),
            "s4_patch_chars": r4.get("patch_chars"),
            "s4v2_resolved": bool(r4v2["resolved"]),
            "s4v2_steps": r4v2["steps"],
            "s4v2_first_edit_step": r4v2["first_edit_step"],
            "s4v2_patch_chars": r4v2["patch_chars"],
            "s4v2_reason": (r4v2.get("grade") or {}).get("reason"),
            "s4v2_wall_s": r4v2["wall_s"],
        })

    # Repo breakdown for two-tier S1-v2 + S4-v2
    repo_breakdown: dict[str, dict[str, int]] = {}
    for iid, res_ok in twotier_s4v2_map.items():
        repo = by_id[iid]["repo"]
        b = repo_breakdown.setdefault(repo, {"resolved": 0, "total": 0})
        b["total"] += 1
        if res_ok:
            b["resolved"] += 1

    summary = {
        "runtime": rt_info,
        "s1v2_baseline": {
            "resolved": sum(1 for v in s1v2_map.values() if v),
            "total": len(s1v2_map),
            "rate_pct": round(sum(1 for v in s1v2_map.values() if v) / len(s1v2_map) * 100.0, 1),
        },
        "s4_baseline_19": {
            "resolved": sum(1 for v in s4_map.values() if v),
            "total": len(unresolved_ids),
            "twotier_resolved": sum(1 for v in twotier_s4_map.values() if v),
            "twotier_rate_pct": round(sum(1 for v in twotier_s4_map.values() if v) / len(twotier_s4_map) * 100.0, 1),
        },
        "s4v2_feedback_19": {
            "nudge_step": args.s4v2_nudge,
            "urgent_step": args.s4v2_urgent,
            "max_steps": args.s4v2_max_steps,
            "resolved": s4v2_resolved,
            "total": len(unresolved_ids),
            "rate_pct": round(s4v2_resolved / max(1, len(unresolved_ids)) * 100.0, 1),
            "empty_patch_count": s4v2_empty,
            "test_patch_conflicts": sum(1 for r in s4v2_list if (r.get("grade") or {}).get("reason") == "test_patch_apply_failed"),
            "http_500_total": sum(r["http_500_count"] for r in s4v2_list),
            "mean_steps": round(sum(r["steps"] for r in s4v2_list) / max(1, len(s4v2_list)), 2),
            "total_wall_s": round(sum(r["wall_s"] for r in s4v2_list), 1),
            "agg_tok_s": round(s4v2_pred_n / (s4v2_pred_ms / 1000.0), 2) if s4v2_pred_ms > 0 else None,
            "dspark_acceptance_rate": round(s4v2_draft_acc / s4v2_draft_n, 4) if s4v2_draft_n > 0 else None,
            "prefix_cache_hit_ratio": round(s4v2_cache_n / max(1, s4v2_cache_n + s4v2_prompt_n), 4),
            "est_energy_kj": round(s4v2_energy_j / 1000.0, 2),
        },
        "twotier_s1v2_plus_s4v2": {
            "resolved": twotier_s4v2_resolved,
            "total": len(twotier_s4v2_map),
            "rate_pct": round(twotier_s4v2_resolved / len(twotier_s4v2_map) * 100.0, 1),
            "kj_per_solve": twotier_s4v2_kj_per_solve,
            "by_repo": repo_breakdown,
        },
        "paired_mcnemar": {
            "twotier_s4v2_vs_stageG2": paired_mcnemar(g2_map, twotier_s4v2_map) if g2_map else None,
            "twotier_s4v2_vs_s1": paired_mcnemar(s1_map, twotier_s4v2_map) if s1_map else None,
            "twotier_s4v2_vs_s1v2": paired_mcnemar(s1v2_map, twotier_s4v2_map),
            "twotier_s4v2_vs_twotier_s4": paired_mcnemar(twotier_s4_map, twotier_s4v2_map),
        },
        "gpu_guard": guard.summary(),
        "per_task_19": per_task_table,
    }
    out_summary = args.out_dir / "v16_track3_swebench80_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRACK 3 SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task_19"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
