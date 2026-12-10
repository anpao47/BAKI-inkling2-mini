#!/usr/bin/env python3
"""
Track 4 — SWE-bench Verified 80%+ (`S4-loc` Localization-Only Escalation + Empty-Patch/Revert Guard)
and Stratified `n = 100` Generalization Holdout on Promoted V17 (`daily96k`).

Key improvements over Track 3 `S4-v2`:
  1. `S4-loc` Localization-Only Handoff (Zero-Leakage): injects ONLY Pass-1's
     `modified_files` paths (strictly omitting Pass-1's wrong `patch_diff_60`,
     `final_summary`, and `last_shell_output` to prevent confirmation-bias anchoring).
  2. Deterministic Empty-Patch / Revert Guard:
     - Tracks `ever_had_diff` (`git diff --stat` non-empty) across steps.
     - If the agent reverts its edits back to an empty diff (`ever_had_diff` and
       `not has_tracked_diff`), injects a single prefix-stable nudge instructing it
       to apply a concrete minimal fix and re-run the failing test.
     - If `step >= 28` and still `not has_tracked_diff`, injects a single prefix-stable
       final-window nudge to commit a minimal concrete edit immediately.
  3. Supports `--mode s4loc` (`n=19` S1-v2 misses on `m50`), `--mode minisweep`
     (optional single-variable 3rd-tier budget sweep if `38-39/50`), and
     `--mode holdout` (Pass 1 `S1-v2` + Pass 2 winning escalator on a disjoint 50-task
     gold-verified holdout manifest, combining with `m50` for `n=100` + Wilson 95% CI).

All raw JSONLs are staged under `/home/asens/.gemini/antigravity/scratch/inkling2-v17-staging/stage_swebench80_v2/`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_SCRIPTS))
import run_track2_swebench60 as t2  # noqa: E402
import run_track3_swebench80 as t3  # noqa: E402

TRACK2_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v15-staging/stage_swebench60")
TRACK3_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v16-staging/stage_swebench80")
OUT_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v17-staging/stage_swebench80_v2")


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def post_with_optional_budget_override(
    payload: dict[str, Any],
    effort: str,
    *,
    session_id: str,
    step_idx: int,
    budget_override: int | None = None,
) -> tuple[dict[str, Any] | None, int, str | None, dict[str, Any]]:
    if budget_override is None:
        return t2.post_via_hermes_middleware(payload, effort=effort, session_id=session_id, step_idx=step_idx)

    # Single-variable override for optional mini-sweep while still exercising real middleware
    import urllib.error
    import urllib.request

    req_in = dict(payload)
    req_in["reasoning_effort"] = effort
    mw_out = t2.apply_llm_request_middleware(
        req_in,
        task_id=session_id,
        turn_id=f"step_{step_idx}",
        api_request_id=f"{session_id}_{step_idx}",
        session_id=session_id,
        platform="baki_swebench_track4",
        model=t2.MODEL,
        provider="custom",
        base_url=t2.BASE_URL,
        api_mode="chat_completions",
        api_call_count=step_idx,
    )
    wire = dict(mw_out.payload)
    extra = wire.pop("extra_body", None)
    if isinstance(extra, dict):
        wire.update(extra)
    wire["reasoning_budget_tokens"] = int(budget_override)
    if int(wire.get("max_tokens") or 0) < int(budget_override) + 1536:
        wire["max_tokens"] = int(budget_override) + 1536
    wire["stream"] = False
    mw_meta = {
        "temperature": wire.get("temperature"),
        "max_tokens": wire.get("max_tokens"),
        "reasoning_effort": wire.get("reasoning_effort"),
        "reasoning_budget_tokens": wire.get("reasoning_budget_tokens"),
        "mw_trace": [t.get("source") or t.get("plugin") for t in list(mw_out.trace or [])],
    }

    body = json.dumps(wire).encode("utf-8")
    last_code = 0
    last_err: str | None = None
    for attempt in range(1, 3):
        req = urllib.request.Request(
            f"{t2.BASE_URL}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer local-test-only"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300.0) as resp:
                return json.loads(resp.read().decode("utf-8")), resp.status, None, mw_meta
        except urllib.error.HTTPError as e:
            last_code = e.code
            last_err = f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:300]}"
            if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2.0)
                continue
            return None, last_code, last_err, mw_meta
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < 2:
                time.sleep(2.0)
                continue
            return None, 0, last_err, mw_meta
    return None, last_code, last_err, mw_meta


def run_episode_v2(
    task: dict[str, Any],
    *,
    arm: str,
    effort: str,
    max_steps: int,
    nudge_step: int,
    urgent_step: int,
    guard: t2.SyncGpuGuard,
    localization_files: list[str] | None = None,
    enable_empty_revert_guard: bool = True,
    capture_handoff: bool = False,
    seed_offset: int = 0,
    budget_override: int | None = None,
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

    clean_loc = [f for f in (localization_files or []) if isinstance(f, str) and f.strip()]
    if clean_loc:
        # Strictly localization-only (NO diff, NO summary, NO shell output — prevents confirmation bias!)
        user_msg += (
            "### Starting Point Hint (File Localization Only)\n"
            f"Candidate source file(s) likely relevant to this issue: {', '.join(clean_loc[:6])}\n"
            "Inspect these file(s) and their callers freshly from first principles, write a clean "
            "`/tmp/repro.py` covering both the reported symptom and edge cases, and implement a minimal, "
            "thoroughly verified fix. Verify that `git diff --stat` contains your final fix before finishing.\n\n"
        )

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

    has_edited = False
    ever_had_diff = False
    first_edit_step: int | None = None
    post_edit_verify_nudged = False
    revert_guard_nudged = False
    step28_empty_nudged = False
    finish_empty_retry_used = False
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
            data, code, err, mw_meta = post_with_optional_budget_override(
                payload,
                effort=effort,
                session_id=f"{arm}_{iid}_{effort}",
                step_idx=step,
                budget_override=budget_override,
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
                # Deterministic empty-patch stop guard: if agent tries to finish with 0-byte diff
                # and still has steps left, nudge once (prefix-stable append) to apply a concrete fix.
                cur_mods = sb.modified_tracked_files()
                if enable_empty_revert_guard and (not cur_mods) and (not finish_empty_retry_used) and step < max_steps - 1:
                    finish_empty_retry_used = True
                    nudge_count += 1
                    messages.append({
                        "role": "user",
                        "content": (
                            "[Empty-Patch Guard] `git diff --stat` is currently empty (0 bytes changed). "
                            "Do not finish without a patch: apply a concrete minimal fix using `edit_file` "
                            "and re-run your reproduction test to confirm it passes."
                        ),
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
                    res_str = f"ERROR: invalid JSON tool arguments ({exc}). Please pass a valid JSON object."
                else:
                    if fn_name in ("read_file", "edit_file") and isinstance(parsed.get("path"), str):
                        fp = parsed["path"].strip()
                        if fp and fp not in inspected_seen:
                            inspected_seen.add(fp)
                            inspected_files.append(fp)
                    res_str = sb.dispatch(fn_name, parsed)
                    if fn_name == "edit_file" and res_str.startswith("OK:"):
                        if not has_edited:
                            has_edited = True
                            first_edit_step = step

                footer = f"\n[Step {step}/{max_steps} | remaining: {remaining}]"
                is_last_tc = (tc_idx == len(tcs) - 1)
                if is_last_tc:
                    mod_files = sb.modified_tracked_files()
                    has_tracked_diff = bool(mod_files)
                    if has_tracked_diff:
                        ever_had_diff = True
                        if not has_edited:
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

                    if enable_empty_revert_guard and ever_had_diff and (not has_tracked_diff) and (not revert_guard_nudged) and remaining > 0:
                        revert_guard_nudged = True
                        nudge_count += 1
                        footer += (
                            "\n[Revert Guard] Your working tree diff reverted to 0 bytes. "
                            "Apply a concrete minimal fix to the target source file with `edit_file` and re-run the failing test."
                        )
                    elif enable_empty_revert_guard and step >= 28 and (not has_tracked_diff) and (not step28_empty_nudged) and remaining > 0:
                        step28_empty_nudged = True
                        urgent_nudge_count += 1
                        nudge_count += 1
                        footer += (
                            f"\n[Empty-Patch Guard] Step {step}/{max_steps} and `git diff --stat` is still 0 bytes — "
                            "stop exploring, apply your best concrete minimal fix via `edit_file` now, and run your failing test."
                        )
                    elif has_tracked_diff and (not post_edit_verify_nudged) and remaining > 0:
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
        # Strictly zero-leakage localization-only artifact
        handoff_out = {
            "instance_id": iid,
            "modified_files": mod_files_final,
            "inspected_files": inspected_files[:10],
            "patch_chars": len(model_patch),
            "steps": steps,
            "first_edit_step": first_edit_step,
        }

    rec = {
        "arm": arm,
        "instance_id": iid,
        "repo": task["repo"],
        "difficulty": task.get("difficulty", "unknown"),
        "effort": effort,
        "max_steps": max_steps,
        "nudge_step": nudge_step,
        "urgent_step": urgent_step,
        "budget_override": budget_override,
        "had_localization_hint": bool(clean_loc),
        "localization_files": clean_loc[:6],
        "ok": http_error is None,
        "http_error": http_error,
        "http_500_count": http_500_count,
        "resolved": grade["resolved"],
        "grade": grade,
        "patch_chars": len(model_patch),
        "steps": steps,
        "hit_step_cap": steps >= max_steps,
        "has_edited": has_edited,
        "ever_had_diff": ever_had_diff,
        "first_edit_step": first_edit_step,
        "revert_guard_nudged": revert_guard_nudged,
        "step28_empty_nudged": step28_empty_nudged,
        "finish_empty_retry_used": finish_empty_retry_used,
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


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if "instance_id" in d:
                    out[d["instance_id"]] = d
    return out


def aggregate_arm_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    resolved = sum(1 for r in recs if r["resolved"])
    pred_n = sum(r["timings"]["predicted_n"] for r in recs)
    pred_ms = sum(r["timings"]["predicted_ms"] for r in recs)
    draft_n = sum(r["timings"]["draft_n"] for r in recs)
    draft_acc = sum(r["timings"]["draft_n_accepted"] for r in recs)
    cache_n = sum(r["timings"]["sum_cache_n"] for r in recs)
    prompt_n = sum(r["timings"]["sum_prompt_n"] for r in recs)
    energy_j = sum((r["gpu"]["est_energy_j"] or 0.0) for r in recs)
    return {
        "resolved": resolved,
        "total": n,
        "rate_pct": round(resolved / max(1, n) * 100.0, 2),
        "wilson_95_ci_pct": list(wilson_ci_95(resolved, n)),
        "empty_patch_count": sum(1 for r in recs if r["patch_chars"] == 0),
        "revert_guard_triggers": sum(1 for r in recs if r.get("revert_guard_nudged")),
        "step28_empty_triggers": sum(1 for r in recs if r.get("step28_empty_nudged")),
        "finish_empty_retry_triggers": sum(1 for r in recs if r.get("finish_empty_retry_used")),
        "test_patch_conflicts": sum(1 for r in recs if (r.get("grade") or {}).get("reason") == "test_patch_apply_failed"),
        "http_500_total": sum(r.get("http_500_count", 0) for r in recs),
        "mean_steps": round(sum(r["steps"] for r in recs) / max(1, n), 2),
        "total_wall_s": round(sum(r["wall_s"] for r in recs), 1),
        "agg_tok_s": round(pred_n / (pred_ms / 1000.0), 2) if pred_ms > 0 else None,
        "dspark_acceptance_rate": round(draft_acc / draft_n, 4) if draft_n > 0 else None,
        "prefix_cache_hit_ratio": round(cache_n / max(1, cache_n + prompt_n), 4),
        "est_energy_kj": round(energy_j / 1000.0, 2),
    }


def run_s4loc_mode(args: argparse.Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(t2.MANIFEST_PATH.read_text(encoding="utf-8"))
    tasks = manifest.get("tasks") or manifest.get("instances") if isinstance(manifest, dict) else manifest
    by_id = {x["instance_id"]: x for x in tasks}

    s1v2_recs = [json.loads(l) for l in (TRACK2_DIR / "s1v2_minimal_40_earlynudge.jsonl").read_text().splitlines() if l.strip()]
    s4_recs = [json.loads(l) for l in (TRACK2_DIR / "s4_high_40_escalated.jsonl").read_text().splitlines() if l.strip()]
    s4v2_recs = [json.loads(l) for l in (TRACK3_DIR / "s4v2_high_40_feedback.jsonl").read_text().splitlines() if l.strip()]
    handoffs = json.loads((TRACK3_DIR / "s1v2_handoff_packets.json").read_text(encoding="utf-8"))

    s1v2_map = {r["instance_id"]: bool(r["resolved"]) for r in s1v2_recs}
    s4_map = {r["instance_id"]: bool(r["resolved"]) for r in s4_recs}
    s4v2_map = {r["instance_id"]: bool(r["resolved"]) for r in s4v2_recs}
    s1v2_by_id = {r["instance_id"]: r for r in s1v2_recs}
    s4_by_id = {r["instance_id"]: r for r in s4_recs}
    s4v2_by_id = {r["instance_id"]: r for r in s4v2_recs}

    unresolved_ids = [r["instance_id"] for r in s1v2_recs if not r["resolved"]]
    print(f"Track 4A S4-loc target set: {len(unresolved_ids)} unresolved S1-v2 instances", flush=True)
    rt_info = t2.detect_runtime_info()
    print("Runtime:", json.dumps(rt_info), flush=True)

    guard = t2.SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)

    out_jsonl = args.out_dir / "s4loc_high_40_m50.jsonl"
    done_by_id = load_jsonl_map(out_jsonl) if args.resume else {}

    print(f"\n=== Track 4A: S4-loc (high, nudge@{args.nudge}, urgent@{args.urgent}, localization-only + empty/revert guard, n={len(unresolved_ids)}) ===", flush=True)
    for idx, iid in enumerate(unresolved_ids, 1):
        if iid in done_by_id:
            r = done_by_id[iid]
            print(f"[S4-loc {idx:2d}/{len(unresolved_ids)}] {iid}: cached resolved={r['resolved']} st={r['steps']} patch={r['patch_chars']}B", flush=True)
            continue
        loc_files = list(handoffs.get(iid, {}).get("modified_files") or [])
        rec, _ = run_episode_v2(
            by_id[iid],
            arm="s4loc",
            effort="high",
            max_steps=args.max_steps,
            nudge_step=args.nudge,
            urgent_step=args.urgent,
            guard=guard,
            localization_files=loc_files,
            enable_empty_revert_guard=True,
            capture_handoff=False,
            seed_offset=args.seed_offset,
            budget_override=args.budget_override,
        )
        done_by_id[iid] = rec
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"[S4-loc {idx:2d}/{len(unresolved_ids)}] {iid}: resolved={rec['resolved']} st={rec['steps']:2d} "
            f"ed1={rec['first_edit_step']} patch={rec['patch_chars']:4d}B "
            f"revG={int(rec['revert_guard_nudged'])} s28G={int(rec['step28_empty_nudged'])} finG={int(rec['finish_empty_retry_used'])} "
            f"tg={rec['timings']['predicted_per_second']} tok/s wall={rec['wall_s']}s "
            f"(S4={s4_map.get(iid)} S4v2={s4v2_map.get(iid)})",
            flush=True,
        )

    s4loc_list = [done_by_id[iid] for iid in unresolved_ids]
    twotier_s4_map = {iid: (s1v2_map[iid] or s4_map.get(iid, False)) for iid in s1v2_map}
    twotier_s4v2_map = {iid: (s1v2_map[iid] or s4v2_map.get(iid, False)) for iid in s1v2_map}
    twotier_s4loc_map = {iid: (s1v2_map[iid] or bool(done_by_id[iid]["resolved"])) for iid in s1v2_map}

    s1v2_energy_j = sum((r["gpu"]["est_energy_j"] or 0.0) for r in s1v2_recs)
    s4loc_energy_j = sum((r["gpu"]["est_energy_j"] or 0.0) for r in s4loc_list)
    tt_resolved = sum(1 for v in twotier_s4loc_map.values() if v)
    tt_kj_per_solve = round(((s1v2_energy_j + s4loc_energy_j) / 1000.0) / max(1, tt_resolved), 2)

    repo_breakdown: dict[str, dict[str, int]] = {}
    for iid, ok in twotier_s4loc_map.items():
        b = repo_breakdown.setdefault(by_id[iid]["repo"], {"resolved": 0, "total": 0})
        b["total"] += 1
        if ok:
            b["resolved"] += 1

    per_task_19 = []
    for iid in unresolved_ids:
        r1 = s1v2_by_id[iid]
        r4 = s4_by_id.get(iid, {})
        r4v2 = s4v2_by_id.get(iid, {})
        rloc = done_by_id[iid]
        per_task_19.append({
            "instance_id": iid,
            "repo": r1["repo"],
            "difficulty": r1.get("difficulty", "unknown"),
            "loc_files_injected": rloc["localization_files"],
            "s4_resolved": bool(r4.get("resolved")),
            "s4v2_resolved": bool(r4v2.get("resolved")),
            "s4loc_resolved": bool(rloc["resolved"]),
            "s4loc_steps": rloc["steps"],
            "s4loc_first_edit_step": rloc["first_edit_step"],
            "s4loc_patch_chars": rloc["patch_chars"],
            "s4loc_reason": (rloc.get("grade") or {}).get("reason"),
            "s4loc_guards": {
                "revert": rloc["revert_guard_nudged"],
                "step28_empty": rloc["step28_empty_nudged"],
                "finish_empty_retry": rloc["finish_empty_retry_used"],
            },
            "s4loc_wall_s": rloc["wall_s"],
        })

    summary = {
        "runtime": rt_info,
        "s4loc_19": aggregate_arm_stats(s4loc_list),
        "twotier_s1v2_plus_s4loc": {
            "resolved": tt_resolved,
            "total": len(twotier_s4loc_map),
            "rate_pct": round(tt_resolved / len(twotier_s4loc_map) * 100.0, 2),
            "wilson_95_ci_pct": list(wilson_ci_95(tt_resolved, len(twotier_s4loc_map))),
            "kj_per_solve": tt_kj_per_solve,
            "by_repo": repo_breakdown,
        },
        "paired_mcnemar": {
            "twotier_s4loc_vs_s1v2": t3.paired_mcnemar(s1v2_map, twotier_s4loc_map),
            "twotier_s4loc_vs_twotier_s4": t3.paired_mcnemar(twotier_s4_map, twotier_s4loc_map),
            "twotier_s4loc_vs_twotier_s4v2": t3.paired_mcnemar(twotier_s4v2_map, twotier_s4loc_map),
        },
        "gpu_guard": guard.summary(),
        "per_task_19": per_task_19,
    }
    out_sum = args.out_dir / "track4a_s4loc_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== TRACK 4A (S4-loc) SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task_19"}, indent=2), flush=True)
    return 0


def run_minisweep_mode(args: argparse.Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(t2.MANIFEST_PATH.read_text(encoding="utf-8"))
    tasks = manifest.get("tasks") or manifest.get("instances") if isinstance(manifest, dict) else manifest
    by_id = {x["instance_id"]: x for x in tasks}

    s1v2_recs = [json.loads(l) for l in (TRACK2_DIR / "s1v2_minimal_40_earlynudge.jsonl").read_text().splitlines() if l.strip()]
    s1v2_map = {r["instance_id"]: bool(r["resolved"]) for r in s1v2_recs}
    s4loc_by_id = load_jsonl_map(args.out_dir / "s4loc_high_40_m50.jsonl")
    handoffs = json.loads((TRACK3_DIR / "s1v2_handoff_packets.json").read_text(encoding="utf-8"))

    rem_ids = [r["instance_id"] for r in s1v2_recs if (not r["resolved"]) and (not s4loc_by_id.get(r["instance_id"], {}).get("resolved"))]
    print(f"Track 4A Mini-Sweep target set: {len(rem_ids)} remaining misses, budget_override={args.budget_override}", flush=True)
    guard = t2.SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)

    out_jsonl = args.out_dir / f"s4loc_tier3_b{args.budget_override or 2048}_m50.jsonl"
    done_by_id = load_jsonl_map(out_jsonl) if args.resume else {}
    for idx, iid in enumerate(rem_ids, 1):
        if iid in done_by_id:
            print(f"[Tier3 {idx:2d}/{len(rem_ids)}] {iid}: cached resolved={done_by_id[iid]['resolved']}", flush=True)
            continue
        loc_files = list(handoffs.get(iid, {}).get("modified_files") or [])
        rec, _ = run_episode_v2(
            by_id[iid],
            arm=f"s4loc_t3_b{args.budget_override or 2048}",
            effort="high",
            max_steps=args.max_steps,
            nudge_step=args.nudge,
            urgent_step=args.urgent,
            guard=guard,
            localization_files=loc_files,
            enable_empty_revert_guard=True,
            capture_handoff=False,
            seed_offset=args.seed_offset,
            budget_override=args.budget_override,
        )
        done_by_id[iid] = rec
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"[Tier3 {idx:2d}/{len(rem_ids)}] {iid}: resolved={rec['resolved']} st={rec['steps']:2d} "
            f"patch={rec['patch_chars']:4d}B wall={rec['wall_s']}s",
            flush=True,
        )

    t3_list = [done_by_id[iid] for iid in rem_ids]
    comb_map = {
        iid: (s1v2_map[iid] or bool(s4loc_by_id.get(iid, {}).get("resolved")) or bool(done_by_id.get(iid, {}).get("resolved")))
        for iid in s1v2_map
    }
    comb_res = sum(1 for v in comb_map.values() if v)
    out = {
        "budget_override": args.budget_override,
        "tier3_arm": aggregate_arm_stats(t3_list),
        "threetier_resolved": comb_res,
        "threetier_total": len(comb_map),
        "threetier_rate_pct": round(comb_res / len(comb_map) * 100.0, 2),
        "threetier_wilson_95_ci_pct": list(wilson_ci_95(comb_res, len(comb_map))),
        "gpu_guard": guard.summary(),
    }
    (args.out_dir / f"track4a_minisweep_b{args.budget_override or 2048}_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== TRACK 4A MINI-SWEEP SUMMARY ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return 0


def run_holdout_mode(args: argparse.Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks = manifest.get("tasks") or manifest.get("instances") if isinstance(manifest, dict) else manifest
    by_id = {x["instance_id"]: x for x in tasks}
    all_ids = [x["instance_id"] for x in tasks]

    rt_info = t2.detect_runtime_info()
    print(f"Track 4B Holdout: n={len(all_ids)} tasks from {args.manifest}", flush=True)
    print("Runtime:", json.dumps(rt_info), flush=True)
    guard = t2.SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)

    # Pass 1: S1-v2 (minimal, max_steps=40, nudge@16, urgent@26)
    p1_jsonl = args.out_dir / "holdout50_pass1_s1v2.jsonl"
    p1_handoff_path = args.out_dir / "holdout50_pass1_handoffs.json"
    p1_by_id = load_jsonl_map(p1_jsonl) if args.resume else {}
    p1_handoffs: dict[str, Any] = json.loads(p1_handoff_path.read_text()) if (args.resume and p1_handoff_path.exists()) else {}

    print(f"\n=== Track 4B Pass 1: S1-v2 (minimal, max=40, nudge@16, urgent@26, n={len(all_ids)}) ===", flush=True)
    for idx, iid in enumerate(all_ids, 1):
        if iid in p1_by_id and iid in p1_handoffs:
            r = p1_by_id[iid]
            print(f"[H50 P1 {idx:2d}/{len(all_ids)}] {iid}: cached resolved={r['resolved']} st={r['steps']}", flush=True)
            continue
        rec, pkt = run_episode_v2(
            by_id[iid],
            arm="holdout_s1v2",
            effort="minimal",
            max_steps=40,
            nudge_step=16,
            urgent_step=26,
            guard=guard,
            localization_files=None,
            enable_empty_revert_guard=False,
            capture_handoff=True,
            seed_offset=0,
        )
        assert pkt is not None
        p1_by_id[iid] = rec
        p1_handoffs[iid] = pkt
        with p1_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        p1_handoff_path.write_text(json.dumps(p1_handoffs, indent=2) + "\n", encoding="utf-8")
        print(
            f"[H50 P1 {idx:2d}/{len(all_ids)}] {iid}: resolved={rec['resolved']} st={rec['steps']:2d} "
            f"ed1={rec['first_edit_step']} patch={rec['patch_chars']:4d}B "
            f"tg={rec['timings']['predicted_per_second']} tok/s wall={rec['wall_s']}s",
            flush=True,
        )

    p1_list = [p1_by_id[iid] for iid in all_ids]
    p1_misses = [iid for iid in all_ids if not p1_by_id[iid]["resolved"]]
    print(f"\nHoldout Pass 1 S1-v2 resolved: {len(all_ids) - len(p1_misses)}/{len(all_ids)} ({len(p1_misses)} misses for Pass 2)", flush=True)

    # Pass 2: winning escalator on Pass-1 misses
    p2_style = args.pass2_style
    p2_jsonl = args.out_dir / f"holdout50_pass2_{p2_style}.jsonl"
    p2_by_id = load_jsonl_map(p2_jsonl) if args.resume else {}

    print(f"\n=== Track 4B Pass 2: {p2_style} (high, max={args.max_steps}, nudge@{args.nudge}, urgent@{args.urgent}, n={len(p1_misses)}) ===", flush=True)
    for idx, iid in enumerate(p1_misses, 1):
        if iid in p2_by_id:
            r = p2_by_id[iid]
            print(f"[H50 P2 {idx:2d}/{len(p1_misses)}] {iid}: cached resolved={r['resolved']} st={r['steps']}", flush=True)
            continue
        loc_files = list(p1_handoffs.get(iid, {}).get("modified_files") or []) if p2_style == "s4loc" else None
        rec, _ = run_episode_v2(
            by_id[iid],
            arm=f"holdout_{p2_style}",
            effort="high",
            max_steps=args.max_steps,
            nudge_step=args.nudge,
            urgent_step=args.urgent,
            guard=guard,
            localization_files=loc_files,
            enable_empty_revert_guard=(p2_style == "s4loc"),
            capture_handoff=False,
            seed_offset=args.seed_offset,
            budget_override=args.budget_override,
        )
        p2_by_id[iid] = rec
        with p2_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"[H50 P2 {idx:2d}/{len(p1_misses)}] {iid}: resolved={rec['resolved']} st={rec['steps']:2d} "
            f"ed1={rec['first_edit_step']} patch={rec['patch_chars']:4d}B "
            f"tg={rec['timings']['predicted_per_second']} tok/s wall={rec['wall_s']}s",
            flush=True,
        )

    p2_list = [p2_by_id[iid] for iid in p1_misses]
    h50_p1_map = {iid: bool(p1_by_id[iid]["resolved"]) for iid in all_ids}
    h50_tt_map = {iid: (h50_p1_map[iid] or bool(p2_by_id.get(iid, {}).get("resolved"))) for iid in all_ids}

    h50_p1_res = sum(1 for v in h50_p1_map.values() if v)
    h50_tt_res = sum(1 for v in h50_tt_map.values() if v)
    h50_e_j = sum((r["gpu"]["est_energy_j"] or 0.0) for r in p1_list) + sum((r["gpu"]["est_energy_j"] or 0.0) for r in p2_list)
    h50_kj_per_solve = round((h50_e_j / 1000.0) / max(1, h50_tt_res), 2)

    h50_by_repo: dict[str, dict[str, int]] = {}
    for iid in all_ids:
        b = h50_by_repo.setdefault(by_id[iid]["repo"], {"p1_resolved": 0, "tt_resolved": 0, "total": 0})
        b["total"] += 1
        if h50_p1_map[iid]:
            b["p1_resolved"] += 1
        if h50_tt_map[iid]:
            b["tt_resolved"] += 1

    # Combine with m50 (existing Track 2 S1-v2 + Track 4A S4-loc if present, else Track 2 S4)
    m50_s1v2 = [json.loads(l) for l in (TRACK2_DIR / "s1v2_minimal_40_earlynudge.jsonl").read_text().splitlines() if l.strip()]
    m50_p2_file = args.out_dir / "s4loc_high_40_m50.jsonl" if p2_style == "s4loc" else (TRACK2_DIR / "s4_high_40_escalated.jsonl")
    m50_p2_map = load_jsonl_map(m50_p2_file)
    m50_p1_res = sum(1 for r in m50_s1v2 if r["resolved"])
    m50_tt_res = sum(1 for r in m50_s1v2 if (r["resolved"] or bool(m50_p2_map.get(r["instance_id"], {}).get("resolved"))))
    m50_e_j = sum((r["gpu"]["est_energy_j"] or 0.0) for r in m50_s1v2) + sum(
        (m50_p2_map[r["instance_id"]]["gpu"]["est_energy_j"] or 0.0)
        for r in m50_s1v2 if (not r["resolved"]) and r["instance_id"] in m50_p2_map
    )

    n100_p1_res = m50_p1_res + h50_p1_res
    n100_tt_res = m50_tt_res + h50_tt_res
    n100_total = len(m50_s1v2) + len(all_ids)
    n100_kj_per_solve = round(((m50_e_j + h50_e_j) / 1000.0) / max(1, n100_tt_res), 2)

    n100_by_repo: dict[str, dict[str, int]] = {}
    for r in m50_s1v2:
        b = n100_by_repo.setdefault(r["repo"], {"p1_resolved": 0, "tt_resolved": 0, "total": 0})
        b["total"] += 1
        if r["resolved"]:
            b["p1_resolved"] += 1
        if r["resolved"] or bool(m50_p2_map.get(r["instance_id"], {}).get("resolved")):
            b["tt_resolved"] += 1
    for repo, st in h50_by_repo.items():
        b = n100_by_repo.setdefault(repo, {"p1_resolved": 0, "tt_resolved": 0, "total": 0})
        b["total"] += st["total"]
        b["p1_resolved"] += st["p1_resolved"]
        b["tt_resolved"] += st["tt_resolved"]

    summary = {
        "runtime": rt_info,
        "manifest": str(args.manifest),
        "pass2_style": p2_style,
        "holdout50_pass1_s1v2": aggregate_arm_stats(p1_list),
        "holdout50_pass2": aggregate_arm_stats(p2_list),
        "holdout50_twotier": {
            "resolved": h50_tt_res,
            "total": len(all_ids),
            "rate_pct": round(h50_tt_res / max(1, len(all_ids)) * 100.0, 2),
            "wilson_95_ci_pct": list(wilson_ci_95(h50_tt_res, len(all_ids))),
            "kj_per_solve": h50_kj_per_solve,
            "by_repo": h50_by_repo,
            "mcnemar_twotier_vs_pass1": t3.paired_mcnemar(h50_p1_map, h50_tt_map),
        },
        "combined_n100": {
            "pass1_resolved": n100_p1_res,
            "pass1_total": n100_total,
            "pass1_rate_pct": round(n100_p1_res / max(1, n100_total) * 100.0, 2),
            "pass1_wilson_95_ci_pct": list(wilson_ci_95(n100_p1_res, n100_total)),
            "twotier_resolved": n100_tt_res,
            "twotier_total": n100_total,
            "twotier_rate_pct": round(n100_tt_res / max(1, n100_total) * 100.0, 2),
            "twotier_wilson_95_ci_pct": list(wilson_ci_95(n100_tt_res, n100_total)),
            "kj_per_solve": n100_kj_per_solve,
            "by_repo": n100_by_repo,
        },
        "gpu_guard": guard.summary(),
    }
    out_sum = args.out_dir / "track4b_holdout50_and_n100_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== TRACK 4B (HOLDOUT50 + COMBINED N=100) SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 4 SWE-bench Verified 80%+ (S4-loc) & Stratified n=100 Holdout")
    ap.add_argument("--mode", choices=("s4loc", "minisweep", "holdout"), required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--manifest", type=Path, default=OUT_DIR / "swebench_verified_holdout_50_manifest.json")
    ap.add_argument("--pass2-style", choices=("s4loc", "s4"), default="s4loc")
    ap.add_argument("--nudge", type=int, default=12)
    ap.add_argument("--urgent", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--seed-offset", type=int, default=150)
    ap.add_argument("--budget-override", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    try:
        if args.mode == "s4loc":
            return run_s4loc_mode(args)
        if args.mode == "minisweep":
            return run_minisweep_mode(args)
        return run_holdout_mode(args)
    finally:
        # Ensure ephemeral sandboxes directory is clean
        sb_dir = Path("/tmp/baki_swebench_sandboxes")
        if sb_dir.exists():
            for child in sb_dir.iterdir():
                shutil.rmtree(child, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
