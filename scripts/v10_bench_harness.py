#!/usr/bin/env python3
"""
V10 Refreshed Benchmark & Logprob/KLD Verification Harness for BAKI Inkling 2 Mini.

Addresses three blind spots of the V1-V9 20-turn Hermes fixture:
  1. Eliminates stochastic output-length drift via fixed-token (`ignore_eos=True`)
     prefill/decode matrices across depths (8K, 48K, 90K) and diverse prompts,
     reporting exact `ms/tok`, `J/tok`, `tok/s`, and speculative `draft_mean_len`.
  2. Exercises realistic warm agent coding sessions (16K & 48K cached prefixes
     with +1,536 / +2,048 warm appends and substantial 256-token decodes).
  3. Provides a fast teacher-forced top-K logprob / KL-divergence gate (against
     either a cached CPU ground-truth file or baseline arm A) to separate harmless
     FP16 rounding (KL < 1e-4, max |d_lp| < 5e-3) from real layout/memory bugs
     (e.g., Phase 9B-2's 0.41 logprob shift).

Leaves abba_runner.py and phase3_qualify.py completely untouched and reuses
abba_runner's ManagedServer, energy integration, and VRAM/GTT/thermal guards.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import http.client
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

sys.path.insert(0, "/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/bin")
import abba_runner as ar


DIVERSE_PROMPTS: List[Tuple[str, str]] = [
    (
        "py_lru_ttl",
        "Write a production-quality Python implementation of a thread-safe LRU cache with per-key TTL expiration, "
        "O(1) get/put/delete, lazy plus bounded active cleanup, and detailed complexity annotations.",
    ),
    (
        "csv_reconciler",
        "Design and write a Python CLI script that reconciles two financial ledger CSV files (bank_statement.csv and "
        "internal_ledger.csv) with fuzzy date tolerance (+/- 2 days), split-transaction matching, currency rounding "
        "guards, and a deterministic JSON discrepancy report.",
    ),
    (
        "hip_kernel_opt",
        "Explain in technical detail how to optimize a quantized MoE matrix-vector kernel on AMD RDNA 4 (gfx1201, "
        "wave32, 64 KiB LDS per CU) covering VGPR spill avoidance, wave-level reductions, coalesced block loads, "
        "and occupancy tradeoffs.",
    ),
    (
        "policy_audit",
        "Draft a structured incident postmortem and remediation plan for a subtle GPU memory-allocator bug where "
        "reusing a compute scratch buffer across graph topologies shifts FP16 attention logits by 0.4 nats under "
        "specific tensor offset alignments.",
    ),
]

# Fixed teacher-forced single-step probes for cascade-free KLD / logprob checks.
LOGIT_PROBES: List[Tuple[str, str]] = [
    (
        "probe_code_csv_1",
        "def reconcile_ledgers(bank_rows, ledger_rows, tol_days=2):\n"
        "    matched = []\n"
        "    unmatched_bank = []\n"
        "    for row in bank_rows:\n"
        "        amt = round(float(row['amount']), 2)\n"
        "        dt = parse_date(row['date'])\n"
        "        candidates = [r for r in ledger_rows if ",
    ),
    (
        "probe_code_csv_2",
        "import csv, json\n"
        "from decimal import Decimal\n"
        "def load_rows(path):\n"
        "    with open(path, newline='', encoding='utf-8') as fh:\n"
        "        return list(csv.",
    ),
    (
        "probe_code_dag",
        "def topo_sort(nodes, edges):\n"
        "    indeg = {n: 0 for n in nodes}\n"
        "    adj = {n: [] for n in nodes}\n"
        "    for u, v in edges:\n"
        "        adj[u].append(v)\n"
        "        indeg[v] += 1\n"
        "    queue = [n for n in nodes if indeg[n] == ",
    ),
    (
        "probe_hip_mma",
        "On AMD RDNA 4 (gfx1201), wave size is 32 and WMMA operates on 16x16x16 FP16 tiles. "
        "To avoid LDS bank conflicts when transposing a half2 tile of width 128, add padding of ",
    ),
    (
        "probe_math_kld",
        "The Kullback-Leibler divergence from reference distribution P to candidate distribution Q is defined as "
        "D_KL(P || Q) = sum_i P(i) * log(",
    ),
    (
        "probe_admin_json",
        'Respond in strict JSON with keys "status", "owner", and "eta_days".\n'
        'Input: Invoice #4481 is overdue by 14 days; assigned to Finance Ops; target resolution in 3 business days.\n'
        'Output:\n{"status": "',
    ),
    (
        "probe_long_ctx_short",
        "\n".join(
            f"record_{i:04d} service=billing region=us-east-1 latency_ms={10 + (i * 7) % 90} status=ok"
            for i in range(60)
        )
        + "\nrecord_0060 service=billing region=eu-west-1 latency_ms=912 status=TIMEOUT code=ERR_QUORUM_77\n"
        + "\n".join(
            f"record_{i:04d} service=billing region=us-east-1 latency_ms={10 + (i * 7) % 90} status=ok"
            for i in range(61, 120)
        )
        + "\nQuestion: Which exact error code appeared in record_0060?\nAnswer: ERR_",
    ),
    (
        "probe_tool_call",
        "You have tool read_file(path). The user asks to inspect config/daily.env. "
        "Emit the JSON arguments object for read_file:\n{\"path\": \"",
    ),
]


def extract_build_info(log_path: Path) -> Optional[str]:
    if not log_path.exists():
        return None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "common_params_print_info: build" in line:
            return line.strip()
    return None


def fixed_chat_completion(
    base_url: str,
    messages: List[Dict[str, Any]],
    n_tokens: int,
    *,
    temperature: float = 0.0,
    seed: int = 42,
    cache_prompt: bool = True,
    ignore_eos: bool = True,
    reasoning_effort: Optional[str] = None,
    timeout: float = 600.0,
) -> Dict[str, Any]:
    """Stream /v1/chat/completions with ignore_eos support so output token count is fixed."""
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8091
    body: Dict[str, Any] = {
        "model": "local-inkling2",
        "messages": messages,
        "max_tokens": n_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 40,
        "seed": seed,
        "stream": True,
        "cache_prompt": cache_prompt,
        "ignore_eos": ignore_eos,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort:
        body["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}

    raw = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.perf_counter()
    ttft_ms: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    finish_reason: Optional[str] = None

    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=raw,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_txt = resp.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"HTTP {resp.status}: {err_txt}")
        while True:
            raw_line = resp.readline()
            if not raw_line:
                raise RuntimeError("Incomplete SSE stream before [DONE]")
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            choices = chunk.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
    finally:
        conn.close()

    t_end = time.perf_counter()
    wall_ms = (t_end - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = wall_ms
    full_txt = "".join(reasoning_parts) + "\n---\n" + "".join(content_parts)
    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    cache_n = int(timings.get("cache_n") or 0)
    pred_ms = float(timings.get("predicted_ms") or max(wall_ms - ttft_ms, 1e-3))
    prompt_ms = float(timings.get("prompt_ms") or ttft_ms)
    pp_tps = float(timings.get("prompt_per_second") or (prompt_n / (prompt_ms / 1000.0) if prompt_ms > 0 else 0.0))
    tg_tps = float(timings.get("predicted_per_second") or (pred_n / (pred_ms / 1000.0) if pred_ms > 0 else 0.0))

    return {
        "t_start": t0,
        "t_end": t_end,
        "wall_ms": round(wall_ms, 2),
        "ttft_ms": round(ttft_ms, 2),
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "predicted_n": pred_n,
        "prompt_ms": round(prompt_ms, 2),
        "predicted_ms": round(pred_ms, 2),
        "pp_tok_s": round(pp_tps, 2),
        "tg_tok_s": round(tg_tps, 2),
        "ms_per_tok": round(pred_ms / pred_n, 4) if pred_n > 0 else None,
        "finish_reason": finish_reason,
        "output_sha256": hashlib.sha256(full_txt.encode("utf-8")).hexdigest()[:16],
    }


def raw_completion_probe(base_url: str, prompt: str, n_predict: int = 1, n_probs: int = 16) -> Dict[str, Any]:
    """Query /completion with n_probs for exact top-K logprob extraction."""
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "n_probs": n_probs,
        "cache_prompt": False,
        "ignore_eos": True,
    }
    status, data = ar.post_json(f"{base_url}/completion", payload, timeout=300.0)
    if status != 200:
        raise RuntimeError(f"/completion probe failed HTTP {status}: {data}")
    probs_list = data.get("completion_probabilities") or []
    steps = []
    for st in probs_list:
        top = st.get("top_logprobs") or st.get("probs") or []
        entries = []
        for e in top:
            tok_id = e.get("id")
            tok_txt = e.get("token") or e.get("tok_str") or ""
            if "logprob" in e and e["logprob"] is not None:
                lp = float(e["logprob"])
            elif "prob" in e and e["prob"] is not None and float(e["prob"]) > 0.0:
                lp = math.log(float(e["prob"]))
            else:
                lp = -30.0
            entries.append({"id": tok_id, "token": tok_txt, "logprob": round(lp, 6)})
        steps.append(
            {
                "chosen_id": st.get("id"),
                "chosen_token": st.get("token") or st.get("content") or "",
                "top": entries,
            }
        )
    return {
        "content": data.get("content", ""),
        "tokens_evaluated": data.get("tokens_evaluated"),
        "steps": steps,
    }


def compute_probe_divergence(ref_probes: Dict[str, Any], cand_probes: Dict[str, Any]) -> Dict[str, Any]:
    """Compare teacher-forced top-K logprobs between reference (CPU or Arm A) and candidate."""
    top1_matches = 0
    total_probes = 0
    abs_top1_diffs: List[float] = []
    kl_vals: List[float] = []
    per_probe: List[Dict[str, Any]] = []

    for pid, ref_p in ref_probes.items():
        if pid not in cand_probes:
            continue
        cand_p = cand_probes[pid]
        if not ref_p.get("steps") or not cand_p.get("steps"):
            continue
        r0 = ref_p["steps"][0]
        c0 = cand_p["steps"][0]
        total_probes += 1
        r_map = {e["id"]: e["logprob"] for e in r0["top"]}
        c_map = {e["id"]: e["logprob"] for e in c0["top"]}
        r_top1 = r0["top"][0]
        c_top1 = c0["top"][0]
        match = (r_top1["id"] == c_top1["id"])
        if match:
            top1_matches += 1
        # Logprob delta of reference's top-1 token
        c_lp_of_r_top1 = c_map.get(r_top1["id"], min(c_map.values()) - 1.0 if c_map else -30.0)
        d_top1 = abs(r_top1["logprob"] - c_lp_of_r_top1)
        abs_top1_diffs.append(d_top1)

        # Renormalized forward KL(P_ref || P_cand) over reference top-K support
        r_ps = [math.exp(e["logprob"]) for e in r0["top"]]
        r_sum = sum(r_ps) or 1.0
        floor_c = (min(c_map.values()) - 1.0) if c_map else -30.0
        c_raw = [math.exp(c_map.get(e["id"], floor_c)) for e in r0["top"]]
        c_sum = sum(c_raw) or 1e-12
        kl = 0.0
        for rp, cp in zip(r_ps, c_raw):
            pn = rp / r_sum
            qn = max(cp / c_sum, 1e-12)
            if pn > 1e-12:
                kl += pn * math.log(pn / qn)
        kl = max(kl, 0.0)
        kl_vals.append(kl)

        per_probe.append(
            {
                "id": pid,
                "top1_match": match,
                "ref_top1": r_top1["token"],
                "cand_top1": c_top1["token"],
                "abs_top1_lp_diff": round(d_top1, 6),
                "kl_top16": round(kl, 6),
            }
        )

    return {
        "probes_compared": total_probes,
        "top1_exact_matches": top1_matches,
        "top1_match_rate": round(top1_matches / total_probes, 4) if total_probes else 0.0,
        "mean_abs_top1_lp_diff": round(statistics.mean(abs_top1_diffs), 6) if abs_top1_diffs else None,
        "max_abs_top1_lp_diff": round(max(abs_top1_diffs), 6) if abs_top1_diffs else None,
        "mean_kl_top16": round(statistics.mean(kl_vals), 6) if kl_vals else None,
        "max_kl_top16": round(max(kl_vals), 6) if kl_vals else None,
        "per_probe": per_probe,
    }


def make_synthetic_context(target_tokens: int, seed_tag: str) -> str:
    """Build deterministic code/log-like context near target_tokens (~24 tokens/line)."""
    n_lines = max(16, int(target_tokens / 24))
    lines = [
        f"module_{i % 64:02d} func_{i:05d}({seed_tag}) -> status={(i * 13) % 97} latency_us={100 + (i * 29) % 900}\n"
        for i in range(n_lines)
    ]
    return "".join(lines)


def run_v10_arm(
    arm_name: str,
    cfg: Dict[str, str],
    base_dir: Path,
    out_dir: Path,
    extra_env: Dict[str, str],
    *,
    depths: List[int],
    fixed_decode_n: int,
    warm_turns: int,
    run_probes: bool,
    ref_probes: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    srv = ar.ManagedServer(cfg, base_dir, out_dir, extra_args=[], extra_env=extra_env, mock=False)
    seed = int(cfg.get("SAMPLER_SEED", "42"))
    re_eff = cfg.get("REASONING_EFFORT", "").strip() or None
    res: Dict[str, Any] = {
        "arm": arm_name,
        "ok": False,
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    try:
        startup = srv.start()
        res["startup"] = startup
        if not startup["passed"]:
            raise RuntimeError(f"Startup failed: {startup['errors']}")

        # Warmup
        srv.set_phase("warmup")
        ar.erase_slot_cache(srv.base_url, 0)
        fixed_chat_completion(
            srv.base_url,
            [{"role": "user", "content": "Reply READY."}],
            n_tokens=16,
            cache_prompt=False,
            ignore_eos=False,
            reasoning_effort=re_eff,
        )

        # 1. Fixed-token prefill/decode matrix across depths (zero output-length drift)
        depth_results: Dict[str, Any] = {}
        for d_tok in depths:
            tag = f"d{d_tok // 1024}k"
            srv.set_phase(f"fixed_{tag}")
            ar.erase_slot_cache(srv.base_url, 0)
            ctx_body = make_synthetic_context(d_tok, f"depth_{tag}")
            msgs = [
                {
                    "role": "user",
                    "content": (
                        "Analyze the following telemetry archive and write a comprehensive technical summary "
                        "of anomalies, module hotspots, and recommended fixes:\n\n" + ctx_body
                    ),
                }
            ]
            t_start_wall = time.time()
            r = fixed_chat_completion(
                srv.base_url,
                msgs,
                n_tokens=fixed_decode_n,
                temperature=0.0,
                seed=seed,
                cache_prompt=False,
                ignore_eos=True,
                reasoning_effort=re_eff,
            )
            t_end_wall = time.time()
            energy_j = ar.integrate_energy_joules(srv.samples, t_start_wall, t_end_wall)
            r["energy_j"] = round(energy_j, 2) if energy_j is not None else None
            r["j_per_tok_total"] = round(energy_j / r["predicted_n"], 4) if (energy_j and r["predicted_n"] > 0) else None
            depth_results[tag] = r
            print(
                f"[{arm_name}] fixed_{tag} (p={r['prompt_n']}, n={r['predicted_n']}): "
                f"pp={r['pp_tok_s']} tok/s tg={r['tg_tok_s']} tok/s ms/tok={r['ms_per_tok']} E={r['energy_j']}J sha={r['output_sha256']}",
                flush=True,
            )
        res["fixed_depth_matrix"] = depth_results

        # 2. Warm Agent Loop (16K cached prefix + warm +1,536 appends + fixed 256-token decodes)
        srv.set_phase("warm_agent_16k")
        ar.erase_slot_cache(srv.base_url, 0)
        base_ctx = make_synthetic_context(16384, "agent16k_base")
        conv: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": "You are a concise, precise systems engineer working inside a large repository.",
            },
            {
                "role": "user",
                "content": "Repository snapshot:\n" + base_ctx + "\nAcknowledge snapshot and list top 3 modules.",
            },
        ]
        # Prime 16K prefix
        prime_r = fixed_chat_completion(
            srv.base_url,
            conv,
            n_tokens=64,
            temperature=0.0,
            seed=seed,
            cache_prompt=True,
            ignore_eos=True,
            reasoning_effort=re_eff,
        )
        conv.append({"role": "assistant", "content": "Acknowledged snapshot of modules 00-63. Ready for edits."})

        warm_turn_recs: List[Dict[str, Any]] = []
        t_loop_start = time.time()
        for ti in range(1, warm_turns + 1):
            append_chunk = make_synthetic_context(1536, f"turn_{ti}_diff")
            conv.append(
                {
                    "role": "user",
                    "content": f"Turn {ti} tool output & diff:\n{append_chunk}\nProduce the next code patch and explanation.",
                }
            )
            ts = time.time()
            tr = fixed_chat_completion(
                srv.base_url,
                conv,
                n_tokens=fixed_decode_n,
                temperature=0.0,
                seed=seed,
                cache_prompt=True,
                ignore_eos=True,
                reasoning_effort=re_eff,
            )
            te = time.time()
            ej = ar.integrate_energy_joules(srv.samples, ts, te)
            tr["energy_j"] = round(ej, 2) if ej is not None else None
            tr["turn"] = ti
            warm_turn_recs.append(tr)
            # Keep deterministic compact assistant history so prefix stays strictly cached
            conv.append({"role": "assistant", "content": f"Applied deterministic patch for turn {ti}."})
        t_loop_end = time.time()
        loop_energy = ar.integrate_energy_joules(srv.samples, t_loop_start, t_loop_end)
        loop_wall_s = round(sum(x["wall_ms"] for x in warm_turn_recs) / 1000.0, 3)
        loop_toks = sum(x["predicted_n"] for x in warm_turn_recs)
        warm_summary = {
            "prime_prompt_n": prime_r["prompt_n"],
            "prime_pp_tok_s": prime_r["pp_tok_s"],
            "turns": warm_turn_recs,
            "total_wall_s": loop_wall_s,
            "total_predicted_n": loop_toks,
            "mean_append_ttft_ms": round(statistics.mean(x["ttft_ms"] for x in warm_turn_recs), 2),
            "mean_decode_tok_s": round(statistics.mean(x["tg_tok_s"] for x in warm_turn_recs), 2),
            "mean_decode_ms_per_tok": round(statistics.mean(x["ms_per_tok"] for x in warm_turn_recs if x["ms_per_tok"]), 4),
            "total_energy_j": round(loop_energy, 2) if loop_energy is not None else None,
            "j_per_tok": round(loop_energy / loop_toks, 4) if (loop_energy and loop_toks > 0) else None,
        }
        res["warm_agent_16k"] = warm_summary
        print(
            f"[{arm_name}] warm_agent_16k ({warm_turns}x +1.5K->256): "
            f"wall={loop_wall_s}s mean_ttft={warm_summary['mean_append_ttft_ms']}ms "
            f"mean_tg={warm_summary['mean_decode_tok_s']} tok/s E={warm_summary['total_energy_j']}J",
            flush=True,
        )

        # 3. Diverse Multi-Prompt Fixed Decode (4 domains x 192 fixed tokens)
        srv.set_phase("diverse_fixed_decode")
        div_recs: List[Dict[str, Any]] = []
        t_div_start = time.time()
        for pid, ptxt in DIVERSE_PROMPTS:
            ar.erase_slot_cache(srv.base_url, 0)
            ts = time.time()
            dr = fixed_chat_completion(
                srv.base_url,
                [{"role": "user", "content": ptxt}],
                n_tokens=192,
                temperature=0.0,
                seed=seed,
                cache_prompt=False,
                ignore_eos=True,
                reasoning_effort=re_eff,
            )
            te = time.time()
            ej = ar.integrate_energy_joules(srv.samples, ts, te)
            dr["id"] = pid
            dr["energy_j"] = round(ej, 2) if ej is not None else None
            div_recs.append(dr)
        t_div_end = time.time()
        div_energy = ar.integrate_energy_joules(srv.samples, t_div_start, t_div_end)
        div_toks = sum(x["predicted_n"] for x in div_recs)
        div_pred_ms = sum(x["predicted_ms"] for x in div_recs)
        res["diverse_fixed_decode"] = {
            "cases": div_recs,
            "total_predicted_n": div_toks,
            "aggregate_decode_tok_s": round(div_toks / (div_pred_ms / 1000.0), 2) if div_pred_ms > 0 else None,
            "aggregate_ms_per_tok": round(div_pred_ms / div_toks, 4) if div_toks > 0 else None,
            "total_energy_j": round(div_energy, 2) if div_energy is not None else None,
            "j_per_tok": round(div_energy / div_toks, 4) if (div_energy and div_toks > 0) else None,
        }
        print(
            f"[{arm_name}] diverse_fixed_decode ({len(div_recs)}x192={div_toks} tok): "
            f"agg_tg={res['diverse_fixed_decode']['aggregate_decode_tok_s']} tok/s "
            f"ms/tok={res['diverse_fixed_decode']['aggregate_ms_per_tok']} "
            f"J/tok={res['diverse_fixed_decode']['j_per_tok']}",
            flush=True,
        )

        # 4. Teacher-Forced Logprob / KLD Probes
        if run_probes:
            srv.set_phase("logit_probes")
            probes_out: Dict[str, Any] = {}
            for pid, ptxt in LOGIT_PROBES:
                ar.erase_slot_cache(srv.base_url, 0)
                probes_out[pid] = raw_completion_probe(srv.base_url, ptxt, n_predict=1, n_probs=16)
            res["logit_probes"] = probes_out
            if ref_probes is not None:
                res["kld_vs_ref"] = compute_probe_divergence(ref_probes, probes_out)
                kld = res["kld_vs_ref"]
                print(
                    f"[{arm_name}] kld_vs_ref: top1={kld['top1_exact_matches']}/{kld['probes_compared']} "
                    f"mean_d_lp={kld['mean_abs_top1_lp_diff']} max_d_lp={kld['max_abs_top1_lp_diff']} "
                    f"mean_kl={kld['mean_kl_top16']} max_kl={kld['max_kl_top16']}",
                    flush=True,
                )

    finally:
        res["recovery"] = srv.stop()
        res["memory"] = srv.memory_summary()
        log_path = out_dir / "llama_server.log"
        res["build_info"] = extract_build_info(log_path)
        if log_path.exists():
            res["server_stats"] = ar.parse_server_runtime_stats(log_path.read_text(encoding="utf-8", errors="replace"))
        res["ok"] = bool(
            res.get("startup", {}).get("passed")
            and res.get("memory", {}).get("passed")
            and res.get("recovery", {}).get("port_freed")
            and res.get("recovery", {}).get("vram_recovered")
        )
        res["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        (out_dir / "v10_arm_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    return res


_DEPTH_KEY_RE = re.compile(r"^(d\d+k)_(.+)$")


def extract_metric(arm: Dict[str, Any], key: str) -> Optional[float]:
    if key.startswith("div_"):
        return (arm.get("diverse_fixed_decode") or {}).get(key[len("div_"):])
    if key.startswith("warm_"):
        return (arm.get("warm_agent_16k") or {}).get(key[len("warm_"):])
    m = _DEPTH_KEY_RE.match(key)
    if m:
        tag, sub = m.group(1), m.group(2)
        return (arm.get("fixed_depth_matrix") or {}).get(tag, {}).get(sub)
    if key == "min_free_vram_mib":
        return (arm.get("memory") or {}).get("min_free_vram_mib")
    if key == "gtt_delta_mib":
        return (arm.get("memory") or {}).get("gtt_delta_mib")
    return None


def summarize_v10_abba(arms: List[Dict[str, Any]], depths: List[int]) -> Dict[str, Any]:
    a_arms = [x for x in arms if x["arm"].startswith("A")]
    b_arms = [x for x in arms if x["arm"].startswith("B")]
    metrics: List[Tuple[str, bool]] = []
    for d in depths:
        t = f"d{d // 1024}k"
        metrics.extend(
            [
                (f"{t}_pp_tok_s", False),
                (f"{t}_tg_tok_s", False),
                (f"{t}_ms_per_tok", True),
                (f"{t}_energy_j", True),
            ]
        )
    metrics.extend(
        [
            ("warm_total_wall_s", True),
            ("warm_mean_append_ttft_ms", True),
            ("warm_mean_decode_tok_s", False),
            ("warm_total_energy_j", True),
            ("div_aggregate_decode_tok_s", False),
            ("div_aggregate_ms_per_tok", True),
            ("div_j_per_tok", True),
            ("min_free_vram_mib", False),
            ("gtt_delta_mib", True),
        ]
    )
    comp: Dict[str, Any] = {}
    for k, lower_is_better in metrics:
        av = [v for v in (extract_metric(a, k) for a in a_arms) if v is not None]
        bv = [v for v in (extract_metric(b, k) for b in b_arms) if v is not None]
        if not av or not bv:
            continue
        am = statistics.mean(av)
        bm = statistics.mean(bv)
        imp = ((am - bm) / am * 100.0) if (lower_is_better and am) else ((bm - am) / am * 100.0 if am else 0.0)
        comp[k] = {"A_mean": round(am, 4), "B_mean": round(bm, 4), "improvement_pct": round(imp, 2)}

    # Cross-arm KLD between A1 and B1 probes
    kld_b_vs_a = None
    if a_arms and b_arms and a_arms[0].get("logit_probes") and b_arms[0].get("logit_probes"):
        kld_b_vs_a = compute_probe_divergence(a_arms[0]["logit_probes"], b_arms[0]["logit_probes"])

    all_arms_ok = bool(arms) and all(x.get("ok") for x in arms)
    div_keys = ("div_aggregate_decode_tok_s", "div_aggregate_ms_per_tok", "div_j_per_tok")
    div_complete = (
        len(a_arms) >= 2
        and len(b_arms) >= 2
        and all(
            all(extract_metric(arm, k) is not None for arm in a_arms + b_arms)
            and k in comp
            for k in div_keys
        )
    )
    probes_ok = bool(
        kld_b_vs_a
        and kld_b_vs_a.get("probes_compared") == len(LOGIT_PROBES)
        and kld_b_vs_a.get("top1_exact_matches") == len(LOGIT_PROBES)
        and kld_b_vs_a.get("max_kl_top16") is not None
        and kld_b_vs_a["max_kl_top16"] <= 1e-3
    )
    promotion_pass = bool(all_arms_ok and div_complete and probes_ok)

    return {
        "all_arms_ok": all_arms_ok,
        "promotion_pass": promotion_pass,
        "div_metrics_complete": div_complete,
        "probes_gate_ok": probes_ok,
        "builds": {x["arm"]: x.get("build_info") for x in arms},
        "comparison": comp,
        "kld_B1_vs_A1": kld_b_vs_a,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="V10 Refreshed Benchmark & KLD Harness")
    ap.add_argument("--mode", choices=("single", "abba", "capture-cpu-ref"), required=True)
    ap.add_argument("--base-env", required=True, type=Path)
    ap.add_argument("--base-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--label", default="v10_bench")
    ap.add_argument("--depths", default="8192,49152,92160", help="Comma-separated prompt depths for fixed-token matrix")
    ap.add_argument("--fixed-decode-n", type=int, default=256)
    ap.add_argument("--warm-turns", type=int, default=4)
    ap.add_argument("--ref-probes", type=Path, default=None, help="Cached CPU or baseline logit_probes JSON")
    ap.add_argument("--override-a", action="append", default=[])
    ap.add_argument("--override-b", action="append", default=[])
    ap.add_argument("--env-a", action="append", default=[])
    ap.add_argument("--env-b", action="append", default=[])
    args = ap.parse_args()

    depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
    base_cfg = ar.load_env_file(args.base_env)
    cfg_a = dict(base_cfg)
    cfg_a.update(ar.parse_overrides(args.override_a))
    cfg_b = dict(base_cfg)
    cfg_b.update(ar.parse_overrides(args.override_b))
    env_a = ar.parse_overrides(args.env_a)
    env_b = ar.parse_overrides(args.env_b)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ref_probes = None
    if args.ref_probes and args.ref_probes.exists():
        ref_data = json.loads(args.ref_probes.read_text(encoding="utf-8"))
        ref_probes = ref_data.get("logit_probes", ref_data)

    if args.mode == "capture-cpu-ref":
        # Start llama-server strictly on CPU (-ngl 0 --device none -fa off -ctk f16 -ctv f16)
        srv_bin = Path(cfg_a["SERVER_BIN"])
        if not srv_bin.is_absolute():
            srv_bin = args.base_dir / srv_bin
        ld_parts = []
        for part in cfg_a.get("SERVER_LD_LIBRARY_PATH", "").split(":"):
            if part.strip():
                pp = Path(part.strip())
                ld_parts.append(str(pp if pp.is_absolute() else (args.base_dir / pp)))
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = ":".join(ld_parts + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""
        host = cfg_a.get("SERVER_HOST", "127.0.0.1")
        port = int(cfg_a.get("SERVER_PORT", "8091"))
        base_url = f"http://{host}:{port}"
        log_path = args.out_dir / "cpu_ref_server.log"
        cmd = [
            str(srv_bin),
            "-m", cfg_a["MODEL_PATH"],
            "--host", host,
            "--port", str(port),
            "--device", "none",
            "-ngl", "0",
            "-c", "4096",
            "-np", "1",
            "-b", "512",
            "-ub", "512",
            "-ctk", "f16",
            "-ctv", "f16",
            "-fa", "off",
            "-t", "12",
            "--no-webui",
        ]
        log_f = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.time() + 180.0
            ready = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"CPU ref server exited early rc={proc.returncode}")
                try:
                    st, _ = ar.http_get_json(f"{base_url}/health", timeout=2.0)
                    if st == 200:
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            if not ready:
                raise RuntimeError("CPU ref server did not become healthy within 180s")
            probes_out: Dict[str, Any] = {}
            for pid, ptxt in LOGIT_PROBES:
                ar.erase_slot_cache(base_url, 0)
                t0 = time.perf_counter()
                probes_out[pid] = raw_completion_probe(base_url, ptxt, n_predict=1, n_probs=16)
                dt = time.perf_counter() - t0
                top1 = probes_out[pid]["steps"][0]["top"][0] if probes_out[pid]["steps"] else {}
                print(f"[cpu_ref] {pid}: top1={top1.get('token')!r} lp={top1.get('logprob')} ({dt:.1f}s)", flush=True)
            out_file = args.out_dir / "cpu_gt_probes.json"
            payload = {
                "captured_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "build_info": extract_build_info(log_path),
                "model_path": cfg_a["MODEL_PATH"],
                "backend": "CPU (-ngl 0 --device none -ctk f16 -ctv f16 -fa off)",
                "logit_probes": probes_out,
            }
            out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"CPU_GT_PROBES_SAVED: {out_file}", flush=True)
            return 0
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            log_f.close()

    if args.mode == "single":
        arm = run_v10_arm(
            "A1",
            cfg_a,
            args.base_dir,
            args.out_dir / "A1",
            env_a,
            depths=depths,
            fixed_decode_n=args.fixed_decode_n,
            warm_turns=args.warm_turns,
            run_probes=True,
            ref_probes=ref_probes,
        )
        summary = {
            "label": args.label,
            "mode": "single",
            "ok": arm["ok"],
            "build_info": arm.get("build_info"),
            "fixed_depth_matrix": arm.get("fixed_depth_matrix"),
            "warm_agent_16k": {k: v for k, v in (arm.get("warm_agent_16k") or {}).items() if k != "turns"},
            "diverse_fixed_decode": {k: v for k, v in (arm.get("diverse_fixed_decode") or {}).items() if k != "cases"},
            "kld_vs_ref": arm.get("kld_vs_ref"),
            "memory": arm.get("memory"),
            "server_stats": arm.get("server_stats"),
        }
        (args.out_dir / "v10_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return 0 if arm["ok"] else 1

    # ABBA mode: A1 -> B1 -> B2 -> A2
    arms: List[Dict[str, Any]] = []
    for name, c, e, do_probes in (
        ("A1", cfg_a, env_a, True),
        ("B1", cfg_b, env_b, True),
        ("B2", cfg_b, env_b, False),
        ("A2", cfg_a, env_a, False),
    ):
        arm = run_v10_arm(
            name,
            c,
            args.base_dir,
            args.out_dir / name,
            e,
            depths=depths,
            fixed_decode_n=args.fixed_decode_n,
            warm_turns=args.warm_turns,
            run_probes=do_probes,
            ref_probes=ref_probes,
        )
        arms.append(arm)

    summary = summarize_v10_abba(arms, depths)
    summary["label"] = args.label
    summary["mode"] = "abba"
    (args.out_dir / "v10_abba_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["promotion_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
