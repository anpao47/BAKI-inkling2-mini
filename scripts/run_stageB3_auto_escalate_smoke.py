#!/usr/bin/env python3
"""
Stage B3 — Live Hermes `baki-inkling-budget` Opt-In Auto-Escalation Smoke (`auto_escalate_coding_effort: true`).

Tests the real `plugins/baki-inkling-budget` middleware policy (`auto_escalate_coding_effort=True`,
`auto_escalate_after_step=20`) against promoted V17 `daily96k` (`http://127.0.0.1:8091/v1`) on a real
> 20-step single-turn coding & debugging task inside an isolated temporary sandbox.

Never mutates `~/.hermes`, live `:9119`, or `hermes-inference-model.service`.
Verifies:
  1. 12/12 unit tests in `scripts/test_baki_inkling_budget.py` PASS.
  2. Steps 1..19 stay on `effort=minimal` with `coding_step=k/40` footers.
  3. Exact transition at step 20 (`auto_escalate=minimal->high@step20`) with
     `reasoning_effort="high"`, `reasoning_budget_tokens=2048`, `temperature=0.6`, `top_p=0.95`.
  4. Prefix-cache hit ratio >= 80% across the full >20-step coding turn (including across the step-20 transition!).
  5. Final sandbox test suite PASS (`EXIT_CODE=0`), 0 empty final replies, `min_vram_free_mib >= 1900 MiB`.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_INIT = REPO_ROOT / "plugins" / "baki-inkling-budget" / "__init__.py"
UNIT_TEST_SCRIPT = REPO_ROOT / "scripts" / "test_baki_inkling_budget.py"
DEFAULT_OUT = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v17-staging/stage_swebench80_v2/stageB3_auto_escalate_smoke_summary.json")

BASE_URL = "http://127.0.0.1:8091/v1"
MODEL = "Inkling-2-Mini-GSQ-RCO-IQ3_S"


def load_plugin_module():
    spec = importlib.util.spec_from_file_location("baki_inkling_budget_mod", str(PLUGIN_INIT))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_gpu_snap(card_idx: int = 1) -> dict[str, Any]:
    dev = f"/sys/class/drm/card{card_idx}/device"

    def _ri(p: str) -> int | None:
        try:
            return int(Path(p).read_text().strip())
        except OSError:
            return None

    used = _ri(f"{dev}/mem_info_vram_used")
    total = _ri(f"{dev}/mem_info_vram_total")
    junction = None
    for lp in sorted(glob.glob(f"{dev}/hwmon/hwmon*/temp*_label")):
        try:
            if Path(lp).read_text().strip().lower() == "junction":
                v = _ri(lp.replace("_label", "_input"))
                if v is not None:
                    junction = round(v / 1000.0, 1)
        except OSError:
            pass
    power_w = None
    for pp in sorted(glob.glob(f"{dev}/hwmon/hwmon*/power1_average")) + sorted(
        glob.glob(f"{dev}/hwmon/hwmon*/power1_input")
    ):
        v = _ri(pp)
        if v is not None and v > 0:
            power_w = round(v / 1_000_000.0, 2)
            break
    return {
        "vram_used_mib": round(used / 1048576.0, 2) if used is not None else None,
        "vram_free_mib": round((total - used) / 1048576.0, 2) if (used is not None and total is not None) else None,
        "junction_c": junction,
        "power_w": power_w,
    }


def post_chat_completion(payload: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
    wire = dict(payload)
    extra = wire.pop("extra_body", None)
    if isinstance(extra, dict):
        wire.update(extra)
    wire["stream"] = False
    body = json.dumps(wire).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local-test-only"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


SANDBOX_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file inside the isolated sandbox workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative file path."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Overwrite a UTF-8 text file inside the isolated sandbox workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "content": {"type": "string", "description": "Full file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute the sandbox Python test suite and return exit code + output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_file": {"type": "string", "description": "Relative test filename (default: test_suite.py)."}
                },
                "required": [],
            },
        },
    },
]


class ChainedAuditSandbox:
    """Isolated sandbox with a 21-hop dependency chain forcing >20 real tool steps before editing."""

    def __init__(self, n_hops: int = 21) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="baki_stageB3_sandbox_"))
        self.n_hops = n_hops
        self.expected_checksum = 0
        self._populate()

    def _populate(self) -> None:
        # Build a sequential hop chain (hop_01.txt -> hop_02.txt -> ... -> hop_21.txt)
        # Each hop uses a deterministic pseudo-random filename so the agent MUST follow the chain
        # one step at a time, guaranteeing >= 21 tool steps in a single debugging turn.
        names = [f"specs/hop_{i:02d}_{(i * 37 + 13) % 97:02d}.txt" for i in range(1, self.n_hops + 1)]
        weights = [(i * 11 + 5) % 19 + 1 for i in range(1, self.n_hops + 1)]
        self.expected_checksum = sum(weights)

        (self.root / "specs").mkdir(parents=True, exist_ok=True)
        for idx, (rel, w) in enumerate(zip(names, weights), 1):
            if idx < len(names):
                txt = (
                    f"SPEC HOP {idx}/{self.n_hops}\n"
                    f"WEIGHT={w}\n"
                    f"NEXT_FILE={names[idx]}\n"
                    f"Instruction: Call read_file on NEXT_FILE next. Do not edit pricing.py until hop {self.n_hops}.\n"
                )
            else:
                txt = (
                    f"SPEC HOP {idx}/{self.n_hops} (FINAL)\n"
                    f"WEIGHT={w}\n"
                    f"BUG_RULE: In pricing.py, set CALIBRATION_SUM = sum of all {self.n_hops} WEIGHT values "
                    f"and fix discount() so negative discounts raise ValueError and >= 100 caps at 100% (returns 0.0).\n"
                    f"Next: read pricing.py, fix it with write_file, and verify with run_tests.\n"
                )
            (self.root / rel).write_text(txt, encoding="utf-8")

        self.start_file = names[0]

        (self.root / "pricing.py").write_text(
            "CALIBRATION_SUM = 0  # BUG: must equal sum of all 21 hop weights\n\n"
            "def discount(price: float, pct: float) -> float:\n"
            "    # BUG: missing ValueError for pct < 0 and cap at 100%\n"
            "    return round(price * (1.0 - pct / 100.0), 2)\n",
            encoding="utf-8",
        )
        (self.root / "test_suite.py").write_text(
            "import pricing\n"
            f"assert pricing.CALIBRATION_SUM == {self.expected_checksum}, "
            f"f'Expected CALIBRATION_SUM={self.expected_checksum}, got {{pricing.CALIBRATION_SUM}}'\n"
            "assert pricing.discount(100.0, 25.0) == 75.0\n"
            "assert pricing.discount(100.0, 120.0) == 0.0\n"
            "try:\n"
            "    pricing.discount(100.0, -5.0)\n"
            "    raise AssertionError('Expected ValueError for negative pct')\n"
            "except ValueError:\n"
            "    pass\n"
            "print('STAGE_B3_TESTS_PASSED')\n",
            encoding="utf-8",
        )

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _safe_path(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if self.root.resolve() not in p.parents and p != self.root.resolve():
            raise ValueError(f"Path escapes sandbox: {rel}")
        return p

    def dispatch(self, name: str, args: dict[str, Any]) -> str:
        try:
            if name == "read_file":
                p = self._safe_path(str(args.get("path", "")))
                return p.read_text(encoding="utf-8") if p.exists() else f"ERROR: file not found: {args.get('path')}"
            if name == "write_file":
                p = self._safe_path(str(args.get("path", "")))
                content = str(args.get("content", ""))
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                return f"OK: wrote {len(content)} bytes to {args.get('path')}"
            if name == "run_tests":
                p = self._safe_path(str(args.get("test_file", "test_suite.py")))
                proc = subprocess.run([sys.executable, str(p)], cwd=str(self.root), capture_output=True, text=True, timeout=20)
                return f"EXIT_CODE={proc.returncode}\n{(proc.stdout + proc.stderr).strip()}"
            return f"ERROR: unknown tool {name}"
        except Exception as exc:
            return f"ERROR: {type(exc).__name__}: {exc}"


def evaluate_stage_b3_run(
    *,
    step_logs: list[dict[str, Any]],
    escalate_after: int,
    ut_ok: bool,
    tests_pass: bool,
    empty_final_replies: int,
    prefix_hit: float,
    min_free: float | None,
    ended_on_tool_call: bool,
) -> dict[str, Any]:
    pre_esc_ok = all(
        (s["effective_effort"] == "minimal" and "auto_escalate=" not in s["reason"])
        for s in step_logs if s["step"] < escalate_after
    )
    post_esc_steps = [s for s in step_logs if s["step"] >= escalate_after]
    post_esc_ok = bool(post_esc_steps) and all(
        (
            s["effective_effort"] == "high"
            and f"auto_escalate=minimal->high@step{s['step']}" in s["reason"]
            and s["effective_budget"] == 2048
            and s["effective_temp"] == 0.6
            and s["effective_top_p"] == 0.95
            and s["effective_max_tokens"] == 3584
        )
        for s in post_esc_steps
    )
    expected_marker = f"auto_escalate=minimal->high@step{escalate_after}"
    transition_step_hit = any(
        s["step"] == escalate_after and expected_marker in s["reason"]
        for s in step_logs
    )
    incomplete_response = bool(ended_on_tool_call)
    overall_pass = bool(
        ut_ok
        and pre_esc_ok
        and post_esc_ok
        and transition_step_hit
        and tests_pass
        and empty_final_replies == 0
        and (not incomplete_response)
        and prefix_hit >= 0.80
        and (min_free is not None and min_free >= 1900.0)
    )
    return {
        "overall_pass": overall_pass,
        "pre_escalation_minimal_ok": pre_esc_ok,
        "post_escalation_high_ok": post_esc_ok,
        "transition_at_configured_step": transition_step_hit,
        "incomplete_response": incomplete_response,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage B3 Live Hermes Auto-Escalation Smoke")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--escalate-after", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=35)
    args = ap.parse_args()

    # 1. Run 12/12 plugin unit tests first
    ut_proc = subprocess.run([sys.executable, str(UNIT_TEST_SCRIPT)], capture_output=True, text=True, timeout=30)
    ut_ok = ut_proc.returncode == 0
    print(f"[Unit Tests] rc={ut_proc.returncode} ok={ut_ok}", flush=True)
    if not ut_ok:
        print(ut_proc.stderr[-800:], flush=True)

    mod = load_plugin_module()
    settings = {
        "enabled": True,
        "minimal_budget_tokens": 2048,
        "medium_budget_tokens": 2048,
        "high_budget_tokens": 4096,
        "high_tool_budget_tokens": 2048,
        "answer_reserve_tokens": 1536,
        "guard_greedy_temperature": True,
        "reasoning_budget_message": mod.DEFAULT_BUDGET_MESSAGE,
        "coding_step_nudge_mode": "auto",
        "coding_step_budget": 40,
        "coding_step_nudge_after": 16,
        "coding_step_urgent_after": 26,
        "auto_escalate_coding_effort": True,
        "auto_escalate_after_step": args.escalate_after,
    }

    gpu_start = read_gpu_snap()
    ws = ChainedAuditSandbox(n_hops=21)
    step_logs: list[dict[str, Any]] = []
    sum_prompt_n = 0
    sum_cache_n = 0
    vram_free_vals: list[float] = []
    junction_vals: list[float] = []
    empty_final_replies = 0
    ended_on_tool_call = True
    tests_pass = False
    final_test_output = ""

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a precise Python debugging assistant with read_file, write_file, and run_tests tools. "
                "Follow specification chains strictly one file at a time, keep accurate running sums, fix pricing.py, "
                "and verify with run_tests before giving your final summary."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Start by calling `read_file` on `{ws.start_file}`. Follow each `NEXT_FILE` pointer through all 21 hops "
                "to accumulate the exact sum of all 21 `WEIGHT` integers and read the final `BUG_RULE`, then inspect and fix "
                "`pricing.py` using `write_file`, and confirm `run_tests` prints `STAGE_B3_TESTS_PASSED`."
            ),
        },
    ]

    try:
        for step in range(args.max_steps):
            req: dict[str, Any] = {
                "model": MODEL,
                "messages": messages,
                "tools": SANDBOX_TOOLS,
                "tool_choice": "auto",
                "reasoning_effort": "minimal",
                "temperature": 0.0,  # Intentionally greedy so step-20 escalation must also trigger temp=0->0.6!
                "max_tokens": 1024,
                "seed": 42 + step,
            }
            mw_res = mod.apply_inkling_budget_policy(
                req,
                model=MODEL,
                base_url=BASE_URL,
                api_mode="chat_completions",
                settings=settings,
            )
            eff_req = mw_res["request"] if mw_res else req
            reason = mw_res["reason"] if mw_res else ""

            t0 = time.monotonic()
            resp = post_chat_completion(eff_req)
            wall_s = round(time.monotonic() - t0, 3)
            gpu = read_gpu_snap()

            ch = (resp.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            ct = str(msg.get("content") or "")
            rc = str(msg.get("reasoning_content") or "")
            tcs = msg.get("tool_calls") or []
            tm = resp.get("timings") or {}
            pn = int(tm.get("prompt_n") or 0)
            cn = int(tm.get("cache_n") or 0)
            sum_prompt_n += pn
            sum_cache_n += cn
            if gpu.get("vram_free_mib") is not None:
                vram_free_vals.append(gpu["vram_free_mib"])
            if gpu.get("junction_c") is not None:
                junction_vals.append(gpu["junction_c"])

            extra_b = eff_req.get("extra_body") or {}
            entry = {
                "step": step,
                "reason": reason,
                "effective_effort": eff_req.get("reasoning_effort"),
                "effective_temp": eff_req.get("temperature"),
                "effective_top_p": eff_req.get("top_p"),
                "effective_max_tokens": eff_req.get("max_tokens"),
                "effective_budget": extra_b.get("reasoning_budget_tokens"),
                "n_tool_calls": len(tcs),
                "content_len": len(ct),
                "reasoning_len": len(rc),
                "prompt_n": pn,
                "cache_n": cn,
                "predicted_n": tm.get("predicted_n"),
                "tg_tok_s": round(float(tm.get("predicted_per_second") or 0.0), 2),
                "wall_s": wall_s,
                "gpu": gpu,
            }
            step_logs.append(entry)
            print(
                f"[B3 step={step:2d}] eff={entry['effective_effort']:7s} temp={entry['effective_temp']} "
                f"bud={entry['effective_budget']} pn={pn:4d} cn={cn:5d} tcs={len(tcs)} tg={entry['tg_tok_s']} | {reason}",
                flush=True,
            )

            asst_msg: dict[str, Any] = {"role": "assistant", "content": ct}
            if tcs:
                asst_msg["tool_calls"] = tcs
            messages.append(asst_msg)

            if not tcs:
                ended_on_tool_call = False
                if not ct.strip():
                    empty_final_replies += 1
                break

            for tc in tcs:
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    parsed = {}
                out = ws.dispatch(fn_name, parsed if isinstance(parsed, dict) else {})
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or f"call_{step}"),
                    "name": fn_name,
                    "content": out,
                })

        final_test_output = ws.dispatch("run_tests", {"test_file": "test_suite.py"})
        tests_pass = "EXIT_CODE=0" in final_test_output and "STAGE_B3_TESTS_PASSED" in final_test_output
    finally:
        ws.cleanup()

    gpu_end = read_gpu_snap()
    prefix_hit = round(sum_cache_n / max(1, sum_cache_n + sum_prompt_n), 4)
    min_free = min(vram_free_vals) if vram_free_vals else gpu_end.get("vram_free_mib")

    eval_res = evaluate_stage_b3_run(
        step_logs=step_logs,
        escalate_after=args.escalate_after,
        ut_ok=ut_ok,
        tests_pass=tests_pass,
        empty_final_replies=empty_final_replies,
        prefix_hit=prefix_hit,
        min_free=min_free,
        ended_on_tool_call=ended_on_tool_call,
    )
    overall_pass = eval_res["overall_pass"]

    summary = {
        "overall_pass": overall_pass,
        "unit_tests_12_pass": ut_ok,
        "escalate_after_step": args.escalate_after,
        "total_steps": len(step_logs),
        "pre_escalation_minimal_ok": eval_res["pre_escalation_minimal_ok"],
        "post_escalation_high_ok": eval_res["post_escalation_high_ok"],
        "transition_at_configured_step": eval_res["transition_at_configured_step"],
        "incomplete_response": eval_res["incomplete_response"],
        "tests_pass": tests_pass,
        "final_test_output": final_test_output,
        "empty_final_replies": empty_final_replies,
        "sum_prompt_n": sum_prompt_n,
        "sum_cache_n": sum_cache_n,
        "prefix_cache_hit_ratio": prefix_hit,
        "min_vram_free_mib": min_free,
        "peak_junction_c": max(junction_vals) if junction_vals else None,
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "steps": step_logs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== STAGE B3 AUTO-ESCALATION SMOKE SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "steps"}, indent=2), flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
