#!/usr/bin/env python3
"""Pure-Python unit tests for `baki-inkling-budget` v0.4.0 middleware."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from typing import Any

PLUGIN_DIR = Path(__file__).resolve().parent.parent / "plugins" / "baki-inkling-budget"


def _load_plugin_module():
    spec = importlib.util.spec_from_file_location("baki_inkling_budget_mod", PLUGIN_DIR / "__init__.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_plugin_module()


def _fn_tool(name: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Tool {name}",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def _make_tool_history(
    steps: int,
    *,
    tool_name: str = "read_file",
    edited_at_step: int | None = None,
    edit_tool: str = "edit_file",
) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a helpful engineer."},
        {"role": "user", "content": "Fix the bug."},
    ]
    for k in range(1, steps + 1):
        tname = edit_tool if (edited_at_step is not None and k == edited_at_step) else tool_name
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{k}",
                        "type": "function",
                        "function": {"name": tname, "arguments": "{}"},
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{k}",
                "name": tname,
                "content": f"result_{k}",
            }
        )
    return msgs


class _MockCtx:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self._cfg = dict(cfg)

    def get_config(self, key: str, default: Any = None) -> Any:
        return self._cfg.get(key, default)


class TestBakiInklingBudgetV030(unittest.TestCase):
    def _base_settings(self, **overrides: Any) -> dict[str, Any]:
        s = {
            "enabled": True,
            "minimal_budget_tokens": 2048,
            "medium_budget_tokens": 2048,
            "high_budget_tokens": 4096,
            "high_tool_budget_tokens": 2048,
            "answer_reserve_tokens": 1536,
            "guard_greedy_temperature": True,
            "reasoning_budget_message": MOD.DEFAULT_BUDGET_MESSAGE,
            "coding_step_nudge_mode": "auto",
            "coding_step_budget": 40,
            "coding_step_nudge_after": 16,
            "coding_step_urgent_after": 26,
            "auto_escalate_coding_effort": False,
            "auto_escalate_after_step": 20,
        }
        s.update(overrides)
        return s

    def test_auto_mode_coding_tool_detection(self) -> None:
        # Direct edit tools -> True
        for edit_name in ("edit_file", "write_file", "patch", "apply_diff", "str_replace_editor"):
            self.assertTrue(MOD._has_coding_tools([_fn_tool(edit_name)]), edit_name)
        # Shell + file inspect -> True
        self.assertTrue(MOD._has_coding_tools([_fn_tool("terminal"), _fn_tool("read_file")]))
        self.assertTrue(MOD._has_coding_tools([_fn_tool("run_shell"), _fn_tool("search_code")]))
        self.assertTrue(MOD._has_coding_tools([_fn_tool("bash"), _fn_tool("list_dir")]))
        # Shell alone without file inspect or edit -> False
        self.assertFalse(MOD._has_coding_tools([_fn_tool("terminal")]))
        # Non-coding tools -> False (including tricky names like write_email, edit_calendar_event)
        non_coding = [
            _fn_tool("web_search"),
            _fn_tool("web_extract"),
            _fn_tool("memory"),
            _fn_tool("todo_list"),
            _fn_tool("get_weather"),
            _fn_tool("write_email"),
            _fn_tool("edit_calendar_event"),
            _fn_tool("create_reminder"),
            _fn_tool("feishu_doc_read"),
        ]
        self.assertFalse(MOD._has_coding_tools(non_coding))
        self.assertFalse(MOD._has_coding_tools([]))
        self.assertFalse(MOD._has_coding_tools(None))

    def test_mode_off_never_nudges(self) -> None:
        msgs = _make_tool_history(20)
        req = {
            "model": "Inkling-2-Mini-GSQ-RCO-IQ3_S",
            "messages": msgs,
            "tools": [_fn_tool("read_file"), _fn_tool("edit_file")],
            "max_tokens": 1024,
        }
        res = MOD.apply_inkling_budget_policy(
            req,
            model="Inkling-2-Mini-GSQ-RCO-IQ3_S",
            base_url="http://127.0.0.1:8091/v1",
            api_mode="chat_completions",
            settings=self._base_settings(coding_step_nudge_mode="off"),
        )
        assert res is not None
        self.assertEqual(res["request"]["messages"][-1]["content"], "result_20")
        self.assertNotIn("coding_step=", res["reason"])

    def test_mode_on_nudges_any_tool_session_only_when_tools_present(self) -> None:
        msgs = _make_tool_history(16, tool_name="web_search")
        req_tools = {
            "model": "Inkling-2-Mini-GSQ-RCO-IQ3_S",
            "messages": msgs,
            "tools": [_fn_tool("web_search")],
            "max_tokens": 4096,
        }
        res = MOD.apply_inkling_budget_policy(
            req_tools,
            model="Inkling-2-Mini-GSQ-RCO-IQ3_S",
            base_url="http://127.0.0.1:8091/v1",
            settings=self._base_settings(coding_step_nudge_mode="on"),
        )
        assert res is not None
        self.assertIn("[Step 16/40 | remaining: 24]", res["request"]["messages"][-1]["content"])
        self.assertIn("coding_step=16/40,edit_nudge", res["reason"])

        # No tools attached -> no coding step nudge even in mode=on
        req_notools = {
            "model": "Inkling-2-Mini-GSQ-RCO-IQ3_S",
            "messages": msgs,
            "max_tokens": 4096,
        }
        res2 = MOD.apply_inkling_budget_policy(
            req_notools,
            model="Inkling-2-Mini-GSQ-RCO-IQ3_S",
            base_url="http://127.0.0.1:8091/v1",
            settings=self._base_settings(coding_step_nudge_mode="on"),
        )
        assert res2 is not None
        self.assertEqual(res2["request"]["messages"][-1]["content"], "result_16")
        self.assertNotIn("coding_step=", res2["reason"])

    def test_mode_auto_skips_non_coding_tools_and_chats(self) -> None:
        msgs = _make_tool_history(26, tool_name="web_search")
        req = {
            "model": "Inkling-2-Mini-GSQ-RCO-IQ3_S",
            "messages": msgs,
            "tools": [_fn_tool("web_search"), _fn_tool("write_email"), _fn_tool("memory")],
            "max_tokens": 4096,
        }
        res = MOD.apply_inkling_budget_policy(
            req,
            model="Inkling-2-Mini-GSQ-RCO-IQ3_S",
            base_url="http://127.0.0.1:8091/v1",
            settings=self._base_settings(coding_step_nudge_mode="auto"),
        )
        assert res is not None
        self.assertEqual(res["request"]["messages"][-1]["content"], "result_26")
        self.assertNotIn("coding_step=", res["reason"])

    def test_two_stage_nudge_progression_and_suppression(self) -> None:
        coding_tools = [_fn_tool("read_file"), _fn_tool("write_file"), _fn_tool("run_tests")]
        settings = self._base_settings(coding_step_nudge_mode="auto")

        # Step 10 unedited: footer only, no edit nudge
        res10 = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": _make_tool_history(10), "tools": coding_tools},
            settings=settings,
        )
        assert res10 is not None
        c10 = res10["request"]["messages"][-1]["content"]
        self.assertIn("[Step 10/40 | remaining: 30]", c10)
        self.assertNotIn("not edited", c10)
        self.assertNotIn("URGENT", c10)
        self.assertIn("coding_step=10/40", res10["reason"])
        self.assertNotIn("edit_nudge", res10["reason"])

        # Step 16 unedited: standard edit nudge
        res16 = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": _make_tool_history(16), "tools": coding_tools},
            settings=settings,
        )
        assert res16 is not None
        c16 = res16["request"]["messages"][-1]["content"]
        self.assertIn("[Step 16/40 | remaining: 24]", c16)
        self.assertIn("have not edited any file yet", c16)
        self.assertNotIn("URGENT:", c16)
        self.assertIn("coding_step=16/40,edit_nudge", res16["reason"])

        # Step 26 unedited: urgent edit nudge
        res26 = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": _make_tool_history(26), "tools": coding_tools},
            settings=settings,
        )
        assert res26 is not None
        c26 = res26["request"]["messages"][-1]["content"]
        self.assertIn("[Step 26/40 | remaining: 14]", c26)
        self.assertIn("URGENT: Only 14 steps remain", c26)
        self.assertIn("coding_step=26/40,urgent_edit_nudge", res26["reason"])

        # Step 40 (remaining=0): footer only, no nudge
        res40 = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": _make_tool_history(40), "tools": coding_tools},
            settings=settings,
        )
        assert res40 is not None
        c40 = res40["request"]["messages"][-1]["content"]
        self.assertIn("[Step 40/40 | remaining: 0]", c40)
        self.assertNotIn("URGENT:", c40)
        self.assertNotIn("not edited", c40)

        # Step 28 WITH prior edit at step 12: footer only, nudges suppressed
        res_ed = MOD.apply_inkling_budget_policy(
            {
                "model": "Inkling-2-Mini",
                "messages": _make_tool_history(28, edited_at_step=12, edit_tool="patch"),
                "tools": coding_tools,
            },
            settings=settings,
        )
        assert res_ed is not None
        ced = res_ed["request"]["messages"][-1]["content"]
        self.assertIn("[Step 28/40 | remaining: 12]", ced)
        self.assertNotIn("URGENT:", ced)
        self.assertNotIn("not edited", ced)
        self.assertNotIn("edit_nudge", res_ed["reason"])

        # Urgent disabled (urgent_after=0): falls back to standard edit nudge at step 26
        res_no_urg = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": _make_tool_history(26), "tools": coding_tools},
            settings=self._base_settings(coding_step_urgent_after=0),
        )
        assert res_no_urg is not None
        self.assertIn("coding_step=26/40,edit_nudge", res_no_urg["reason"])
        self.assertNotIn("URGENT:", res_no_urg["request"]["messages"][-1]["content"])

    def test_prefix_cache_immutability_and_idempotency(self) -> None:
        coding_tools = [_fn_tool("terminal"), _fn_tool("search_files")]
        settings = self._base_settings()

        # Verify strict cross-step AND cross-turn KV prefix invariance:
        # every consecutive call's messages must be a byte-exact prefix extension of the prior call!
        msgs_s1 = _make_tool_history(1)
        msgs_s2 = _make_tool_history(2)
        msgs_s17 = _make_tool_history(17)
        msgs_s18 = _make_tool_history(18)
        msgs_turn2 = copy.deepcopy(msgs_s18) + [
            {"role": "assistant", "content": "Turn 1 complete."},
            {"role": "user", "content": "Follow up turn 2."},
        ]
        orig_s18_snap = copy.deepcopy(msgs_s18)

        out1 = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": msgs_s1, "tools": coding_tools}, settings=settings
        )["request"]["messages"]
        out2 = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": msgs_s2, "tools": coding_tools}, settings=settings
        )["request"]["messages"]
        out17 = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": msgs_s17, "tools": coding_tools}, settings=settings
        )["request"]["messages"]
        out18 = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": msgs_s18, "tools": coding_tools}, settings=settings
        )["request"]["messages"]
        out_t2 = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": msgs_turn2, "tools": coding_tools}, settings=settings
        )["request"]["messages"]

        # Caller's original list & dicts must NOT be mutated in place
        self.assertEqual(msgs_s18, orig_s18_snap)
        # Non-tool messages remain untouched object references
        self.assertIs(out18[0], msgs_s18[0])
        self.assertIs(out18[1], msgs_s18[1])
        # Strict byte-exact KV prefix extension across every step and across user turns!
        self.assertEqual(out2[: len(out1)], out1)
        self.assertEqual(out17[: len(out2)], out2)
        self.assertEqual(out18[: len(out17)], out17)
        self.assertEqual(out_t2[: len(out18)], out18)
        self.assertTrue(out18[-1]["content"].startswith("result_18\n[Step 18/40 | remaining: 22]"))

        # Idempotency: calling again on already-nudged messages does not double-append
        res_again = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": out18, "tools": coding_tools}, settings=settings
        )
        assert res_again is not None
        self.assertEqual(res_again["request"]["messages"], out18)

    def test_multiturn_window_resets_after_new_user_turn(self) -> None:
        msgs = _make_tool_history(10, edited_at_step=3, edit_tool="write_file")
        msgs.append({"role": "assistant", "content": "Done with turn 1."})
        msgs.append({"role": "user", "content": "Now fix part 2."})
        for k in range(1, 17):
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": f"t2_{k}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                    ],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": f"t2_{k}", "name": "read_file", "content": f"t2_{k}"})

        res = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": msgs, "tools": [_fn_tool("write_file")]},
            settings=self._base_settings(),
        )
        assert res is not None
        self.assertIn("[Step 16/40 | remaining: 24]", res["request"]["messages"][-1]["content"])
        self.assertIn("coding_step=16/40,edit_nudge", res["reason"])

    def test_backward_compatibility_and_read_settings_precedence(self) -> None:
        # 1. Default (neither key set) -> auto, 40/16/26
        s_def = MOD._read_settings(_MockCtx({}))
        self.assertEqual(s_def["coding_step_nudge_mode"], "auto")
        self.assertEqual(s_def["coding_step_budget"], 40)
        self.assertEqual(s_def["coding_step_nudge_after"], 16)
        self.assertEqual(s_def["coding_step_urgent_after"], 26)

        # 2. Legacy v0.2.0 coding_step_nudge_enabled=True (mode unset) -> on
        s_leg_on = MOD._read_settings(_MockCtx({"coding_step_nudge_enabled": True}))
        self.assertEqual(s_leg_on["coding_step_nudge_mode"], "on")

        # 3. Legacy v0.2.0 coding_step_nudge_enabled=False (mode unset) -> off
        s_leg_off = MOD._read_settings(_MockCtx({"coding_step_nudge_enabled": False}))
        self.assertEqual(s_leg_off["coding_step_nudge_mode"], "off")

        # 4. Explicit coding_step_nudge_mode takes precedence over legacy flag
        s_ov1 = MOD._read_settings(
            _MockCtx({"coding_step_nudge_mode": "auto", "coding_step_nudge_enabled": False})
        )
        self.assertEqual(s_ov1["coding_step_nudge_mode"], "auto")
        s_ov2 = MOD._read_settings(
            _MockCtx({"coding_step_nudge_mode": "off", "coding_step_nudge_enabled": True})
        )
        self.assertEqual(s_ov2["coding_step_nudge_mode"], "off")

        # 5. Direct dict passed to apply_inkling_budget_policy (legacy caller without mode key)
        msgs = _make_tool_history(16, tool_name="web_search")
        req = {"model": "Inkling-2-Mini", "messages": msgs, "tools": [_fn_tool("web_search")]}
        res_on = MOD.apply_inkling_budget_policy(req, settings={"coding_step_nudge_enabled": True})
        assert res_on is not None
        self.assertIn("coding_step=16/40,edit_nudge", res_on["reason"])

        res_off = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": _make_tool_history(16), "tools": [_fn_tool("edit_file")]},
            settings={"coding_step_nudge_enabled": False},
        )
        assert res_off is not None
        self.assertNotIn("coding_step=", res_off["reason"])

    def test_core_budget_temp_and_route_guards(self) -> None:
        # Non-Inkling route untouched
        res_other = MOD.apply_inkling_budget_policy(
            {"model": "gpt-5", "messages": [{"role": "user", "content": "hi"}]},
            base_url="https://api.openai.com/v1",
            settings=self._base_settings(),
        )
        self.assertIsNone(res_other)

        # High effort greedy temp=0 lifted to 0.6/0.95 + max_tokens raised to 4096+1536=5632
        res_hi = MOD.apply_inkling_budget_policy(
            {
                "model": "Inkling-2-Mini",
                "messages": [{"role": "user", "content": "prove"}],
                "reasoning_effort": "high",
                "temperature": 0.0,
                "max_tokens": 1024,
            },
            settings=self._base_settings(),
        )
        assert res_hi is not None
        out = res_hi["request"]
        self.assertEqual(out["temperature"], 0.6)
        self.assertEqual(out["top_p"], 0.95)
        self.assertEqual(out["max_tokens"], 5632)
        self.assertEqual(out["extra_body"]["reasoning_budget_tokens"], 4096)

    def test_v040_shell_file_edit_detection_and_false_positive_guards(self) -> None:
        # True positives: clear in-place edits outside /tmp/
        positives = [
            "sed -i 's/foo/bar/g' sympy/core/expr.py",
            "sed -i'' -e 's/a/b/' django/db/models/query.py",
            "perl -pi -e 's/old/new/g' src/app.py",
            "git apply /tmp/fix.patch",
            "patch -p1 < /tmp/fix.diff",
            "echo 'x = 1' | tee pkg/config.py",
            "python -c \"open('sympy/simplify/simplify.py', 'w').write(src)\"",
            "python -c \"from pathlib import Path; Path('django/forms/fields.py').write_text(txt)\"",
            "cat << 'EOF' > src/fix.py\nprint(1)\nEOF",
            "echo '# note' >> pkg/mod.py",
        ]
        for cmd in positives:
            self.assertTrue(MOD._is_shell_file_edit_command(cmd), f"Expected edit=True for: {cmd}")

        # False-positive guards: read-only commands, fd redirects, /dev/null, and /tmp/ scratch scripts
        negatives = [
            "pytest tests/test_core.py -q",
            "python -m pytest sympy/core/tests/test_expr.py 2>&1 | tail -n 40",
            "git status --short",
            "git diff",
            "git log -n 5 --oneline",
            "grep -rn 'def solve' sympy/",
            "cat sympy/core/expr.py",
            "cat << 'EOF' > /tmp/repro.py\nimport sympy\nprint(sympy.Symbol('x'))\nEOF",
            "python -c \"open('/tmp/repro.py', 'w').write('print(1)')\"",
            "python -c \"from pathlib import Path; Path('/tmp/out.txt').write_text('ok')\"",
            "sed -i 's/a/b/' /tmp/repro.py",
            "git apply --check /tmp/fix.patch",
            "patch --dry-run -p1 < /tmp/fix.diff",
            "python -c \"print(5 > 3)\" >/dev/null 2>&1",
            "echo ok | tee /tmp/debug.log",
        ]
        for cmd in negatives:
            self.assertFalse(MOD._is_shell_file_edit_command(cmd), f"Expected edit=False for: {cmd}")

        # Malformed JSON arguments in shell tool call must never crash
        self.assertFalse(
            MOD._tool_call_edits_file(
                {"function": {"name": "run_shell", "arguments": "{malformed json"}}
            )
        )

    def test_v040_shell_edit_suppresses_nudge_with_strict_kv_prefix_invariance(self) -> None:
        coding_tools = [_fn_tool("run_shell"), _fn_tool("read_file"), _fn_tool("search_code")]
        settings = self._base_settings(coding_step_nudge_mode="auto")

        # Build a 20-step history where step 12 edits a repo file via run_shell (sed -i),
        # while step 5 only writes a scratch script to /tmp/repro.py.
        def build_steps(n_steps: int) -> list[dict[str, Any]]:
            msgs: list[dict[str, Any]] = [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "Fix sympy bug."},
            ]
            for k in range(1, n_steps + 1):
                if k == 5:
                    tname, args = "run_shell", json.dumps({"command": "cat << 'EOF' > /tmp/repro.py\nprint(1)\nEOF"})
                elif k == 12:
                    tname, args = "run_shell", json.dumps({"command": "sed -i 's/old/new/' sympy/core/expr.py"})
                else:
                    tname, args = "run_shell", json.dumps({"command": "pytest sympy/core/tests/test_expr.py 2>&1"})
                msgs.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": f"c_{k}", "type": "function", "function": {"name": tname, "arguments": args}}
                        ],
                    }
                )
                msgs.append({"role": "tool", "tool_call_id": f"c_{k}", "name": tname, "content": f"out_{k}"})
            return msgs

        # Confirm /tmp/ script alone does NOT suppress nudge at step 16
        msgs_tmp_only = build_steps(16)
        msgs_tmp_only[2 + (12 - 1) * 2]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {"command": "git diff"}
        )
        res_tmp = MOD.apply_inkling_budget_policy(
            {"model": "Inkling-2-Mini", "messages": msgs_tmp_only, "tools": coding_tools},
            settings=settings,
        )
        assert res_tmp is not None
        self.assertIn("coding_step=16/40,edit_nudge", res_tmp["reason"])

        # Confirm shell repo edit at step 12 DOES suppress nudge at step 16 & 20,
        # AND every step k -> k+1 is a 100% byte-exact prefix extension!
        prev_out = None
        for k in (5, 11, 12, 16, 20):
            out = MOD.apply_inkling_budget_policy(
                {"model": "Inkling-2-Mini", "messages": build_steps(k), "tools": coding_tools},
                settings=settings,
            )
            assert out is not None
            cur_msgs = out["request"]["messages"]
            if prev_out is not None:
                self.assertEqual(cur_msgs[: len(prev_out)], prev_out, f"Prefix invariance broke at step {k}")
            prev_out = cur_msgs
            if k >= 16:
                self.assertNotIn("edit_nudge", out["reason"])
                self.assertNotIn("not edited", cur_msgs[-1]["content"])

    def test_v040_opt_in_auto_escalate_coding_effort(self) -> None:
        coding_tools = [_fn_tool("read_file"), _fn_tool("edit_file"), _fn_tool("run_shell")]

        # 1. Default settings: auto_escalate_coding_effort is False
        default_s = MOD._read_settings(_MockCtx({}))
        self.assertFalse(default_s["auto_escalate_coding_effort"])
        self.assertEqual(default_s["auto_escalate_after_step"], 20)

        # Off by default -> step 22 minimal stays minimal (no escalation, temp=0 untouched)
        res_off = MOD.apply_inkling_budget_policy(
            {
                "model": "Inkling-2-Mini",
                "messages": _make_tool_history(22),
                "tools": coding_tools,
                "reasoning_effort": "minimal",
                "temperature": 0.0,
                "max_tokens": 1024,
            },
            settings=default_s,
        )
        assert res_off is not None
        self.assertEqual(res_off["request"]["reasoning_effort"], "minimal")
        self.assertEqual(res_off["request"]["temperature"], 0.0)
        self.assertNotIn("auto_escalate", res_off["reason"])

        # 2. Opt-in enabled: does NOT fire at step 19 (< 20)
        opt_in_s = self._base_settings(auto_escalate_coding_effort=True, auto_escalate_after_step=20)
        res_19 = MOD.apply_inkling_budget_policy(
            {
                "model": "Inkling-2-Mini",
                "messages": _make_tool_history(19),
                "tools": coding_tools,
                "reasoning_effort": "minimal",
                "temperature": 0.0,
                "max_tokens": 1024,
            },
            settings=opt_in_s,
        )
        assert res_19 is not None
        self.assertEqual(res_19["request"]["reasoning_effort"], "minimal")
        self.assertNotIn("auto_escalate", res_19["reason"])

        # 3. Opt-in enabled: fires at step 20 (>= 20) -> high, budget=2048, temp=0->0.6, max_tokens=3584
        res_20 = MOD.apply_inkling_budget_policy(
            {
                "model": "Inkling-2-Mini",
                "messages": _make_tool_history(20),
                "tools": coding_tools,
                "reasoning_effort": "minimal",
                "temperature": 0.0,
                "max_tokens": 1024,
            },
            settings=opt_in_s,
        )
        assert res_20 is not None
        req20 = res_20["request"]
        self.assertEqual(req20["reasoning_effort"], "high")
        self.assertEqual(req20["extra_body"]["reasoning_effort"], "high")
        self.assertEqual(req20["extra_body"]["reasoning_budget_tokens"], 2048)
        self.assertEqual(req20["temperature"], 0.6)
        self.assertEqual(req20["top_p"], 0.95)
        self.assertEqual(req20["max_tokens"], 3584)
        self.assertIn("auto_escalate=minimal->high@step20", res_20["reason"])

        # 4. Non-coding tools -> does NOT escalate even at step 25
        res_noncode = MOD.apply_inkling_budget_policy(
            {
                "model": "Inkling-2-Mini",
                "messages": _make_tool_history(25, tool_name="web_search"),
                "tools": [_fn_tool("web_search"), _fn_tool("memory")],
                "reasoning_effort": "minimal",
                "temperature": 0.0,
            },
            settings=opt_in_s,
        )
        assert res_noncode is not None
        self.assertEqual(res_noncode["request"]["reasoning_effort"], "minimal")
        self.assertNotIn("auto_escalate", res_noncode["reason"])

        # 5. New user turn resets step count -> does NOT escalate
        msgs_new_turn = _make_tool_history(25) + [
            {"role": "assistant", "content": "Done with turn 1."},
            {"role": "user", "content": "Now fix something small."},
        ]
        res_turn2 = MOD.apply_inkling_budget_policy(
            {
                "model": "Inkling-2-Mini",
                "messages": msgs_new_turn,
                "tools": coding_tools,
                "reasoning_effort": "minimal",
            },
            settings=opt_in_s,
        )
        assert res_turn2 is not None
        self.assertEqual(res_turn2["request"]["reasoning_effort"], "minimal")
        self.assertNotIn("auto_escalate", res_turn2["reason"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
