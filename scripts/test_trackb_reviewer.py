#!/usr/bin/env python3
"""Offline unit tests for Track B blinded BAKI read-only reviewer harness."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_track11_blind_reviewer_v22 as rev  # noqa: E402


class TestTrackBReviewerSanitization(unittest.TestCase):
    def test_sanitize_strips_all_gold_and_grader_keys(self) -> None:
        raw_task = {
            "instance_id": "django__django-99999",
            "repo": "django/django",
            "repo_key": "django",
            "version": "4.2",
            "base_commit": "abc123",
            "problem_statement": "Fix bug X",
            "mirror_path": "/tmp/mirror",
            "venv_path": "/tmp/venv",
            "patch": "diff --git a/gold.py b/gold.py\n",
            "test_patch": "diff --git a/test_gold.py b/test_gold.py\n",
            "FAIL_TO_PASS": ["test_a"],
            "PASS_TO_PASS": ["test_b"],
            "resolved": True,
            "p0_resolved": False,
            "gold_patch": "secret",
        }
        clean = rev.sanitize_task_for_review(raw_task, "diff --git a/foo.py b/foo.py\n")
        for forbidden in rev.FORBIDDEN_LEAK_KEYS:
            self.assertNotIn(forbidden, clean)
        self.assertEqual(clean["instance_id"], "django__django-99999")
        self.assertEqual(len(clean["p0_sha256"]), 64)


class TestTrackBReadOnlyTools(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        (self.root / "pkg").mkdir()
        (self.root / "pkg" / "mod.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        self.clean_task = {
            "instance_id": "test__repo-1",
            "repo": "test/repo",
            "base_commit": "deadbeef",
            "problem_statement": "add should add",
            "p0_patch": "diff --git a/pkg/mod.py b/pkg/mod.py\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n",
            "p0_sha256": "0" * 64,
        }

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_mutating_tools_are_blocked(self) -> None:
        for bad_tool in ("edit_file", "write_file", "run_shell", "apply_patch", "bash", "terminal"):
            out = rev.execute_readonly_tool(
                bad_tool,
                {"path": "pkg/mod.py", "content": "hacked"},
                repo_root=self.root,
                p0_patch=self.clean_task["p0_patch"],
                clean_task=self.clean_task,
                allow_readonly_test=False,
            )
            self.assertIn("forbidden", out.lower())
        # Verify file on disk untouched
        self.assertEqual((self.root / "pkg" / "mod.py").read_text(encoding="utf-8"), "def add(a, b):\n    return a - b\n")

    def test_readonly_test_blocked_when_disabled(self) -> None:
        out = rev.execute_readonly_tool(
            "run_readonly_test",
            {"command": "pytest"},
            repo_root=self.root,
            p0_patch=self.clean_task["p0_patch"],
            clean_task=self.clean_task,
            allow_readonly_test=False,
        )
        self.assertIn("disabled", out.lower())

    def test_path_traversal_blocked(self) -> None:
        out = rev.execute_readonly_tool(
            "read_file",
            {"path": "../../etc/passwd"},
            repo_root=self.root,
            p0_patch=self.clean_task["p0_patch"],
            clean_task=self.clean_task,
        )
        self.assertIn("ERROR", out)

    def test_readonly_inspection_tools_work(self) -> None:
        ls_out = rev.execute_readonly_tool(
            "list_dir",
            {"path": "pkg"},
            repo_root=self.root,
            p0_patch=self.clean_task["p0_patch"],
            clean_task=self.clean_task,
        )
        self.assertIn("mod.py", ls_out)

        rf_out = rev.execute_readonly_tool(
            "read_file",
            {"path": "pkg/mod.py", "start_line": 1, "end_line": 5},
            repo_root=self.root,
            p0_patch=self.clean_task["p0_patch"],
            clean_task=self.clean_task,
        )
        self.assertIn("1: def add(a, b):", rf_out)

        vd_out = rev.execute_readonly_tool(
            "view_diff",
            {},
            repo_root=self.root,
            p0_patch=self.clean_task["p0_patch"],
            clean_task=self.clean_task,
        )
        self.assertIn("diff --git a/pkg/mod.py", vd_out)

        sc_out = rev.execute_readonly_tool(
            "search_code",
            {"pattern": "def add"},
            repo_root=self.root,
            p0_patch=self.clean_task["p0_patch"],
            clean_task=self.clean_task,
        )
        self.assertIn("pkg/mod.py", sc_out)


class TestTrackBMiddlewareEnforcement(unittest.TestCase):
    def test_rejects_unapproved_routes_and_protects_9119(self) -> None:
        payload = {"model": rev.APPROVED_REVIEWER_MODEL, "messages": [{"role": "user", "content": "hi"}]}
        for bad_url, bad_model in [
            ("http://127.0.0.1:9119/v1", rev.APPROVED_REVIEWER_MODEL),
            ("https://api.openai.com/v1", rev.APPROVED_REVIEWER_MODEL),
            ("", rev.APPROVED_REVIEWER_MODEL),
            ("http://127.0.0.1:8091/v1", "gpt-4o"),
        ]:
            with self.assertRaises(ValueError):
                rev.apply_reviewer_middleware(payload, base_url=bad_url, model=bad_model)

    def test_locks_off_coding_nudges_and_effort_escalation_over_25_steps(self) -> None:
        msgs: list[dict] = [{"role": "user", "content": "Review P0"}]
        for i in range(1, 28):
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
            })
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"line {i}"})

        payload = {
            "model": rev.APPROVED_REVIEWER_MODEL,
            "messages": msgs,
            "tools": rev.build_readonly_tool_schemas(allow_readonly_test=False),
            "temperature": 0.0,
            "max_tokens": 1024,
            "reasoning_effort": "medium",
        }
        # Even if caller attempts to re-enable coding nudges / auto-escalation, reviewer lock must win
        out = rev.apply_reviewer_middleware(
            payload,
            base_url=rev.APPROVED_REVIEWER_ENDPOINT,
            model=rev.APPROVED_REVIEWER_MODEL,
            settings={"coding_step_nudge_mode": "on", "auto_escalate_coding_effort": True},
        )
        # Reasoning budget applied, greedy temp lifted to 0.6, max_tokens headroom guaranteed
        self.assertEqual(out["extra_body"]["reasoning_budget_tokens"], 2048)
        self.assertEqual(out["temperature"], 0.6)
        self.assertGreaterEqual(out["max_tokens"], 2048 + 1536)
        # Effort was NOT escalated to high
        self.assertEqual(out["reasoning_effort"], "medium")
        # ZERO step footers or edit nudges injected into any message
        for m in out["messages"]:
            c = str(m.get("content") or "")
            self.assertNotIn("[Step ", c)
            self.assertNotIn("remaining:", c)
            self.assertNotIn("have not edited", c.lower())


class TestTrackBVerdictValidation(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        (self.root / "pkg").mkdir()
        (self.root / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
        self.p0 = "diff --git a/pkg/mod.py b/pkg/mod.py\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n"

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_valid_accept_fenced(self) -> None:
        raw = 'Here is my verdict:\n```json\n{"verdict": "ACCEPT", "confidence": "high", "summary": "Fixes edge case cleanly."}\n```'
        res = rev.parse_and_validate_verdict(raw, repo_root=self.root, p0_patch=self.p0)
        self.assertEqual(res["verdict"], "ACCEPT")
        self.assertEqual(res["confidence"], "high")
        self.assertFalse(res["downgraded_from_defect"])
        self.assertTrue(res["citation_valid"])

    def test_valid_defect_with_existing_file(self) -> None:
        raw = json.dumps({
            "verdict": "DEFECT",
            "findings": [{
                "file": "pkg/mod.py",
                "lines": "1-2",
                "failure_condition": "Returns wrong sign when b < 0",
                "repro_or_test": "assert add(1, 2) == 3",
            }],
        })
        res = rev.parse_and_validate_verdict(raw, repo_root=self.root, p0_patch=self.p0)
        self.assertEqual(res["verdict"], "DEFECT")
        self.assertFalse(res["downgraded_from_defect"])
        self.assertTrue(res["citation_valid"])
        self.assertEqual(len(res["findings"]), 1)

    def test_defect_missing_required_field_auto_downgraded(self) -> None:
        raw = json.dumps({
            "verdict": "DEFECT",
            "findings": [{
                "file": "pkg/mod.py",
                "lines": "1",
                "failure_condition": "Broken",
                # Missing repro_or_test!
            }],
        })
        res = rev.parse_and_validate_verdict(raw, repo_root=self.root, p0_patch=self.p0)
        self.assertEqual(res["verdict"], "ABSTAIN")
        self.assertEqual(res["raw_verdict"], "DEFECT")
        self.assertTrue(res["downgraded_from_defect"])
        self.assertFalse(res["citation_valid"])

    def test_defect_citing_nonexistent_file_auto_downgraded(self) -> None:
        raw = json.dumps({
            "verdict": "DEFECT",
            "findings": [{
                "file": "pkg/ghost_file.py",
                "lines": "10",
                "failure_condition": "Hallucinated file",
                "repro_or_test": "pytest",
            }],
        })
        res = rev.parse_and_validate_verdict(raw, repo_root=self.root, p0_patch=self.p0)
        self.assertEqual(res["verdict"], "ABSTAIN")
        self.assertTrue(res["downgraded_from_defect"])
        self.assertFalse(res["citation_valid"])

    def test_malformed_text_becomes_abstain(self) -> None:
        res = rev.parse_and_validate_verdict("I think this patch looks okay maybe.", repo_root=self.root, p0_patch=self.p0)
        self.assertEqual(res["verdict"], "ABSTAIN")
        self.assertIsNone(res["raw_verdict"])

    def test_execution_backed_defect_gate_downgrades_unverified_and_test_only_citations(self) -> None:
        (self.root / "pkg" / "tests").mkdir()
        (self.root / "pkg" / "tests" / "test_mod.py").write_text("def test_x(): assert True\n", encoding="utf-8")

        # 1. Citing only an unmodified test file is downgraded under require_non_test_source_file
        raw_test_cite = json.dumps({
            "verdict": "DEFECT",
            "findings": [{
                "file": "pkg/tests/test_mod.py",
                "lines": "1",
                "failure_condition": "Old test fails on P0",
                "repro_or_test": "pytest pkg/tests/test_mod.py",
            }],
        })
        res_t = rev.parse_and_validate_verdict(
            raw_test_cite,
            repo_root=self.root,
            p0_patch=self.p0,
            require_repro_failure=True,
            require_non_test_source_file=True,
            test_executions=[rev.classify_readonly_test_outcome("pytest pkg/tests/test_mod.py", 1, "FAILED", False)],
        )
        self.assertEqual(res_t["verdict"], "ABSTAIN")
        self.assertTrue(res_t["downgraded_from_defect"])
        self.assertEqual(res_t["reason"], "defect_cited_unmodified_test_file_only")

        # 2. Valid source file citation with NO failing readonly test is downgraded
        raw_src = json.dumps({
            "verdict": "DEFECT",
            "findings": [{
                "file": "pkg/mod.py",
                "lines": "1-2",
                "failure_condition": "Wrong sign",
                "repro_or_test": 'python -c "assert False"',
            }],
        })
        res_no_fail = rev.parse_and_validate_verdict(
            raw_src,
            repo_root=self.root,
            p0_patch=self.p0,
            require_repro_failure=True,
            require_non_test_source_file=True,
            test_executions=[rev.classify_readonly_test_outcome('python -c "print(1)"', 0, "1", False)],
        )
        self.assertEqual(res_no_fail["verdict"], "ABSTAIN")
        self.assertTrue(res_no_fail["downgraded_from_defect"])
        self.assertFalse(res_no_fail["repro_verified"])

        # 3. SyntaxError in inline reviewer script or rc=127 does NOT count as a valid P0 repro failure
        bad_execs = [
            rev.classify_readonly_test_outcome('python -c "def ("', 1, 'File "<string>", line 1\nSyntaxError: invalid syntax', False),
            rev.classify_readonly_test_outcome("nonexistent_bin", 127, "command not found", False),
        ]
        self.assertTrue(all(not e["valid_repro_failure"] for e in bad_execs))
        res_bad = rev.parse_and_validate_verdict(
            raw_src,
            repo_root=self.root,
            p0_patch=self.p0,
            require_repro_failure=True,
            require_non_test_source_file=True,
            test_executions=bad_execs,
        )
        self.assertEqual(res_bad["verdict"], "ABSTAIN")
        self.assertTrue(res_bad["downgraded_from_defect"])

        # 4. Under require_custom_repro=True, existing pytest suite failure alone is downgraded,
        #    while an inline python -c AssertionError failure PASSES the gate!
        suite_fail = rev.classify_readonly_test_outcome("python -m pytest pkg/tests/test_mod.py", 1, "1 failed", False)
        self.assertTrue(suite_fail["valid_repro_failure"])
        self.assertTrue(suite_fail["is_existing_suite"])
        res_suite_only = rev.parse_and_validate_verdict(
            raw_src,
            repo_root=self.root,
            p0_patch=self.p0,
            require_repro_failure=True,
            require_custom_repro=True,
            require_non_test_source_file=True,
            test_executions=[suite_fail],
        )
        self.assertEqual(res_suite_only["verdict"], "ABSTAIN")
        self.assertTrue(res_suite_only["downgraded_from_defect"])
        self.assertEqual(res_suite_only["reason"], "defect_not_backed_by_failing_custom_repro")

        custom_fail = rev.classify_readonly_test_outcome('python -c "assert 1 == 2"', 1, "AssertionError", False)
        self.assertTrue(custom_fail["valid_repro_failure"])
        self.assertFalse(custom_fail["is_existing_suite"])
        res_ok = rev.parse_and_validate_verdict(
            raw_src,
            repo_root=self.root,
            p0_patch=self.p0,
            require_repro_failure=True,
            require_custom_repro=True,
            require_non_test_source_file=True,
            test_executions=[custom_fail],
        )
        self.assertEqual(res_ok["verdict"], "DEFECT")
        self.assertFalse(res_ok["downgraded_from_defect"])
        self.assertTrue(res_ok["repro_verified"])

    def test_adversarial_test_first_caps_untested_high_confidence_accept(self) -> None:
        raw_acc = json.dumps({"verdict": "ACCEPT", "confidence": "high", "summary": "Looks good."})
        res_untested = rev.parse_and_validate_verdict(
            raw_acc,
            repo_root=self.root,
            p0_patch=self.p0,
            adversarial_test_first=True,
            test_executions=[],
        )
        self.assertEqual(res_untested["verdict"], "ACCEPT")
        self.assertEqual(res_untested["confidence"], "medium")

        res_tested = rev.parse_and_validate_verdict(
            raw_acc,
            repo_root=self.root,
            p0_patch=self.p0,
            adversarial_test_first=True,
            test_executions=[rev.classify_readonly_test_outcome('python -c "assert True"', 0, "", False)],
        )
        self.assertEqual(res_tested["verdict"], "ACCEPT")
        self.assertEqual(res_tested["confidence"], "high")


class TestTrackBScorecardAndGate(unittest.TestCase):
    def _rec(
        self,
        iid: str,
        p0_ok: bool,
        pf_ok: bool,
        verdict: str,
        *,
        conf: str = "medium",
        wall_s: float = 10.0,
        energy_j: float = 1000.0,
        nudge: bool = False,
    ) -> dict:
        return {
            "instance_id": iid,
            "p0_resolved": p0_ok,
            "pfinal_resolved": pf_ok,
            "verdict": verdict,
            "confidence": conf,
            "downgraded_from_defect": False,
            "citation_valid": True,
            "wall_s": wall_s,
            "energy_j": energy_j,
            "nudge_detected": nudge,
            "readonly_violations_blocked": 0,
        }

    def test_promote_when_net_positive_zero_regressions_and_guard_ok(self) -> None:
        recs = [
            self._rec("t1", True, True, "ACCEPT", conf="high", wall_s=8.0, energy_j=800.0),
            self._rec("t2", True, True, "ABSTAIN", wall_s=12.0, energy_j=1200.0),
            self._rec("t3", False, True, "DEFECT", wall_s=20.0, energy_j=2000.0),
            self._rec("t4", False, True, "DEFECT", wall_s=15.0, energy_j=1500.0),
            self._rec("t5", False, False, "ACCEPT", conf="high", wall_s=9.0, energy_j=900.0),
        ]
        sc = rev.compute_trackb_scorecard(
            recs,
            gpu_guard_summary={"min_vram_free_mib": 2400.0, "peak_junction_c": 75.0},
        )
        self.assertEqual(sc["verdict"], "PROMOTE_DISIRI_PLUS_BAKI_REVIEWER")
        self.assertEqual(sc["paired_outcomes"]["net_verified_repairs"], 2)
        self.assertEqual(sc["paired_outcomes"]["regressed"], 0)
        self.assertEqual(sc["reviewer_precision_and_safety"]["false_alarms_on_clean_p0"], 0)
        self.assertEqual(sc["reviewer_precision_and_safety"]["severe_misses_high_conf_accept_on_fail"], 1)
        self.assertEqual(sc["latency_and_energy"]["incremental_j_per_net_repair"], 3200.0)

    def test_reject_on_any_regression_or_budget_violation_or_nudge(self) -> None:
        base_recs = [
            self._rec("t1", True, False, "DEFECT"),  # regression!
            self._rec("t2", False, True, "DEFECT"),
            self._rec("t3", False, True, "DEFECT"),
        ]
        sc_reg = rev.compute_trackb_scorecard(
            base_recs,
            gpu_guard_summary={"min_vram_free_mib": 2500.0, "peak_junction_c": 70.0},
        )
        self.assertEqual(sc_reg["verdict"], "KEEP_DISIRI_ONLY_CONTROL")
        self.assertFalse(sc_reg["gate_checks"]["zero_regressions"])

        good_recs = [self._rec("t1", False, True, "DEFECT")]
        sc_vram = rev.compute_trackb_scorecard(
            good_recs,
            gpu_guard_summary={"min_vram_free_mib": 1800.0, "peak_junction_c": 70.0},
        )
        self.assertEqual(sc_vram["verdict"], "KEEP_DISIRI_ONLY_CONTROL")
        self.assertFalse(sc_vram["gate_checks"]["gpu_budgets_ok"])

        sc_nudge = rev.compute_trackb_scorecard(
            [self._rec("t1", False, True, "DEFECT", nudge=True)],
            gpu_guard_summary={"min_vram_free_mib": 2500.0, "peak_junction_c": 70.0},
        )
        self.assertEqual(sc_nudge["verdict"], "KEEP_DISIRI_ONLY_CONTROL")
        self.assertFalse(sc_nudge["gate_checks"]["zero_edit_nudges"])


if __name__ == "__main__":
    unittest.main()
