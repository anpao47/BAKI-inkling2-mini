#!/usr/bin/env python3
"""Offline CPU-only regression test suite for BAKI V21 audit P0/P1 findings.

Mocks private Hermes / prepare_swebench_sandboxes / abba_runner dependencies so
the suite runs deterministically in any clean Python 3.10+ environment without
GPU access, live servers, or host-local data.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
PLUGIN_INIT = REPO_ROOT / "plugins" / "baki-inkling-budget" / "__init__.py"


def _install_stub_deps() -> None:
    """Provide lightweight stubs if host-private Hermes / prep / abba modules are absent."""
    if "hermes_bootstrap" not in sys.modules:
        try:
            import hermes_bootstrap  # noqa: F401
        except Exception:
            sys.modules["hermes_bootstrap"] = types.ModuleType("hermes_bootstrap")

    if "hermes_cli.middleware" not in sys.modules:
        try:
            import hermes_cli.middleware  # noqa: F401
        except Exception:
            pkg = types.ModuleType("hermes_cli")
            mw = types.ModuleType("hermes_cli.middleware")
            mw.apply_llm_request_middleware = lambda payload, **kw: types.SimpleNamespace(payload=payload, trace=[])
            pkg.middleware = mw
            sys.modules["hermes_cli"] = pkg
            sys.modules["hermes_cli.middleware"] = mw

    if "prepare_swebench_sandboxes" not in sys.modules:
        try:
            sys.path.insert(0, "/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/scripts")
            import prepare_swebench_sandboxes  # noqa: F401
        except Exception:
            prep = types.ModuleType("prepare_swebench_sandboxes")
            prep.VENVS = Path(tempfile.gettempdir()) / "mock_venvs"
            prep.export_clean_sandbox = lambda rk, bc, dest: None
            prep.apply_patch_str = lambda sb, patch: (True, "ok")
            prep.extract_test_files_from_patch = lambda tp: []
            prep.parse_pytest_results = lambda out: {}
            prep.run_official_tests = lambda *a, **kw: {"resolved": False}
            sys.modules["prepare_swebench_sandboxes"] = prep

    if "abba_runner" not in sys.modules:
        try:
            sys.path.insert(0, "/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/bin")
            import abba_runner  # noqa: F401
        except Exception:
            ar = types.ModuleType("abba_runner")
            sys.modules["abba_runner"] = ar


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_install_stub_deps()
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_track2_swebench60 as t2  # noqa: E402
import run_track5_swebench80_n100 as t5  # noqa: E402
import run_track6_swebench80_plan2_v2 as t6  # noqa: E402
import run_track7_swebench80_v20 as t7  # noqa: E402
import run_track8_multirepo_v20 as t8  # noqa: E402
import run_track9_s5select_v4 as t9  # noqa: E402
import run_track9_pairwise_judge_1c as t9c  # noqa: E402
import run_track10_blind25_v21 as t10  # noqa: E402
import v10_bench_harness as v10  # noqa: E402
import run_stageB3_auto_escalate_smoke as b3  # noqa: E402

PLUGIN_MOD = _load_module("baki_inkling_budget_audit", PLUGIN_INIT)


def _init_temp_git_repo(root: Path, files: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=str(root), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(root), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(root), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(root), check=True)


class TestP02SandboxIsolationAndPatchCapture(unittest.TestCase):
    """P0.2: Private scratch, concurrent sentinel safety, descendant kill, complete patch round-trip."""

    def test_concurrent_sentinel_preserved_and_private_scratch(self) -> None:
        sentinel = Path("/tmp/baki_unrelated_sentinel_repro.py")
        sentinel.write_text("# unrelated sentinel\n", encoding="utf-8")
        orig_export = t2.prep.export_clean_sandbox
        try:
            def fake_export(_rk: str, _bc: str, dest: Path) -> None:
                _init_temp_git_repo(dest, {"pkg/mod.py": "def f():\n    return 1\n"})

            t2.prep.export_clean_sandbox = fake_export
            sb1 = t2.IsolatedRepoSandbox("django", "deadbeef", "task_a")
            sb2 = t2.IsolatedRepoSandbox("django", "deadbeef", "task_b")
            try:
                self.assertNotEqual(sb1.scratch_dir, sb2.scratch_dir)
                self.assertTrue(sb1.scratch_dir.is_dir())
                self.assertTrue(sb2.scratch_dir.is_dir())
                out1 = sb1.run_shell("echo 'print(1)' > \"$TMPDIR/repro.py\" && cat \"$TMPDIR/repro.py\"")
                out2 = sb2.run_shell("echo 'print(2)' > \"$TMPDIR/repro.py\" && cat \"$TMPDIR/repro.py\"")
                self.assertIn("print(1)", out1)
                self.assertIn("print(2)", out2)
                # Ensure repro capture reads private scratch and NEVER touches unrelated global /tmp sentinel
                reps1 = t5._capture_repro_scripts(sb1.root, 0.0, scratch_dir=sb1.scratch_dir)
                self.assertTrue(any("print(1)" in r["content"] for r in reps1))
                self.assertFalse(any("unrelated sentinel" in r["content"] for r in reps1))
            finally:
                sb1.cleanup()
                sb2.cleanup()
                t7._cleanup_all_v20_tmp_repros(since_ts=0.0)
            self.assertTrue(sentinel.exists(), "Global /tmp sentinel file must never be deleted by sandbox cleanup")
        finally:
            t2.prep.export_clean_sandbox = orig_export
            if sentinel.exists():
                sentinel.unlink()

    def test_timeout_kills_descendant_processes(self) -> None:
        orig_export = t2.prep.export_clean_sandbox
        pid_file = None
        try:
            def fake_export(_rk: str, _bc: str, dest: Path) -> None:
                _init_temp_git_repo(dest, {"a.py": "x = 1\n"})

            t2.prep.export_clean_sandbox = fake_export
            sb = t2.IsolatedRepoSandbox("django", "deadbeef", "task_timeout")
            try:
                pid_file = sb.scratch_dir / "child.pid"
                res = sb.run_shell(
                    f"python3 -c 'import time; time.sleep(60)' & echo $! > {pid_file}; wait",
                    timeout_s=1,
                )
                self.assertIn("timed out", res.lower())
                if pid_file.exists():
                    import time
                    cpid = int(pid_file.read_text().strip())
                    # Poll briefly (<=0.5s) for init/subreaper to reap the SIGKILLed grandchild
                    alive = True
                    for _ in range(25):
                        try:
                            os.kill(cpid, 0)
                            stat_p = Path(f"/proc/{cpid}/stat")
                            if stat_p.exists() and ") Z " in stat_p.read_text(errors="replace"):
                                alive = False
                                break
                        except ProcessLookupError:
                            alive = False
                            break
                        time.sleep(0.02)
                    if alive:
                        try:
                            os.kill(cpid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    self.assertFalse(alive, f"Descendant process {cpid} survived timeout")
            finally:
                sb.cleanup()
        finally:
            t2.prep.export_clean_sandbox = orig_export

    def test_extract_patch_captures_staged_unstaged_and_new_files_roundtrip(self) -> None:
        orig_export = t2.prep.export_clean_sandbox
        fresh = Path(tempfile.mkdtemp(prefix="baki_roundtrip_"))
        try:
            base_files = {
                "pkg/a.py": "VAL = 1\n",
                "pkg/b.py": "NAME = 'old'\n",
                "tests/test_pkg.py": "def test_ok():\n    assert True\n",
            }
            def fake_export(_rk: str, _bc: str, dest: Path) -> None:
                _init_temp_git_repo(dest, base_files)

            t2.prep.export_clean_sandbox = fake_export
            sb = t2.IsolatedRepoSandbox("django", "deadbeef", "task_patch")
            try:
                # 1. Staged modification to pkg/a.py
                (sb.root / "pkg/a.py").write_text("VAL = 2\n", encoding="utf-8")
                subprocess.run(["git", "add", "pkg/a.py"], cwd=str(sb.root), check=True)
                # 2. Unstaged modification to pkg/b.py
                (sb.root / "pkg/b.py").write_text("NAME = 'new'\n", encoding="utf-8")
                # 3. Newly created allowed source file pkg/c.py
                (sb.root / "pkg/c.py").write_text("EXTRA = 42\n", encoding="utf-8")

                patch = sb.extract_patch()
                self.assertIn("VAL = 2", patch)
                self.assertIn("NAME = 'new'", patch)
                self.assertIn("EXTRA = 42", patch)
                mods = sb.modified_tracked_files()
                self.assertEqual(set(mods), {"pkg/a.py", "pkg/b.py", "pkg/c.py"})

                # Round-trip apply into a clean checkout
                _init_temp_git_repo(fresh, base_files)
                p = subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", "-"],
                    input=patch,
                    cwd=str(fresh),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p.returncode, 0, f"git apply failed: {p.stderr}")
                self.assertEqual((fresh / "pkg/a.py").read_text(), "VAL = 2\n")
                self.assertEqual((fresh / "pkg/b.py").read_text(), "NAME = 'new'\n")
                self.assertEqual((fresh / "pkg/c.py").read_text(), "EXTRA = 42\n")
            finally:
                sb.cleanup()
        finally:
            t2.prep.export_clean_sandbox = orig_export
            shutil.rmtree(fresh, ignore_errors=True)


class TestP03SyncGpuGuard(unittest.TestCase):
    """P0.3: Fail-closed missing telemetry, VRAM reserve, PCI check, bounded cooldown."""

    def _make_fake_sysfs(
        self,
        *,
        vram_used_mib: int = 12000,
        vram_total_mib: int = 16304,
        junction_c: float | None = 65.0,
        mem_c: float | None = 70.0,
        power_w: float | None = 150.0,
        pci_slot: str = "0000:03:00.0",
    ) -> Path:
        root = Path(tempfile.mkdtemp(prefix="baki_fake_gpu_"))
        hw = root / "hwmon" / "hwmon0"
        hw.mkdir(parents=True)
        (root / "uevent").write_text(f"DRIVER=amdgpu\nPCI_SLOT_NAME={pci_slot}\n", encoding="utf-8")
        if vram_used_mib is not None:
            (root / "mem_info_vram_used").write_text(str(vram_used_mib * 1048576), encoding="utf-8")
        if vram_total_mib is not None:
            (root / "mem_info_vram_total").write_text(str(vram_total_mib * 1048576), encoding="utf-8")
        if junction_c is not None:
            (hw / "temp2_label").write_text("junction\n", encoding="utf-8")
            (hw / "temp2_input").write_text(str(int(junction_c * 1000)), encoding="utf-8")
        if mem_c is not None:
            (hw / "temp3_label").write_text("mem\n", encoding="utf-8")
            (hw / "temp3_input").write_text(str(int(mem_c * 1000)), encoding="utf-8")
        if power_w is not None:
            (hw / "power1_average").write_text(str(int(power_w * 1_000_000)), encoding="utf-8")
        return root

    def test_missing_telemetry_fails_closed(self) -> None:
        sysfs = self._make_fake_sysfs(junction_c=None, mem_c=None)
        try:
            g = t2.SyncGpuGuard(dev_path=str(sysfs), expected_pci_slot="0000:03:00.0")
            with self.assertRaises(RuntimeError):
                g.wait_if_hot()
        finally:
            shutil.rmtree(sysfs, ignore_errors=True)

    def test_wrong_pci_device_rejected(self) -> None:
        sysfs = self._make_fake_sysfs(pci_slot="0000:0e:00.0")
        try:
            g = t2.SyncGpuGuard(dev_path=str(sysfs), expected_pci_slot="0000:03:00.0")
            with self.assertRaises(RuntimeError):
                g.wait_if_hot()
        finally:
            shutil.rmtree(sysfs, ignore_errors=True)

    def test_low_vram_reserve_blocks_work(self) -> None:
        sysfs = self._make_fake_sysfs(vram_used_mib=15000, vram_total_mib=16304)  # 1304 MiB free < 1900 MiB
        try:
            g = t2.SyncGpuGuard(dev_path=str(sysfs), expected_pci_slot="0000:03:00.0", min_vram_free_mib=1900.0)
            with self.assertRaises(RuntimeError):
                g.wait_if_hot()
        finally:
            shutil.rmtree(sysfs, ignore_errors=True)

    def test_missing_sensor_during_cooldown_never_signals_recovery(self) -> None:
        sysfs = self._make_fake_sysfs(junction_c=91.0, mem_c=75.0)
        try:
            g = t2.SyncGpuGuard(
                dev_path=str(sysfs),
                expected_pci_slot="0000:03:00.0",
                junction_pause_c=89.0,
                poll_interval_s=0.01,
                max_cooldown_s=0.2,
            )
            orig_snap = g.snap
            calls = {"n": 0}

            def flaky_snap():
                calls["n"] += 1
                if calls["n"] == 1:
                    return orig_snap()
                # Sensor drops out during cooldown!
                return {"vram_free_mib": 4000.0, "junction_c": None, "mem_c": None, "power_w": None}

            g.snap = flaky_snap  # type: ignore[method-assign]
            with self.assertRaises(RuntimeError):
                g.wait_if_hot()
        finally:
            shutil.rmtree(sysfs, ignore_errors=True)


class TestP11OfflineReplayCache(unittest.TestCase):
    """P1.1: Offline replay must read diff_cache before disabling generation."""

    def test_offline_replay_uses_cached_diff_synth(self) -> None:
        patch_a = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        patch_b = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = 1\n+x = 3\n"
        import hashlib
        sha_a = hashlib.sha256(patch_a.encode()).hexdigest()[:16]
        sha_b = hashlib.sha256(patch_b.encode()).hexdigest()[:16]
        s1, s2 = sorted([sha_a, sha_b])
        pair_key = f"demo__1__{s1}__{s2}"

        orig_v2 = t6.select_best_candidate_zero_leakage_v2
        try:
            def fake_v2(task, candidates, extra_repros=None):
                if extra_repros:
                    # Cached differential test favors candidate B!
                    return {
                        "selected_arm": "arm_B",
                        "selected_patch_sha": sha_b,
                        "candidates": [
                            {"arm": "arm_B", "patch_sha": sha_b, "clean_nonempty": True, "score_tuple": [1, 2, 1]},
                            {"arm": "arm_A", "patch_sha": sha_a, "clean_nonempty": True, "score_tuple": [1, 2, 0]},
                        ],
                    }
                # Without differential test, A and B tie on primary tuple; A wins tie-break
                return {
                    "selected_arm": "arm_A",
                    "selected_patch_sha": sha_a,
                    "candidates": [
                        {"arm": "arm_A", "patch_sha": sha_a, "clean_nonempty": True, "score_tuple": [1, 2, 0]},
                        {"arm": "arm_B", "patch_sha": sha_b, "clean_nonempty": True, "score_tuple": [1, 2, 0]},
                    ],
                }

            t6.select_best_candidate_zero_leakage_v2 = fake_v2
            task = {"instance_id": "demo__1", "repo_key": "django", "base_commit": "abc"}
            cands = [
                {"arm": "arm_A", "model_patch": patch_a},
                {"arm": "arm_B", "model_patch": patch_b},
            ]
            cache = {
                pair_key: {
                    "instance_id": "demo__1",
                    "pair_key": pair_key,
                    "valid_base_fail": True,
                    "sha": "deadbeef12345678",
                    "content": "assert False\n",
                    "energy_j": 12.5,
                }
            }
            dec = t7.select_best_candidate_zero_leakage_v3(
                task,
                cands,
                diff_cache=cache,
                diff_cache_path=None,
                guard=None,
                enable_synth=False,
            )
            self.assertEqual(dec["selected_arm"], "arm_B")
            self.assertAlmostEqual(dec["diff_synth_energy_j"], 12.5)
            self.assertTrue(dec["diff_synth_valid"])
            self.assertTrue(dec["diff_synth_changed_winner"])

            # Cache miss with generation disabled must mark incomplete/cache_miss
            dec_miss = t7.select_best_candidate_zero_leakage_v3(
                task,
                cands,
                diff_cache={},
                diff_cache_path=None,
                guard=None,
                enable_synth=False,
            )
            self.assertTrue(dec_miss.get("diff_synth_cache_miss"))
        finally:
            t6.select_best_candidate_zero_leakage_v2 = orig_v2


class TestP12TestValidityAndMultiRepoDiscovery(unittest.TestCase):
    """P1.2: Skipped PASS_TO_PASS cannot count as PASS; multi-repo discovery; pytest version."""

    def test_skipped_p2p_not_counted_as_pass(self) -> None:
        res_map = {"test_a.py::test_fix": "PASS", "test_a.py::test_keep": "SKIP"}
        graded = t8.evaluate_pytest_outcomes(res_map, ["test_a.py::test_fix"], ["test_a.py::test_keep"], rc=0)
        self.assertFalse(graded["resolved"], "A skipped PASS_TO_PASS test must not count as a verified pass")
        self.assertEqual(graded["p2p_skipped"], 1)

    def test_discover_base_module_tests_supports_pytest_pylint_requests(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="baki_mr_disc_"))
        try:
            # pytest layout
            (td / "src/_pytest").mkdir(parents=True)
            (td / "testing").mkdir(parents=True)
            (td / "src/_pytest/capture.py").write_text("def cap(): pass\n")
            (td / "testing/test_capture.py").write_text("def test_cap(): pass\n")
            pt = t5.discover_base_module_tests(td, "pytest", ["src/_pytest/capture.py"], "+def cap():")
            self.assertIn("testing/test_capture.py", pt)

            # pylint layout
            td2 = Path(tempfile.mkdtemp(prefix="baki_pl_disc_"))
            try:
                (td2 / "pylint/checkers").mkdir(parents=True)
                (td2 / "tests/checkers/unittest_variables.py").parent.mkdir(parents=True)
                (td2 / "pylint/checkers/variables.py").write_text("class VariablesChecker: pass\n")
                (td2 / "tests/checkers/unittest_variables.py").write_text("def test_vars(): pass\n")
                pl = t5.discover_base_module_tests(td2, "pylint", ["pylint/checkers/variables.py"], "+class VariablesChecker:")
                self.assertIn("tests/checkers/unittest_variables.py", pl)
            finally:
                shutil.rmtree(td2, ignore_errors=True)

            # requests layout
            td3 = Path(tempfile.mkdtemp(prefix="baki_rq_disc_"))
            try:
                (td3 / "requests").mkdir(parents=True)
                (td3 / "tests").mkdir(parents=True)
                (td3 / "requests/models.py").write_text("class PreparedRequest: pass\n")
                (td3 / "tests/test_requests.py").write_text("from requests.models import PreparedRequest\n")
                rq = t5.discover_base_module_tests(td3, "requests", ["requests/models.py"], "+class PreparedRequest:")
                self.assertIn("tests/test_requests.py", rq)
            finally:
                shutil.rmtree(td3, ignore_errors=True)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_pytest_version_resolved_from_metadata_not_hardcoded(self) -> None:
        vstr, vtup = t8.resolve_pytest_version({"version": "6.3"})
        self.assertEqual(vstr, "6.3.0")
        self.assertEqual(vtup, (6, 3, 0))
        vstr2, vtup2 = t8.resolve_pytest_version({"version": "7.1.2"})
        self.assertEqual(vstr2, "7.1.2")
        self.assertEqual(vtup2, (7, 1, 2))


class TestP13AbbaHarness(unittest.TestCase):
    """P1.3: div_* metrics must not be shadowed by d*_ and promotion_pass must fail on token divergence."""

    def test_div_metrics_and_promotion_pass_separation(self) -> None:
        def make_arm(name: str, top_id: int) -> dict[str, Any]:
            probes = {
                pid: {"steps": [{"chosen_id": top_id, "top": [{"id": top_id, "token": f"t{top_id}", "logprob": -0.01}]}]}
                for pid, _ in v10.LOGIT_PROBES
            }
            return {
                "arm": name,
                "ok": True,
                "build_info": f"build-{name}",
                "fixed_depth_matrix": {
                    "d8k": {"pp_tok_s": 1000.0, "tg_tok_s": 120.0, "ms_per_tok": 8.33, "energy_j": 10.0}
                },
                "warm_agent_16k": {
                    "total_wall_s": 10.0,
                    "mean_append_ttft_ms": 200.0,
                    "mean_decode_tok_s": 100.0,
                    "total_energy_j": 50.0,
                },
                "diverse_fixed_decode": {
                    "aggregate_decode_tok_s": 90.0 if name.startswith("A") else 95.0,
                    "aggregate_ms_per_tok": 11.11 if name.startswith("A") else 10.52,
                    "j_per_tok": 1.2 if name.startswith("A") else 1.1,
                },
                "memory": {"min_free_vram_mib": 2000.0, "gtt_delta_mib": 10.0},
                "logit_probes": probes if name in ("A1", "B1") else None,
            }

        arms = [make_arm("A1", 10), make_arm("B1", 99), make_arm("B2", 99), make_arm("A2", 10)]
        summary = v10.summarize_v10_abba(arms, [8192])
        comp = summary["comparison"]
        self.assertIn("div_aggregate_decode_tok_s", comp)
        self.assertIn("div_aggregate_ms_per_tok", comp)
        self.assertIn("div_j_per_tok", comp)
        self.assertTrue(summary["all_arms_ok"])
        self.assertFalse(summary["promotion_pass"], "Divergent top-1 tokens must fail promotion_pass")


class TestP14StageB3Smoke(unittest.TestCase):
    """P1.4: Configured escalation threshold (12 and 20) and incomplete tool-call termination."""

    def test_configured_threshold_12_and_20(self) -> None:
        for thresh in (12, 20):
            logs = []
            for s in range(thresh + 3):
                if s < thresh:
                    logs.append({
                        "step": s, "effective_effort": "minimal", "reason": f"coding_step={s}/40",
                        "effective_budget": 2048, "effective_temp": 0.0, "effective_top_p": None,
                        "effective_max_tokens": 3584, "n_tool_calls": 1,
                    })
                else:
                    logs.append({
                        "step": s, "effective_effort": "high",
                        "reason": f"auto_escalate=minimal->high@step{s};effort=high",
                        "effective_budget": 2048, "effective_temp": 0.6, "effective_top_p": 0.95,
                        "effective_max_tokens": 3584, "n_tool_calls": 1 if s < thresh + 2 else 0,
                    })
            ev = b3.evaluate_stage_b3_run(
                step_logs=logs,
                escalate_after=thresh,
                ut_ok=True,
                tests_pass=True,
                empty_final_replies=0,
                prefix_hit=0.90,
                min_free=2000.0,
                ended_on_tool_call=False,
            )
            self.assertTrue(ev["overall_pass"], f"Expected pass for escalate_after={thresh}: {ev}")
            self.assertTrue(ev["transition_at_configured_step"])

            # Ending on a tool call must fail overall_pass as incomplete
            ev_inc = b3.evaluate_stage_b3_run(
                step_logs=logs,
                escalate_after=thresh,
                ut_ok=True,
                tests_pass=True,
                empty_final_replies=0,
                prefix_hit=0.90,
                min_free=2000.0,
                ended_on_tool_call=True,
            )
            self.assertFalse(ev_inc["overall_pass"])
            self.assertTrue(ev_inc["incomplete_response"])


class TestP15ReviewerMiddleware(unittest.TestCase):
    """P1.5: Exact host/port/model matching and 26-step read-only review with no edit nudge."""

    def test_similarly_named_model_and_port_prefix_rejected(self) -> None:
        settings = {
            "enabled": True,
            "coding_step_nudge_mode": "auto",
            "auto_escalate_coding_effort": False,
        }
        req = {"model": "other-coder-7b", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "high"}
        # Unrelated model on port 8091 must NOT match
        self.assertIsNone(
            PLUGIN_MOD.apply_inkling_budget_policy(
                req, model="other-coder-7b", base_url="http://127.0.0.1:8091/v1", api_mode="chat_completions", settings=settings
            )
        )
        # Port prefix collision 80910 must NOT match
        self.assertIsNone(
            PLUGIN_MOD.apply_inkling_budget_policy(
                req, model="local-model", base_url="http://127.0.0.1:80910/v1", api_mode="chat_completions", settings=settings
            )
        )
        # Lookalike model name on unrelated host must NOT match
        self.assertIsNone(
            PLUGIN_MOD.apply_inkling_budget_policy(
                req, model="not-inkling-clone", base_url="https://api.example.com/v1", api_mode="chat_completions", settings=settings
            )
        )
        # Exact approved model on approved local port MUST match
        res = PLUGIN_MOD.apply_inkling_budget_policy(
            req,
            model="Inkling-2-Mini-GSQ-RCO-IQ3_S",
            base_url="http://127.0.0.1:8091/v1",
            api_mode="chat_completions",
            settings=settings,
        )
        self.assertIsNotNone(res)

    def test_26_step_readonly_review_never_injects_edit_nudge(self) -> None:
        review_tools = [
            {"type": "function", "function": {"name": "read_file"}},
            {"type": "function", "function": {"name": "search_code"}},
            {"type": "function", "function": {"name": "view_diff"}},
        ]
        msgs: list[dict[str, Any]] = [{"role": "user", "content": "Review this patch carefully."}]
        for step in range(1, 27):
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"c{step}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
            })
            msgs.append({"role": "tool", "tool_call_id": f"c{step}", "content": "file snippet"})

        for mode in ("auto", "off"):
            settings = {
                "enabled": True,
                "coding_step_nudge_mode": mode,
                "auto_escalate_coding_effort": False,
                "coding_step_budget": 40,
                "coding_step_nudge_after": 16,
                "coding_step_urgent_after": 26,
            }
            req = {
                "model": "Inkling-2-Mini-GSQ-RCO-IQ3_S",
                "messages": msgs,
                "tools": review_tools,
                "reasoning_effort": "minimal",
            }
            out = PLUGIN_MOD.apply_inkling_budget_policy(
                req,
                model="Inkling-2-Mini-GSQ-RCO-IQ3_S",
                base_url="http://127.0.0.1:8091/v1",
                api_mode="chat_completions",
                settings=settings,
            )
            self.assertIsNotNone(out)
            last_tool_text = out["request"]["messages"][-1]["content"]
            self.assertNotIn("Apply your best minimal fix", last_tool_text)
            self.assertNotIn("have not edited any file", last_tool_text)


class TestP01RoutingGradingSeparationAndManifests(unittest.TestCase):
    """P0.1 + P1.2: Label-permutation invariance, single-vote tree dedup, manifest validation."""

    def test_label_permutation_invariance(self) -> None:
        orig_export = t2.prep.export_clean_sandbox
        orig_apply = t2.prep.apply_patch_str
        try:
            def fake_export(_rk: str, _bc: str, dest: Path) -> None:
                _init_temp_git_repo(dest, {"pkg/calc.py": "def add(a, b):\n    return a - b\n"})

            def fake_apply(sb: Path, patch_txt: str) -> tuple[bool, str]:
                p = subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", "-"],
                    input=patch_txt,
                    cwd=str(sb),
                    capture_output=True,
                    text=True,
                )
                return p.returncode == 0, p.stderr

            t2.prep.export_clean_sandbox = fake_export
            t2.prep.apply_patch_str = fake_apply

            patch_good = (
                "diff --git a/pkg/calc.py b/pkg/calc.py\n"
                "--- a/pkg/calc.py\n+++ b/pkg/calc.py\n"
                "@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n"
            )
            patch_bad = (
                "diff --git a/pkg/calc.py b/pkg/calc.py\n"
                "--- a/pkg/calc.py\n+++ b/pkg/calc.py\n"
                "@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a * b\n"
            )
            repro_script = "from pkg.calc import add\nassert add(2, 3) == 5\n"

            base_task = {
                "instance_id": "demo__calc-1",
                "repo": "demo/calc",
                "repo_key": "django",
                "version": "1.0",
                "base_commit": "deadbeef",
                "problem_statement": "add should sum numbers",
                "test_patch": "diff --git a/tests/t.py b/tests/t.py",
                "FAIL_TO_PASS": ["test_add"],
                "PASS_TO_PASS": ["test_other"],
                "patch": patch_good,
            }
            # Duplicate bad patches (2 arms) vs single good patch (1 arm) — dedup must give bad only 1 vote!
            cands_v1 = [
                {"arm": "bad1", "model_patch": patch_bad, "resolved": True, "grade": {"resolved": True}},
                {"arm": "bad2", "model_patch": patch_bad, "resolved": True, "grade": {"resolved": True}},
                {
                    "arm": "good1",
                    "model_patch": patch_good,
                    "resolved": False,
                    "grade": {"resolved": False},
                    "repro_scripts": [{"sha": "r1", "content": repro_script}],
                },
            ]
            # Invert/permute all hidden labels!
            task_v2 = dict(base_task, test_patch="CHANGED", FAIL_TO_PASS=["x"], PASS_TO_PASS=["y"], patch=patch_bad)
            cands_v2 = [
                {"arm": "bad1", "model_patch": patch_bad, "resolved": False, "grade": {"resolved": False}},
                {"arm": "bad2", "model_patch": patch_bad, "resolved": False, "grade": {"resolved": False}},
                {
                    "arm": "good1",
                    "model_patch": patch_good,
                    "resolved": True,
                    "grade": {"resolved": True},
                    "repro_scripts": [{"sha": "r1", "content": repro_script}],
                },
            ]

            # Point venv python to current sys.executable for pure offline execution
            fake_venv = Path(tempfile.mkdtemp(prefix="baki_fake_venv_"))
            orig_venvs = t2.prep.VENVS
            try:
                (fake_venv / "django" / "bin").mkdir(parents=True)
                os.symlink(sys.executable, fake_venv / "django" / "bin" / "python")
                t2.prep.VENVS = fake_venv

                dec1 = t9.select_track1a_cpu(base_task, cands_v1)
                dec2 = t9.select_track1a_cpu(task_v2, cands_v2)

                self.assertEqual(dec1, dec2, "Permuting hidden labels must leave every decision byte-identical")
                self.assertEqual(dec1["selected_arm"], "good1")
                self.assertEqual(dec1["unique_valid_patches"], 2)
                self.assertFalse(dec1["abstained"])
            finally:
                t2.prep.VENVS = orig_venvs
                shutil.rmtree(fake_venv, ignore_errors=True)
        finally:
            t2.prep.export_clean_sandbox = orig_export
            t2.prep.apply_patch_str = orig_apply

    def test_manifest_validation_rejects_duplicates_and_intersections(self) -> None:
        good = [
            {"instance_id": "a__1", "repo": "a/a", "repo_key": "django", "base_commit": "111", "split": "m50"},
            {"instance_id": "b__2", "repo": "b/b", "repo_key": "sympy", "base_commit": "222", "split": "holdout50"},
        ]
        t9.validate_manifest_tasks(good)
        # Duplicate ID
        with self.assertRaises(ValueError):
            t9.validate_manifest_tasks(good + [dict(good[0])])
        # Intersecting splits
        with self.assertRaises(ValueError):
            t9.validate_manifest_tasks(good, split_groups={"s1": {"a__1"}, "s2": {"a__1"}})
        # Incomplete entry
        with self.assertRaises(ValueError):
            t9.validate_manifest_tasks([{"instance_id": "c__3", "repo": "c/c", "repo_key": "django"}])


class TestComponent1CPairwiseJudge(unittest.TestCase):
    """Component 1C: Position-swap mapping, wins in either direction, ties, invalid answers, 3-way cycles."""

    def test_parse_and_swapped_reconciliation_all_cases(self) -> None:
        # Valid JSON extraction (raw and fenced)
        self.assertEqual(t9c.parse_judge_verdict('{"winner": "1", "reason": "cleaner"}')["winner"], "1")
        self.assertEqual(t9c.parse_judge_verdict('```json\n{"winner": "2", "reason": "handles edge"}\n```')["winner"], "2")
        self.assertEqual(t9c.parse_judge_verdict('{"winner": "tie", "reason": "same"}')["winner"], "tie")
        self.assertEqual(t9c.parse_judge_verdict("not json at all")["winner"], "invalid")
        self.assertEqual(t9c.parse_judge_verdict('{"winner": "3"}')["winner"], "invalid")

        # Consistent win for sha_a (Pass A="1", Pass B="2")
        r_a = t9c.reconcile_swapped_verdicts("shaA", "shaB", {"winner": "1"}, {"winner": "2"})
        self.assertEqual(r_a["winner_sha"], "shaA")
        self.assertEqual(r_a["outcome"], "consistent_win")

        # Consistent win for sha_b (Pass A="2", Pass B="1")
        r_b = t9c.reconcile_swapped_verdicts("shaA", "shaB", {"winner": "2"}, {"winner": "1"})
        self.assertEqual(r_b["winner_sha"], "shaB")
        self.assertEqual(r_b["outcome"], "consistent_win")

        # Position bias (both passes pick "1") -> disagreement / no winner
        r_bias = t9c.reconcile_swapped_verdicts("shaA", "shaB", {"winner": "1"}, {"winner": "1"})
        self.assertEqual(r_bias["winner_sha"], "")
        self.assertEqual(r_bias["outcome"], "position_disagreement")

        # Consistent tie
        r_tie = t9c.reconcile_swapped_verdicts("shaA", "shaB", {"winner": "tie"}, {"winner": "tie"})
        self.assertEqual(r_tie["winner_sha"], "")
        self.assertEqual(r_tie["outcome"], "consistent_tie")

        # Invalid output in either pass -> invalid_output / no winner
        r_inv = t9c.reconcile_swapped_verdicts("shaA", "shaB", {"winner": "1"}, {"winner": "invalid"})
        self.assertEqual(r_inv["winner_sha"], "")
        self.assertEqual(r_inv["outcome"], "invalid_output")

    def test_tournament_clear_winner_and_3way_cycle_fallback(self) -> None:
        # Clear winner: shaC beats both shaA and shaB
        t_clear = t9c.rank_top_tier_with_pairwise_tournament(
            ["shaA", "shaB", "shaC"],
            [
                {"sha_a": "shaA", "sha_b": "shaB", "winner_sha": "shaA"},
                {"sha_a": "shaA", "sha_b": "shaC", "winner_sha": "shaC"},
                {"sha_a": "shaB", "sha_b": "shaC", "winner_sha": "shaC"},
            ],
        )
        self.assertEqual(t_clear["selected_tree_sha"], "shaC")
        self.assertTrue(t_clear["changed_from_track1a"])
        self.assertFalse(t_clear["cycle_detected"])

        # 3-way cycle: A > B > C > A -> cycle_detected=True, falls back cleanly to Track 1A order (shaA)
        t_cyc = t9c.rank_top_tier_with_pairwise_tournament(
            ["shaA", "shaB", "shaC"],
            [
                {"sha_a": "shaA", "sha_b": "shaB", "winner_sha": "shaA"},
                {"sha_a": "shaB", "sha_b": "shaC", "winner_sha": "shaB"},
                {"sha_a": "shaA", "sha_b": "shaC", "winner_sha": "shaC"},
            ],
        )
        self.assertTrue(t_cyc["cycle_detected"])
        self.assertEqual(t_cyc["selected_tree_sha"], "shaA")
        self.assertFalse(t_cyc["changed_from_track1a"])

    def test_offline_cache_replay_and_miss_handling(self) -> None:
        task = {"instance_id": "demo__1", "repo": "demo/demo", "version": "1.0"}
        ckey = t9c.pair_cache_key("demo__1", "shaB", "shaA")
        cache = {
            ckey: {
                "cache_key": ckey,
                "instance_id": "demo__1",
                "sha_a": "shaA",
                "sha_b": "shaB",
                "winner_sha": "shaB",
                "outcome": "consistent_win",
                "consistent": True,
                "energy_j": 42.5,
                "wall_s": 1.2,
            }
        }
        hit = t9c.judge_pair_position_swapped(
            task, "shaB", "diffB", {}, "shaA", "diffA", {},
            cache=cache, cache_path=None, guard=None, enable_gpu=False,
        )
        self.assertTrue(hit["from_cache"])
        self.assertEqual(hit["winner_sha"], "shaB")
        self.assertAlmostEqual(hit["energy_j"], 42.5)

        miss = t9c.judge_pair_position_swapped(
            task, "shaA", "diffA", {}, "shaC", "diffC", {},
            cache=cache, cache_path=None, guard=None, enable_gpu=False,
        )
        self.assertTrue(miss["cache_miss"])
        self.assertEqual(miss["outcome"], "cache_miss_offline")


class TestBlind25ZeroLeakageRouter(unittest.TestCase):
    """Verify Pass-1 zero-leakage router accept/escalate rules and label-permutation invariance."""

    def test_router_accept_escalate_and_label_permutation_invariance(self) -> None:
        orig_export = t2.prep.export_clean_sandbox
        orig_apply = t2.prep.apply_patch_str
        orig_venvs = t2.prep.VENVS
        fake_venv = Path(tempfile.mkdtemp(prefix="baki_rt_venv_"))
        try:
            (fake_venv / "django" / "bin").mkdir(parents=True)
            os.symlink(sys.executable, fake_venv / "django" / "bin" / "python")
            t2.prep.VENVS = fake_venv

            def fake_export(_rk: str, _bc: str, dest: Path) -> None:
                _init_temp_git_repo(dest, {"pkg/mathx.py": "def mul(a, b):\n    return a + b\n"})

            def fake_apply(sb: Path, patch_txt: str) -> tuple[bool, str]:
                p = subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", "-"],
                    input=patch_txt,
                    cwd=str(sb),
                    capture_output=True,
                    text=True,
                )
                return p.returncode == 0, p.stderr

            t2.prep.export_clean_sandbox = fake_export
            t2.prep.apply_patch_str = fake_apply

            patch_fix = (
                "diff --git a/pkg/mathx.py b/pkg/mathx.py\n"
                "--- a/pkg/mathx.py\n+++ b/pkg/mathx.py\n"
                "@@ -1,2 +1,2 @@\n def mul(a, b):\n-    return a + b\n+    return a * b\n"
            )
            repro = "from pkg.mathx import mul\nassert mul(3, 4) == 12\n"
            task_a = {
                "instance_id": "demo__mul-1",
                "repo": "demo/mathx",
                "repo_key": "django",
                "version": "1.0",
                "base_commit": "deadbeef",
                "problem_statement": "mul must multiply",
                "test_patch": "SECRET_A",
                "FAIL_TO_PASS": ["test_mul"],
                "PASS_TO_PASS": ["test_other"],
                "patch": patch_fix,
            }
            task_b = dict(task_a, test_patch="SECRET_B", FAIL_TO_PASS=["x"], PASS_TO_PASS=["y"], patch="OTHER")

            # Clean verified Pass 1 -> accept_pass1 (invariant to hidden resolved=True vs False!)
            p1_a = {"model_patch": patch_fix, "hit_step_cap": False, "resolved": False, "repro_scripts": [{"sha": "r1", "content": repro}]}
            p1_b = {"model_patch": patch_fix, "hit_step_cap": False, "resolved": True, "repro_scripts": [{"sha": "r1", "content": repro}]}
            r_a = t10.route_pass1_zero_leakage(task_a, p1_a)
            r_b = t10.route_pass1_zero_leakage(task_b, p1_b)
            self.assertEqual(r_a, r_b)
            self.assertEqual(r_a["route"], "accept_pass1")
            self.assertFalse(r_a["escalate"])

            # Hit step cap -> must escalate even if repro passes
            r_cap = t10.route_pass1_zero_leakage(task_a, dict(p1_a, hit_step_cap=True))
            self.assertTrue(r_cap["escalate"])
            self.assertIn("hit_step_cap", r_cap["reasons"])

            # Zero verification (no repro and no base tests) -> must escalate
            r_nover = t10.route_pass1_zero_leakage(task_a, {"model_patch": patch_fix, "hit_step_cap": False, "repro_scripts": []})
            self.assertTrue(r_nover["escalate"])
            self.assertIn("zero_positive_verification", r_nover["reasons"])
        finally:
            t2.prep.export_clean_sandbox = orig_export
            t2.prep.apply_patch_str = orig_apply
            t2.prep.VENVS = orig_venvs
            shutil.rmtree(fake_venv, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
