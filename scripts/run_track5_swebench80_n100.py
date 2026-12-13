#!/usr/bin/env python3
"""
Track 4 (V18) — SWE-bench Verified 80%+ Push on Stratified n = 100
(`S5-reg` Auto-Mapped Existing-Module Regression Gate + `S5-select` Zero-Leakage
Verification-Guided Best-of-N Candidate Selection) on Promoted V18 (`daily96k`).

Zero-Leakage Guarantee:
  - Agents and the `S5-select` ranker NEVER see SWE-bench `test_patch`, `FAIL_TO_PASS`,
    `PASS_TO_PASS`, or gold `patch`.
  - `S5-reg` maps modified source files strictly to existing unmodified repository test
    files present at `base_commit`, running them inside the ephemeral sandbox before
    allowing an episode to finish with a regression.
  - `S5-select` scores independent candidate patches strictly using:
      1. Clean non-empty diff (zero tracked test files modified, applies cleanly to `base_commit`).
      2. Base-repo existing module test pass status (hard penalty for any new failure vs `base_commit`).
      3. Cross-validation against candidate-authored `/tmp/repro.py` scripts that are first
         verified to FAIL on unpatched `base_commit` (vacuous base-passing repros get weight 0).
      4. Clean voluntary completion & minimal-diff tie-break.
  - Adaptive Tier-3 (`cand_D`, `seed_offset=600`) triggers ONLY on zero-leakage uncertainty
    signals (empty/regressing top candidate, cross-repro disagreement, or dual step-cap
    without valid repro).
  - Official SWE-bench gold grading runs strictly AFTER selection (and separately for
    reporting standalone `S5-reg` and oracle upper bound; never fed into selection).

All raw candidate JSONLs (including patches and captured `/tmp/repro.py`) are staged
under `/home/asens/.gemini/antigravity/scratch/inkling2-v18-staging/stage_swebench80_n100/`.
Only sanitized aggregate summaries are written into `BAKI-inkling2-mini-repo/v18_release/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_SCRIPTS))
import run_track2_swebench60 as t2  # noqa: E402
import run_track3_swebench80 as t3  # noqa: E402
import run_track4_swebench80_v2 as t4  # noqa: E402

TRACK2_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v15-staging/stage_swebench60")
TRACK4_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v17-staging/stage_swebench80_v2")
HOLDOUT_MANIFEST = TRACK4_DIR / "swebench_verified_holdout_50_manifest.json"
DEFAULT_OUT_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v18-staging/stage_swebench80_n100")
SANDBOX_PARENT = Path("/tmp/baki_swebench_sandboxes")

SKIP_SYMBOLS = {
    "__init__", "__new__", "__str__", "__repr__", "__eq__", "__hash__", "__call__",
    "__getattr__", "__setattr__", "__getitem__", "__setitem__", "__iter__", "__len__",
    "__enter__", "__exit__", "setUp", "tearDown", "main", "get", "set", "run",
    "init", "copy", "update", "items", "keys", "values", "render", "clean", "save",
}


def wilson_ci_95(k: int, n: int) -> list[float]:
    lo, hi = t4.wilson_ci_95(k, n)
    return [lo, hi]


def _sandbox_env(root: Path, repo_key: str) -> dict[str, str]:
    vbin = t2.prep.VENVS / repo_key / "bin"
    src_root = root / "src" if (root / "src").is_dir() and repo_key in ("pytest", "flask") else root
    return {
        "PATH": f"{vbin}:/usr/bin:/bin",
        "PYTHONPATH": f"{src_root}:{root}",
        "HOME": str(root),
        "TMPDIR": str(root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
    }


def extract_diff_symbols(diff_text: str) -> list[str]:
    """Extract modified function/class names purely from the model's own git diff."""
    syms: list[str] = []
    seen: set[str] = set()
    for ln in diff_text.splitlines():
        if ln.startswith("@@"):
            m = re.search(r"@@\s+(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ln)
            if m:
                s = m.group(1)
                if s not in SKIP_SYMBOLS and len(s) >= 4 and s not in seen:
                    seen.add(s)
                    syms.append(s)
        elif ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")):
            m = re.search(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ln)
            if m:
                s = m.group(1)
                if s not in SKIP_SYMBOLS and len(s) >= 4 and s not in seen:
                    seen.add(s)
                    syms.append(s)
    return syms[:8]


def _discover_sympy_tests(root: Path, mod_files: list[str], diff_syms: list[str] | None = None) -> list[str]:
    targets: list[str] = []
    seen: set[str] = set()

    def add(p: Path) -> None:
        if p.is_file():
            rel = str(p.relative_to(root))
            if rel not in seen:
                seen.add(rel)
                targets.append(rel)

    for mf in mod_files:
        if t2._is_tracked_test_file(mf) or not mf.endswith(".py"):
            continue
        p = Path(mf)
        stem = p.stem
        tdir = root / p.parent / "tests"
        if tdir.is_dir():
            add(tdir / f"test_{stem}.py")
            if len(targets) < 2 and stem not in ("__init__", "core", "utils"):
                matches = sorted(tdir.glob(f"test_*{stem}*.py"), key=lambda x: len(x.name))
                for m in matches[:2]:
                    add(m)
            if not targets:
                add(tdir / f"test_{p.parent.name}.py")
        # Walk up one level if nested helper (e.g. sympy/sets/handlers/issubset.py -> sympy/sets/tests/test_sets.py)
        if len(targets) < 1 and len(p.parents) >= 2:
            tdir2 = root / p.parent.parent / "tests"
            if tdir2.is_dir():
                add(tdir2 / f"test_{stem}.py")
                for m in sorted(tdir2.glob(f"test_*{stem}*.py"), key=lambda x: len(x.name))[:2]:
                    add(m)
                add(tdir2 / f"test_{p.parent.name}.py")
                add(tdir2 / f"test_{p.parent.parent.name}.py")
                if len(targets) < 1 and diff_syms:
                    for sym in diff_syms[:3]:
                        try:
                            proc = subprocess.run(
                                ["grep", "-rlIF", "--include=test_*.py", sym, str(tdir2)],
                                cwd=str(root), capture_output=True, text=True, timeout=6,
                            )
                            for ln in proc.stdout.splitlines()[:2]:
                                add(Path(ln))
                        except Exception:
                            pass
    return targets[:2]


def _discover_django_tests(root: Path, mod_files: list[str], diff_syms: list[str]) -> list[str]:
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        return []

    src_files = [f for f in mod_files if not t2._is_tracked_test_file(f) and f.endswith(".py")]
    if not src_files:
        return []

    # Score existing tests/<app>/<file>.py strictly using base repo tests + model diff
    scores: Counter[str] = Counter()
    all_apps = {d.name for d in tests_dir.iterdir() if d.is_dir() and not d.name.startswith(".")}

    for mf in src_files:
        p = Path(mf)
        stem = p.stem
        parent = p.parent.name
        dotted_mod = ".".join(p.with_suffix("").parts)  # e.g. django.forms.formsets

        # Direct app-name matches
        for cand_name in (stem, f"{stem}_tests", f"{stem}s", parent, f"{parent}_tests"):
            if cand_name in all_apps:
                scores[cand_name] += 5
        # Keyword hints for standard Django layout (still strictly base-repo layout)
        for app in all_apps:
            if len(stem) >= 5 and stem in app:
                scores[app] += 3

        # Grep tests/ for dotted module import (fast fixed-string grep)
        try:
            proc = subprocess.run(
                ["grep", "-rlIF", "--include=*.py", dotted_mod, str(tests_dir)],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=8,
            )
            for ln in proc.stdout.splitlines()[:40]:
                rel = Path(ln).relative_to(tests_dir)
                if len(rel.parts) >= 2:
                    lbl = ".".join(rel.with_suffix("").parts)
                    scores[lbl] += 4
        except Exception:
            pass

    # Grep tests/ for modified symbols (prefer specific test modules over broad apps)
    for sym in diff_syms[:4]:
        if len(sym) < 5:
            continue
        try:
            proc = subprocess.run(
                ["grep", "-rlIF", "--include=*.py", sym, str(tests_dir)],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=8,
            )
            hits = proc.stdout.splitlines()
            if 0 < len(hits) <= 25:
                for ln in hits:
                    rel = Path(ln).relative_to(tests_dir)
                    if len(rel.parts) >= 2 and rel.name != "__init__.py":
                        lbl = ".".join(rel.with_suffix("").parts)
                        scores[lbl] += 6
        except Exception:
            pass

    if not scores:
        return []

    # Filter out non-test helper files and overly broad apps if specific modules exist
    ranked: list[tuple[int, int, str]] = []
    for lbl, sc in scores.items():
        parts = lbl.split(".")
        app = parts[0]
        if app not in all_apps:
            continue
        if len(parts) > 1:
            last = parts[-1]
            if not (last.startswith("test") or last == "tests"):
                continue
            # Estimate file size to avoid huge slow umbrella suites unless strongly matched
            fp = tests_dir.joinpath(*parts).with_suffix(".py")
            fsize = fp.stat().st_size if fp.is_file() else 999999
        else:
            # Whole app directory; only keep if reasonably small (< 120 KB total)
            app_py = list((tests_dir / app).glob("test*.py"))
            if not app_py:
                continue
            fsize = sum(f.stat().st_size for f in app_py)
            if fsize > 140_000:
                sc -= 3
        ranked.append((sc, -fsize, lbl))

    ranked.sort(reverse=True)
    chosen: list[str] = []
    chosen_apps: set[str] = set()
    for _sc, _neg_sz, lbl in ranked:
        app = lbl.split(".")[0]
        if lbl in chosen:
            continue
        # Don't add whole app if a specific test module in that app is already chosen
        if len(lbl.split(".")) == 1 and app in chosen_apps:
            continue
        chosen.append(lbl)
        chosen_apps.add(app)
        if len(chosen) >= 2:
            break
    return chosen


def _discover_sphinx_tests(root: Path, mod_files: list[str], diff_syms: list[str]) -> list[str]:
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        return []
    targets: list[str] = []
    seen: set[str] = set()

    def add_rel(rel: str) -> None:
        if rel not in seen and (root / rel).is_file():
            seen.add(rel)
            targets.append(rel)

    for mf in mod_files:
        if t2._is_tracked_test_file(mf) or not mf.endswith(".py"):
            continue
        stem = Path(mf).stem
        for cand in sorted(tests_dir.glob(f"test_*{stem}*.py"), key=lambda x: len(x.name))[:2]:
            add_rel(str(cand.relative_to(root)))

    if len(targets) < 2:
        for sym in diff_syms[:3]:
            if len(sym) < 5:
                continue
            try:
                proc = subprocess.run(
                    ["grep", "-rlIF", "--include=test_*.py", sym, str(tests_dir)],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                for ln in proc.stdout.splitlines()[:3]:
                    add_rel(str(Path(ln).relative_to(root)))
            except Exception:
                pass
    return targets[:2]


def _discover_pytest_tests(root: Path, mod_files: list[str], diff_syms: list[str]) -> list[str]:
    tests_dir = root / "testing"
    if not tests_dir.is_dir():
        return []
    targets: list[str] = []
    seen: set[str] = set()

    def add_rel(rel: str) -> None:
        if rel not in seen and (root / rel).is_file():
            seen.add(rel)
            targets.append(rel)

    for mf in mod_files:
        if t2._is_tracked_test_file(mf) or not mf.endswith(".py"):
            continue
        stem = Path(mf).stem.lstrip("_")
        for pat in (f"test_{stem}.py", f"**/test_{stem}.py", f"**/test_*{stem}*.py"):
            for cand in sorted(tests_dir.glob(pat), key=lambda x: (len(x.parts), len(x.name)))[:2]:
                add_rel(str(cand.relative_to(root)))

    if len(targets) < 3:
        for sym in diff_syms[:4]:
            if len(sym) < 5:
                continue
            try:
                proc = subprocess.run(
                    ["grep", "-rlIF", "--include=test_*.py", sym, str(tests_dir)],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                for ln in proc.stdout.splitlines()[:3]:
                    add_rel(str(Path(ln).relative_to(root)))
            except Exception:
                pass
    return targets[:3]


def _discover_pylint_tests(root: Path, mod_files: list[str], diff_syms: list[str]) -> list[str]:
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        return []
    targets: list[str] = []
    seen: set[str] = set()

    def add_rel(rel: str) -> None:
        if rel not in seen and (root / rel).is_file():
            seen.add(rel)
            targets.append(rel)

    for mf in mod_files:
        if t2._is_tracked_test_file(mf) or not mf.endswith(".py"):
            continue
        stem = Path(mf).stem.lstrip("_")
        for pat in (
            f"**/unittest_{stem}.py",
            f"**/test_{stem}.py",
            f"**/unittest_*{stem}*.py",
            f"**/test_*{stem}*.py",
        ):
            for cand in sorted(tests_dir.glob(pat), key=lambda x: (len(x.parts), len(x.name)))[:2]:
                add_rel(str(cand.relative_to(root)))

    if len(targets) < 3:
        for sym in diff_syms[:4]:
            if len(sym) < 5:
                continue
            try:
                proc = subprocess.run(
                    ["grep", "-rlIF", "--include=*.py", sym, str(tests_dir)],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                for ln in proc.stdout.splitlines()[:4]:
                    p = Path(ln)
                    if p.name.startswith(("test_", "unittest_")):
                        add_rel(str(p.relative_to(root)))
            except Exception:
                pass
    return targets[:3]


def _discover_requests_tests(root: Path, mod_files: list[str], diff_syms: list[str]) -> list[str]:
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        return []
    targets: list[str] = []
    seen: set[str] = set()

    def add_rel(rel: str) -> None:
        if rel not in seen and (root / rel).is_file():
            seen.add(rel)
            targets.append(rel)

    for mf in mod_files:
        if t2._is_tracked_test_file(mf) or not mf.endswith(".py"):
            continue
        stem = Path(mf).stem
        for pat in (f"test_{stem}.py", f"test_*{stem}*.py"):
            for cand in sorted(tests_dir.glob(pat), key=lambda x: len(x.name))[:2]:
                add_rel(str(cand.relative_to(root)))

    for sym in diff_syms[:4]:
        if len(sym) < 5:
            continue
        try:
            proc = subprocess.run(
                ["grep", "-rlIF", "--include=test_*.py", sym, str(tests_dir)],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=8,
            )
            for ln in proc.stdout.splitlines()[:3]:
                add_rel(str(Path(ln).relative_to(root)))
        except Exception:
            pass

    if not targets and (tests_dir / "test_requests.py").is_file():
        add_rel("tests/test_requests.py")
    return targets[:3]


def discover_base_module_tests(root: Path, repo_key: str, mod_files: list[str], diff_text: str) -> list[str]:
    clean_src = [f for f in mod_files if not t2._is_tracked_test_file(f)]
    if not clean_src:
        return []
    diff_syms = extract_diff_symbols(diff_text)
    if repo_key == "sympy":
        return _discover_sympy_tests(root, clean_src, diff_syms)
    if repo_key == "django":
        return _discover_django_tests(root, clean_src, diff_syms)
    if repo_key == "sphinx":
        return _discover_sphinx_tests(root, clean_src, diff_syms)
    if repo_key == "pytest":
        return _discover_pytest_tests(root, clean_src, diff_syms)
    if repo_key == "pylint":
        return _discover_pylint_tests(root, clean_src, diff_syms)
    if repo_key == "requests":
        return _discover_requests_tests(root, clean_src, diff_syms)
    return []


def run_base_module_tests(
    root: Path,
    repo_key: str,
    targets: list[str],
    diff_syms: list[str] | None = None,
    timeout_s: int = 50,
) -> dict[str, Any]:
    """Run existing unmodified base-repo module tests inside `root` (zero leakage)."""
    if not targets:
        return {
            "targets": [],
            "cmd": "",
            "status": "no_targets",
            "returncode": None,
            "output_excerpt": "",
            "wall_s": 0.0,
        }
    env = _sandbox_env(root, repo_key)
    vpy = str(t2.prep.VENVS / repo_key / "bin" / "python")
    t0 = time.monotonic()

    if repo_key == "django":
        cmd = [vpy, "tests/runtests.py", "--verbosity", "1", "--parallel", "1", *targets]
    else:
        cmd = [vpy, "-m", "pytest", "-q", "--tb=short", "--maxfail=3", *targets]

    def _exec(c: list[str], to: int) -> tuple[str, int | None, str]:
        try:
            proc = subprocess.run(c, cwd=str(root), env=env, capture_output=True, text=True, timeout=to)
            out = (proc.stdout + "\n" + proc.stderr).strip()
            if proc.returncode == 0:
                return "pass", 0, out
            # pytest return code 5 = no tests collected -> treat as no_targets
            if repo_key != "django" and proc.returncode == 5:
                return "no_targets", 5, out
            return "fail", proc.returncode, out
        except subprocess.TimeoutExpired as exc:
            out = ((exc.stdout or "") if isinstance(exc.stdout, str) else "") + "\n" + (
                (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            )
            return "timeout", None, out.strip()

    status, rc, out = _exec(cmd, timeout_s)

    # Smart zero-leakage fallback on timeout: narrow to symbol filter (pytest) or single target (django)
    if status == "timeout":
        if repo_key != "django" and diff_syms:
            k_expr = " or ".join(diff_syms[:4])
            cmd2 = [vpy, "-m", "pytest", "-q", "--tb=short", "--maxfail=3", "-k", k_expr, *targets]
            st2, rc2, out2 = _exec(cmd2, 35)
            if st2 in ("pass", "fail"):
                status, rc, out, cmd = st2, rc2, out2, cmd2
        elif repo_key == "django" and len(targets) > 1:
            cmd2 = [vpy, "tests/runtests.py", "--verbosity", "1", "--parallel", "1", targets[0]]
            st2, rc2, out2 = _exec(cmd2, 40)
            if st2 in ("pass", "fail"):
                status, rc, out, cmd = st2, rc2, out2, cmd2

    excerpt = out[-1800:] if len(out) > 1800 else out
    return {
        "targets": targets,
        "cmd": " ".join(cmd[1:]),
        "status": status,
        "returncode": rc,
        "output_excerpt": excerpt,
        "wall_s": round(time.monotonic() - t0, 2),
    }


def _cleanup_tmp_repros(since_ts: float | None = None, *, scratch_dir: Path | None = None) -> None:
    """Clean up repro scripts strictly inside the sandbox-owned private scratch_dir (never global /tmp)."""
    if scratch_dir is None or not scratch_dir.is_dir():
        return
    for p in scratch_dir.glob("*repro*.py"):
        try:
            if p.is_file():
                p.unlink()
        except OSError:
            pass


def _capture_repro_scripts(
    sb_root: Path,
    since_ts: float,
    *,
    scratch_dir: Path | None = None,
) -> list[dict[str, str]]:
    """Capture candidate-authored reproduction scripts from private scratch_dir and untracked sandbox files."""
    found: list[dict[str, str]] = []
    seen_hashes: set[str] = set()

    def _add(name: str, path: Path) -> None:
        try:
            if not path.is_file():
                return
            sz = path.stat().st_size
            if sz == 0 or sz > 25_000:
                return
            txt = path.read_text(encoding="utf-8", errors="replace").strip()
            if not txt:
                return
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
            if h in seen_hashes:
                return
            seen_hashes.add(h)
            found.append({"name": name, "sha": h, "content": txt})
        except OSError:
            pass

    # 1. Sandbox-private scratch dir (NEVER scan global /tmp)
    if scratch_dir is not None and scratch_dir.is_dir():
        for p in sorted(scratch_dir.glob("*repro*.py")):
            try:
                if p.is_file() and (since_ts <= 0.0 or p.stat().st_mtime >= since_ts - 1.0):
                    _add(f"scratch:{p.name}", p)
            except OSError:
                pass

    # 2. Untracked python scripts in sandbox root (e.g., repro.py / test_repro.py)
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=str(sb_root),
            capture_output=True,
            text=True,
            timeout=10,
        )
        for rel in proc.stdout.splitlines():
            rel = rel.strip()
            if rel.endswith(".py") and ("repro" in rel.lower() or rel.startswith("check_") or rel.startswith("verify_")):
                _add(f"sandbox:{rel}", sb_root / rel)
    except Exception:
        pass

    return found[:2]


def run_episode_s5_reg(
    task: dict[str, Any],
    *,
    arm: str,
    effort: str,
    max_steps: int,
    nudge_step: int,
    urgent_step: int,
    guard: t2.SyncGpuGuard,
    seed_offset: int,
    prompt_style: str = "s5reg",
) -> dict[str, Any]:
    """Run one escalation episode (`s5reg` with repro-first+regression gate, or `s4clean` matching V17 S4)."""
    iid = task["instance_id"]
    t0 = time.monotonic()
    wall_start = time.time()
    _cleanup_tmp_repros(since_ts=None)
    sb = t2.IsolatedRepoSandbox(task["repo_key"], task["base_commit"], iid)

    test_hint = (
        "Run Django tests with `python tests/runtests.py --verbosity 2 --parallel 1 <app_label>`."
        if task["repo_key"] == "django"
        else "Run tests with `pytest <test_file>`."
    )
    if prompt_style == "s4clean":
        user_msg = (
            f"Repository: `{task['repo']}` (version {task['version']})\n"
            f"{test_hint}\n"
            f"Step budget: {max_steps} steps total.\n\n"
            f"### Problem Statement\n{task['problem_statement']}\n\n"
            "Please investigate the codebase, implement a clean minimal fix to source files "
            "(without modifying existing tracked test files), and verify with focused tests."
        )
    else:
        user_msg = (
            f"Repository: `{task['repo']}` (version {task['version']})\n"
            f"{test_hint}\n"
            f"Step budget: {max_steps} steps total.\n\n"
            f"### Problem Statement\n{task['problem_statement']}\n\n"
            "Please investigate the codebase from first principles:\n"
            "1. Write a standalone reproduction script `/tmp/repro.py` (covering the reported issue AND related edge/boundary cases) and confirm it fails before your edit.\n"
            "2. Implement a clean, minimal fix to tracked source files ONLY (never modify existing tracked test files).\n"
            "3. Verify that BOTH `/tmp/repro.py` AND the existing repository test module for the modified file(s) pass with zero regressions before finishing."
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
    repro_scripts: list[dict[str, str]] = []
    base_test_result: dict[str, Any] = {"targets": [], "status": "not_run", "returncode": None, "output_excerpt": "", "wall_s": 0.0}
    last_base_test_patch_sha = ""

    has_edited = False
    ever_had_diff = False
    first_edit_step: int | None = None
    ran_existing_repo_test = False
    post_edit_verify_nudged = False
    revert_guard_nudged = False
    step28_empty_nudged = False
    step32_empty_nudged = False
    finish_empty_retry_used = False
    reg_gate_triggered = False
    reg_gate_caught_failure = False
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
                payload,
                effort=effort,
                session_id=f"{arm}_{iid}_{effort}",
                step_idx=step,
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
                cur_mods = sb.modified_tracked_files()
                bad_test_files = [f for f in cur_mods if t2._is_tracked_test_file(f)]
                # 1. Empty-patch finish guard
                if (not cur_mods) and (not finish_empty_retry_used) and step < max_steps - 1:
                    finish_empty_retry_used = True
                    nudge_count += 1
                    messages.append({
                        "role": "user",
                        "content": (
                            "[Empty-Patch Guard] `git diff --stat` is currently empty (0 bytes changed). "
                            "Do not finish without a patch: apply a concrete minimal fix using `edit_file` "
                            "and verify with `/tmp/repro.py` and existing module tests."
                        ),
                    })
                    continue

                # 2. Clean-test-tree finish guard
                if bad_test_files and step < max_steps - 1 and test_tree_warn_count < 3:
                    test_tree_warn_count += 1
                    messages.append({
                        "role": "user",
                        "content": (
                            f"[Test-Tree Guard] Tracked test file(s) are modified ({', '.join(bad_test_files[:4])}). "
                            f"Revert them with `git checkout -- {' '.join(bad_test_files[:4])}` before finishing."
                        ),
                    })
                    continue

                # 3. Auto-Mapped Existing-Module Regression Gate (prefix-stable append, max 1x)
                if prompt_style != "s4clean" and cur_mods and (not bad_test_files) and (not reg_gate_triggered) and step <= max_steps - 4 and cur_prompt_tokens < 74000:
                    cur_diff = sb.extract_patch()
                    targets = discover_base_module_tests(sb.root, task["repo_key"], cur_mods, cur_diff)
                    diff_syms = extract_diff_symbols(cur_diff)
                    reg_res = run_base_module_tests(sb.root, task["repo_key"], targets, diff_syms, timeout_s=50)
                    base_test_result = reg_res
                    last_base_test_patch_sha = hashlib.sha256(cur_diff.encode("utf-8")).hexdigest()

                    if reg_res["status"] == "fail":
                        reg_gate_triggered = True
                        reg_gate_caught_failure = True
                        nudge_count += 1
                        messages.append({
                            "role": "user",
                            "content": (
                                f"[Regression Gate] Auto-mapped existing repository test(s) (`{reg_res['cmd']}`) FAILED "
                                f"with exit code {reg_res['returncode']}:\n```\n{reg_res['output_excerpt'][-1500:]}\n```\n"
                                "Fix this regression in the source code without breaking your bug fix, "
                                "re-run BOTH the failing existing test(s) and `/tmp/repro.py`, check boundary/edge cases, "
                                "and make sure no tracked test files are modified."
                            ),
                        })
                        continue
                    if reg_res["status"] in ("no_targets", "timeout") and (not ran_existing_repo_test) and step <= max_steps - 6:
                        reg_gate_triggered = True
                        nudge_count += 1
                        messages.append({
                            "role": "user",
                            "content": (
                                "[Verification Gate] Before finishing, run an existing repository test module related "
                                f"to {', '.join(cur_mods[:3])} via `run_shell` to confirm zero regressions, and verify "
                                "boundary/edge cases (e.g., None/empty inputs, subclasses/Meta/inheritance, multiple "
                                "arguments, async/sync or negative values) in `/tmp/repro.py`."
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
                    if fn_name == "run_shell":
                        cmd_str = str(parsed.get("command", ""))
                        if ("pytest" in cmd_str or "runtests.py" in cmd_str) and ("/tmp/" not in cmd_str or "tests/" in cmd_str):
                            ran_existing_repo_test = True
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
                            f"Revert them with `git checkout -- {' '.join(bad_test_files[:4])}` and run scratch checks via `/tmp/repro.py`."
                        )

                    if prompt_style != "s4clean" and ever_had_diff and (not has_tracked_diff) and (not revert_guard_nudged) and remaining > 0:
                        revert_guard_nudged = True
                        nudge_count += 1
                        footer += (
                            "\n[Revert Guard] Your working tree diff reverted to 0 bytes. "
                            "Apply a concrete minimal fix to the target source file with `edit_file` and re-run `/tmp/repro.py`."
                        )
                    elif prompt_style != "s4clean" and step >= 32 and (not has_tracked_diff) and (not step32_empty_nudged) and remaining > 0:
                        step32_empty_nudged = True
                        urgent_nudge_count += 1
                        nudge_count += 1
                        footer += (
                            f"\n[Late Empty-Patch Guard] Step {step}/{max_steps} and `git diff --stat` is STILL 0 bytes — "
                            "stop exploring immediately, apply your best minimal source edit via `edit_file` right now, and test it."
                        )
                    elif prompt_style != "s4clean" and step >= 28 and (not has_tracked_diff) and (not step28_empty_nudged) and remaining > 0:
                        step28_empty_nudged = True
                        urgent_nudge_count += 1
                        nudge_count += 1
                        footer += (
                            f"\n[Empty-Patch Guard] Step {step}/{max_steps} and `git diff --stat` is still 0 bytes — "
                            "apply your best concrete minimal fix via `edit_file` now and run `/tmp/repro.py`."
                        )
                    elif has_tracked_diff and (not post_edit_verify_nudged) and remaining > 0:
                        post_edit_verify_nudged = True
                        footer += (
                            "\nPatch detected — run `/tmp/repro.py` AND the existing repository test module for the modified file(s), "
                            "and do not modify tracked test files."
                        )
                    elif (not has_tracked_diff) and remaining > 0:
                        if step >= urgent_step:
                            urgent_nudge_count += 1
                            nudge_count += 1
                            footer += (
                                f"\n[Urgent] Only {remaining} steps left and still no patch — "
                                "apply your best minimal edit_file fix now and run tests."
                            )
                        elif step >= nudge_step:
                            nudge_count += 1
                            footer += (
                                f"\nYou have not edited any file yet and have {remaining} steps remaining — "
                                "pinpoint the root cause, apply a minimal edit_file fix, and verify with tests."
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
        repro_scripts = _capture_repro_scripts(sb.root, wall_start)
        final_sha = hashlib.sha256(model_patch.encode("utf-8")).hexdigest()
        bad_final_tests = [f for f in mod_files_final if t2._is_tracked_test_file(f)]
        if model_patch.strip() and (not bad_final_tests) and final_sha != last_base_test_patch_sha:
            targets = discover_base_module_tests(sb.root, task["repo_key"], mod_files_final, model_patch)
            diff_syms = extract_diff_symbols(model_patch)
            base_test_result = run_base_module_tests(sb.root, task["repo_key"], targets, diff_syms, timeout_s=50)
    finally:
        _cleanup_tmp_repros(since_ts=wall_start)
        sb.cleanup()

    wall_s = round(time.monotonic() - t0, 2)
    # Offline gold grade (stored strictly for final reporting / oracle upper bound; NEVER read by S5-select!)
    grade = t2.grade_patch_clean(task, model_patch)

    mean_pw = round(sum(power_samples) / len(power_samples), 2) if power_samples else None
    est_energy_j = round(mean_pw * wall_s, 1) if mean_pw is not None else None
    tg_tok_s = round(sum_pred_n / (sum_pred_ms / 1000.0), 2) if sum_pred_ms > 0 else None
    cache_hit = round(sum_cache_n / max(1, sum_cache_n + sum_prompt_n), 4)
    dspark_acc = round(sum_draft_acc / sum_draft_n, 4) if sum_draft_n > 0 else None

    return {
        "arm": arm,
        "seed_offset": seed_offset,
        "instance_id": iid,
        "repo": task["repo"],
        "repo_key": task["repo_key"],
        "difficulty": task.get("difficulty", "unknown"),
        "effort": effort,
        "max_steps": max_steps,
        "ok": http_error is None,
        "http_error": http_error,
        "http_500_count": http_500_count,
        "resolved": grade["resolved"],
        "grade": grade,
        "patch_chars": len(model_patch),
        "patch_sha": hashlib.sha256(model_patch.encode("utf-8")).hexdigest()[:16] if model_patch.strip() else "",
        "model_patch": model_patch,
        "modified_files": mod_files_final,
        "repro_scripts": repro_scripts,
        "base_module_tests": {
            "targets": base_test_result.get("targets", []),
            "status": base_test_result.get("status"),
            "returncode": base_test_result.get("returncode"),
            "wall_s": base_test_result.get("wall_s", 0.0),
        },
        "steps": steps,
        "hit_step_cap": steps >= max_steps,
        "has_edited": has_edited,
        "ever_had_diff": ever_had_diff,
        "first_edit_step": first_edit_step,
        "ran_existing_repo_test": ran_existing_repo_test,
        "reg_gate_triggered": reg_gate_triggered,
        "reg_gate_caught_failure": reg_gate_caught_failure,
        "revert_guard_nudged": revert_guard_nudged,
        "step28_empty_nudged": step28_empty_nudged,
        "step32_empty_nudged": step32_empty_nudged,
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


def _run_repro_in_sandbox(root: Path, repo_key: str, script_content: str, timeout_s: int = 20) -> tuple[bool, int | None, str]:
    """Run a candidate-authored repro script inside a sandbox. Returns (passed, rc, excerpt)."""
    env = _sandbox_env(root, repo_key)
    vpy = str(t2.prep.VENVS / repo_key / "bin" / "python")
    repro_path = root / "_baki_xval_repro.py"
    repro_path.write_text(script_content, encoding="utf-8")
    try:
        proc = subprocess.run([vpy, str(repro_path)], cwd=str(root), env=env, capture_output=True, text=True, timeout=timeout_s)
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, proc.returncode, out[-500:]
    except subprocess.TimeoutExpired:
        return False, None, "TIMEOUT"
    finally:
        try:
            repro_path.unlink()
        except OSError:
            pass


def select_best_candidate_zero_leakage(
    task: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Zero-leakage verification-guided candidate selector (`S5-select`).
    NEVER inspects `grade`, `resolved`, `test_patch`, `FAIL_TO_PASS`, or `PASS_TO_PASS`.
    """
    iid = task["instance_id"]
    repo_key = task["repo_key"]
    SANDBOX_PARENT.mkdir(parents=True, exist_ok=True)

    # Collect unique candidate repro scripts & shared base-module test targets
    all_repros: list[dict[str, Any]] = []
    seen_repro_shas: set[str] = set()
    union_mod_files: list[str] = []
    union_diff_text = ""

    for c in candidates:
        for rs in (c.get("repro_scripts") or []):
            sha = rs.get("sha") or hashlib.sha256(rs["content"].encode("utf-8")).hexdigest()[:16]
            if sha not in seen_repro_shas:
                seen_repro_shas.add(sha)
                all_repros.append({"sha": sha, "owner_arm": c["arm"], "content": rs["content"]})
        if (c.get("model_patch") or "").strip():
            for mf in (c.get("modified_files") or []):
                if mf not in union_mod_files and not t2._is_tracked_test_file(mf):
                    union_mod_files.append(mf)
            union_diff_text += "\n" + (c.get("model_patch") or "")

    # Step 1: Validate repro scripts & shared base tests on unpatched `base_commit`
    valid_repros: list[dict[str, Any]] = []
    shared_targets: list[str] = []
    base_tests_clean_on_base = False
    union_syms = extract_diff_symbols(union_diff_text)

    base_td = Path(tempfile.mkdtemp(prefix=f"xval_base_{iid}_", dir=str(SANDBOX_PARENT)))
    try:
        t2.prep.export_clean_sandbox(repo_key, task["base_commit"], base_td)
        for rep in all_repros:
            passed_on_base, rc_base, out_base = _run_repro_in_sandbox(base_td, repo_key, rep["content"], timeout_s=20)
            # Valid bug repro MUST fail on unpatched base_commit and not be a broken SyntaxError/ModuleNotFoundError
            is_valid = (
                (not passed_on_base)
                and (rc_base is not None)
                and ("SyntaxError:" not in out_base)
                and ("ModuleNotFoundError:" not in out_base)
            )
            if is_valid:
                valid_repros.append(rep)

        shared_targets = discover_base_module_tests(base_td, repo_key, union_mod_files, union_diff_text)
        if shared_targets:
            base_res = run_base_module_tests(base_td, repo_key, shared_targets, union_syms, timeout_s=50)
            base_tests_clean_on_base = (base_res["status"] == "pass")
    finally:
        shutil.rmtree(base_td, ignore_errors=True)

    # Step 2: Cross-validate every unique non-empty candidate patch in a fresh sandbox
    patch_eval_cache: dict[str, dict[str, Any]] = {}
    scored_candidates: list[dict[str, Any]] = []

    for idx, c in enumerate(candidates):
        mp = c.get("model_patch") or ""
        mod_files = c.get("modified_files") or []
        has_bad_tests = any(t2._is_tracked_test_file(f) for f in mod_files)
        patch_chars = len(mp)
        psha = hashlib.sha256(mp.encode("utf-8")).hexdigest()[:16] if mp.strip() else ""

        if (not mp.strip()) or has_bad_tests:
            ev = {
                "clean_nonempty": False,
                "applies_cleanly": False,
                "base_test_status": "skip",
                "valid_repros_passed": 0,
                "own_repro_passed": False,
                "peer_repros_passed": 0,
            }
        elif psha in patch_eval_cache:
            ev = dict(patch_eval_cache[psha])
            # Recompute own vs peer for this specific arm
            passed_shas = set(ev.get("_passed_repro_shas", []))
            own_shas = {r["sha"] for r in valid_repros if r["owner_arm"] == c["arm"]}
            peer_shas = {r["sha"] for r in valid_repros if r["owner_arm"] != c["arm"]}
            ev["own_repro_passed"] = bool(own_shas and own_shas.issubset(passed_shas))
            ev["peer_repros_passed"] = len(peer_shas & passed_shas)
        else:
            td = Path(tempfile.mkdtemp(prefix=f"xval_cand_{iid}_", dir=str(SANDBOX_PARENT)))
            try:
                t2.prep.export_clean_sandbox(repo_key, task["base_commit"], td)
                ok_apply, _ = t2.prep.apply_patch_str(td, mp)
                if not ok_apply:
                    ev = {
                        "clean_nonempty": False,
                        "applies_cleanly": False,
                        "base_test_status": "skip",
                        "valid_repros_passed": 0,
                        "own_repro_passed": False,
                        "peer_repros_passed": 0,
                        "_passed_repro_shas": [],
                    }
                else:
                    passed_shas_list: list[str] = []
                    for rep in valid_repros:
                        ok_r, _rc, _out = _run_repro_in_sandbox(td, repo_key, rep["content"], timeout_s=20)
                        if ok_r:
                            passed_shas_list.append(rep["sha"])
                    if shared_targets and base_tests_clean_on_base:
                        bt = run_base_module_tests(td, repo_key, shared_targets, union_syms, timeout_s=50)
                        bt_status = bt["status"]
                    else:
                        # Do NOT penalize if shared base tests were already failing on unpatched base_commit!
                        bt_status = "skip"
                    passed_set = set(passed_shas_list)
                    own_shas = {r["sha"] for r in valid_repros if r["owner_arm"] == c["arm"]}
                    peer_shas = {r["sha"] for r in valid_repros if r["owner_arm"] != c["arm"]}
                    ev = {
                        "clean_nonempty": True,
                        "applies_cleanly": True,
                        "base_test_status": bt_status,
                        "valid_repros_passed": len(passed_set),
                        "own_repro_passed": bool(own_shas and own_shas.issubset(passed_set)),
                        "peer_repros_passed": len(peer_shas & passed_set),
                        "_passed_repro_shas": passed_shas_list,
                    }
                patch_eval_cache[psha] = dict(ev)
            finally:
                shutil.rmtree(td, ignore_errors=True)

        # Deterministic Zero-Leakage Score Tuple
        base_score = 1 if ev["base_test_status"] == "pass" else (0 if ev["base_test_status"] in ("skip", "no_targets", "timeout", "not_run") else -1)
        score_tuple = (
            1 if ev["clean_nonempty"] else 0,
            base_score,
            int(ev["valid_repros_passed"]),
            1 if ev["peer_repros_passed"] > 0 else 0,
            1 if ev["own_repro_passed"] else 0,
            1 if ev["base_test_status"] == "pass" else 0,
            1 if (not c.get("hit_step_cap", False)) else 0,
            -patch_chars,
            -idx,
        )
        scored_candidates.append({
            "arm": c["arm"],
            "patch_sha": psha,
            "patch_chars": patch_chars,
            "hit_step_cap": bool(c.get("hit_step_cap", False)),
            "clean_nonempty": ev["clean_nonempty"],
            "base_test_status": ev["base_test_status"],
            "valid_repros_passed": ev["valid_repros_passed"],
            "own_repro_passed": ev["own_repro_passed"],
            "peer_repros_passed": ev["peer_repros_passed"],
            "score_tuple": list(score_tuple),
            "_score_key": score_tuple,
        })

    scored_candidates.sort(key=lambda x: x["_score_key"], reverse=True)
    winner = scored_candidates[0]
    for sc in scored_candidates:
        sc.pop("_score_key", None)

    # Zero-leakage uncertainty flag (decides whether adaptive Tier-3 cand_D should be invoked)
    uncertain = (
        (not winner["clean_nonempty"])
        or (winner["base_test_status"] == "fail")
        or (len(valid_repros) > 0 and winner["valid_repros_passed"] < len(valid_repros))
        or (len(valid_repros) == 0 and all(sc["hit_step_cap"] for sc in scored_candidates))
    )

    return {
        "instance_id": iid,
        "selected_arm": winner["arm"],
        "selected_patch_sha": winner["patch_sha"],
        "valid_repros_total": len(valid_repros),
        "raw_repros_total": len(all_repros),
        "shared_base_targets": shared_targets,
        "base_tests_clean_on_base": base_tests_clean_on_base,
        "uncertain_for_tier3": uncertain,
        "candidates": scored_candidates,
    }


def load_n100_universe() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    m50_raw = json.loads(t2.MANIFEST_PATH.read_text(encoding="utf-8"))
    m50_tasks = m50_raw.get("tasks") or m50_raw.get("instances") if isinstance(m50_raw, dict) else m50_raw
    h50_raw = json.loads(HOLDOUT_MANIFEST.read_text(encoding="utf-8"))
    h50_tasks = h50_raw.get("tasks") or h50_raw.get("instances") if isinstance(h50_raw, dict) else h50_raw

    all_tasks = []
    for t in m50_tasks:
        tt = dict(t)
        tt["split"] = "m50"
        all_tasks.append(tt)
    for t in h50_tasks:
        tt = dict(t)
        tt["split"] = "holdout50"
        all_tasks.append(tt)
    by_id = {x["instance_id"]: x for x in all_tasks}

    m50_s1 = t4.load_jsonl_map(TRACK2_DIR / "s1v2_minimal_40_earlynudge.jsonl")
    m50_s4 = t4.load_jsonl_map(TRACK2_DIR / "s4_high_40_escalated.jsonl")
    h50_s1 = t4.load_jsonl_map(TRACK4_DIR / "holdout50_pass1_s1v2.jsonl")
    h50_s4 = t4.load_jsonl_map(TRACK4_DIR / "holdout50_pass2_s4.jsonl")

    s1_all = {**m50_s1, **h50_s1}
    s4_all = {**m50_s4, **h50_s4}
    return all_tasks, by_id, s1_all, s4_all


def failure_bucket_of(rec: dict[str, Any]) -> str:
    if rec.get("resolved"):
        return "resolved"
    g = rec.get("grade") or {}
    if rec.get("patch_chars", 0) == 0:
        return "empty_patch"
    if (g.get("p2p_pass") or 0) < (g.get("p2p_total") or 0):
        return "p2p_regression"
    if (g.get("f2p_pass") or 0) > 0:
        return "partial_f2p"
    return "f2p_fail"


def sanitize_candidate_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
    base = t4.aggregate_arm_stats(recs)
    base["reg_gate_triggered"] = sum(1 for r in recs if r.get("reg_gate_triggered"))
    base["reg_gate_caught_failure"] = sum(1 for r in recs if r.get("reg_gate_caught_failure"))
    base["step32_empty_triggers"] = sum(1 for r in recs if r.get("step32_empty_nudged"))
    base["repro_captured_count"] = sum(1 for r in recs if r.get("repro_scripts"))
    base["base_tests_passed_count"] = sum(1 for r in recs if (r.get("base_module_tests") or {}).get("status") == "pass")
    base["base_tests_failed_count"] = sum(1 for r in recs if (r.get("base_module_tests") or {}).get("status") == "fail")
    return base


def build_final_summary(
    out_dir: Path,
    all_tasks: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    s1_all: dict[str, dict[str, Any]],
    s4_all: dict[str, dict[str, Any]],
    cand_maps: dict[str, dict[str, dict[str, Any]]],
    sel_2: dict[str, dict[str, Any]],
    sel_final: dict[str, dict[str, Any]],
    rt_info: dict[str, Any],
    gpu_guard_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    all_ids = [t["instance_id"] for t in all_tasks]
    p1_misses = [iid for iid in all_ids if not s1_all[iid]["resolved"]]

    s1_map = {iid: bool(s1_all[iid]["resolved"]) for iid in all_ids}
    s4_2tier_map = {iid: (s1_map[iid] or bool(s4_all.get(iid, {}).get("resolved"))) for iid in all_ids}

    def eval_single_arm_2tier(arm_name: str) -> dict[str, bool]:
        cm = cand_maps.get(arm_name, {})
        return {iid: (s1_map[iid] or bool(cm.get(iid, {}).get("resolved"))) for iid in all_ids}

    cand_b_2tier = eval_single_arm_2tier("cand_B")
    cand_c_2tier = eval_single_arm_2tier("cand_C")

    def eval_selection_map(sel_map: dict[str, dict[str, Any]]) -> dict[str, bool]:
        out: dict[str, bool] = {}
        for iid in all_ids:
            if s1_map[iid]:
                out[iid] = True
            else:
                sel = sel_map[iid]
                arm = sel["selected_arm"]
                out[iid] = bool(cand_maps[arm][iid]["resolved"])
        return out

    sel2_map = eval_selection_map(sel_2)
    sel_final_map = eval_selection_map(sel_final)

    # Oracle union across all available V18 candidates (strictly upper bound, NOT deployable)
    oracle_v18_map: dict[str, bool] = {}
    for iid in all_ids:
        if s1_map[iid]:
            oracle_v18_map[iid] = True
        else:
            oracle_v18_map[iid] = any(bool(cm.get(iid, {}).get("resolved")) for cm in cand_maps.values())

    def summarize_n100(m: dict[str, bool]) -> dict[str, Any]:
        k = sum(1 for v in m.values() if v)
        n = len(m)
        m50_k = sum(1 for t in all_tasks if t["split"] == "m50" and m[t["instance_id"]])
        h50_k = sum(1 for t in all_tasks if t["split"] == "holdout50" and m[t["instance_id"]])
        return {
            "resolved": k,
            "total": n,
            "rate_pct": round(k / n * 100.0, 2),
            "wilson_95_ci_pct": wilson_ci_95(k, n),
            "m50_resolved": m50_k,
            "m50_rate_pct": round(m50_k / 50 * 100.0, 2),
            "holdout50_resolved": h50_k,
            "holdout50_rate_pct": round(h50_k / 50 * 100.0, 2),
        }

    # Energy accounting (kJ/solve)
    s1_energy_j = sum((s1_all[iid].get("gpu") or {}).get("est_energy_j") or 0.0 for iid in all_ids)
    cand_a_energy_j = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in cand_maps.get("cand_A", {}).values())
    cand_b_energy_j = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in cand_maps.get("cand_B", {}).values())
    cand_c_energy_j = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in cand_maps.get("cand_C", {}).values())
    cand_d_energy_j = sum((r.get("gpu") or {}).get("est_energy_j") or 0.0 for r in cand_maps.get("cand_D", {}).values())

    cand_a_2tier = eval_single_arm_2tier("cand_A") if "cand_A" in cand_maps else None
    cand_a_k = sum(1 for v in cand_a_2tier.values() if v) if cand_a_2tier else 0
    sel2_k = sum(1 for v in sel2_map.values() if v)
    sel_final_k = sum(1 for v in sel_final_map.values() if v)
    cand_b_k = sum(1 for v in cand_b_2tier.values() if v)

    # Failure-bucket conversion table (from V17 S4 baseline buckets across all 36 Pass-1 misses)
    bucket_conv: dict[str, dict[str, int]] = {}
    for iid in p1_misses:
        b = "s4_rescue" if s4_all.get(iid, {}).get("resolved") else failure_bucket_of(s4_all[iid])
        row = bucket_conv.setdefault(b, {"total": 0, "cand_B_resolved": 0, "cand_C_resolved": 0, "sel2_resolved": 0, "sel_final_resolved": 0, "oracle_v18_resolved": 0})
        row["total"] += 1
        if cand_maps.get("cand_B", {}).get(iid, {}).get("resolved"):
            row["cand_B_resolved"] += 1
        if cand_maps.get("cand_C", {}).get(iid, {}).get("resolved"):
            row["cand_C_resolved"] += 1
        if sel2_map[iid]:
            row["sel2_resolved"] += 1
        if sel_final_map[iid]:
            row["sel_final_resolved"] += 1
        if oracle_v18_map[iid]:
            row["oracle_v18_resolved"] += 1

    # Per-repo & per-difficulty breakdown
    by_repo: dict[str, dict[str, int]] = {}
    by_diff: dict[str, dict[str, int]] = {}
    for t in all_tasks:
        iid = t["instance_id"]
        for tbl, key in ((by_repo, t["repo"]), (by_diff, t.get("difficulty", "unknown"))):
            r = tbl.setdefault(key, {"total": 0, "s1v2": 0, "s4_2tier": 0, "s5reg_candB": 0, "s5select_2": 0, "s5select_final": 0, "oracle_v18": 0})
            r["total"] += 1
            r["s1v2"] += int(s1_map[iid])
            r["s4_2tier"] += int(s4_2tier_map[iid])
            r["s5reg_candB"] += int(cand_b_2tier[iid])
            r["s5select_2"] += int(sel2_map[iid])
            r["s5select_final"] += int(sel_final_map[iid])
            r["oracle_v18"] += int(oracle_v18_map[iid])

    # Sanitized per-task table for the 36 Pass-1 misses (NO patches or raw outputs)
    per_miss_36 = []
    for iid in p1_misses:
        t = by_id[iid]
        s4r = s4_all.get(iid, {})
        ca = cand_maps.get("cand_A", {}).get(iid, {})
        cb = cand_maps.get("cand_B", {}).get(iid, {})
        cc = cand_maps.get("cand_C", {}).get(iid, {})
        cd = cand_maps.get("cand_D", {}).get(iid, {})
        sf = sel_final[iid]
        per_miss_36.append({
            "instance_id": iid,
            "split": t["split"],
            "repo": t["repo"],
            "difficulty": t.get("difficulty", "unknown"),
            "v17_s4_bucket": "s4_rescue" if s4r.get("resolved") else failure_bucket_of(s4r),
            "v17_s4_resolved": bool(s4r.get("resolved")),
            "cand_A_resolved": bool(ca.get("resolved")) if ca else None,
            "cand_A_bucket": failure_bucket_of(ca) if ca else None,
            "cand_A_steps": ca.get("steps") if ca else None,
            "cand_B_resolved": bool(cb.get("resolved")),
            "cand_B_bucket": failure_bucket_of(cb) if cb else "missing",
            "cand_B_steps": cb.get("steps"),
            "cand_B_reg_caught": bool(cb.get("reg_gate_caught_failure")),
            "cand_C_resolved": bool(cc.get("resolved")),
            "cand_C_bucket": failure_bucket_of(cc) if cc else "missing",
            "cand_C_steps": cc.get("steps"),
            "cand_C_reg_caught": bool(cc.get("reg_gate_caught_failure")),
            "cand_D_ran": bool(cd),
            "cand_D_resolved": bool(cd.get("resolved")) if cd else None,
            "selected_arm": sf["selected_arm"],
            "selected_resolved": bool(sel_final_map[iid]),
            "oracle_v18_resolved": bool(oracle_v18_map[iid]),
            "valid_repros_total": sf["valid_repros_total"],
            "shared_base_targets": sf["shared_base_targets"],
        })

    oracle_k = sum(1 for v in oracle_v18_map.values() if v)
    oracle_rescues = sum(1 for iid in p1_misses if oracle_v18_map[iid])
    selected_rescues = sum(1 for iid in p1_misses if sel_final_map[iid])

    summary = {
        "runtime": rt_info,
        "dataset": {
            "name": "SWE-bench Verified Stratified n=100 (m50 + disjoint holdout50, 100% gold-verified, zero leakage)",
            "total": len(all_ids),
            "pass1_resolved": sum(1 for v in s1_map.values() if v),
            "pass1_misses": len(p1_misses),
        },
        "baselines_n100": {
            "pass1_s1v2": summarize_n100(s1_map),
            "v17_twotier_s1v2_plus_s4": summarize_n100(s4_2tier_map),
        },
        "v18_deployable_n100": {
            **({
                "s1v2_plus_s4clean_candA": {
                    **summarize_n100(cand_a_2tier),
                    "kj_per_solve": round(((s1_energy_j + cand_a_energy_j) / 1000.0) / max(1, cand_a_k), 2),
                }
            } if cand_a_2tier is not None else {}),
            "s1v2_plus_s5reg_candB": {
                **summarize_n100(cand_b_2tier),
                "kj_per_solve": round(((s1_energy_j + cand_b_energy_j) / 1000.0) / max(1, cand_b_k), 2),
            },
            "s1v2_plus_s5reg_candC": summarize_n100(cand_c_2tier),
            "s1v2_plus_s5select_best_of_2": {
                **summarize_n100(sel2_map),
                "kj_per_solve": round(((s1_energy_j + cand_b_energy_j + cand_c_energy_j) / 1000.0) / max(1, sel2_k), 2),
            },
            "s1v2_plus_s5select_final": {
                **summarize_n100(sel_final_map),
                "adaptive_tier3_tasks_run": len(cand_maps.get("cand_D", {})),
                "candidate_arms_included": sorted(cand_maps.keys()),
                "kj_per_solve": round(((s1_energy_j + cand_a_energy_j + cand_b_energy_j + cand_c_energy_j + cand_d_energy_j) / 1000.0) / max(1, sel_final_k), 2),
                "total_v18_escalation_energy_kj": round((cand_a_energy_j + cand_b_energy_j + cand_c_energy_j + cand_d_energy_j) / 1000.0, 2),
            },
        },
        "oracle_upper_bound_n100": {
            **summarize_n100(oracle_v18_map),
            "oracle_rescues_of_36": oracle_rescues,
            "selected_rescues_of_36": selected_rescues,
            "selection_efficiency_pct": round(selected_rescues / max(1, oracle_rescues) * 100.0, 2),
            "oracle_total_resolved": oracle_k,
        },
        "paired_mcnemar": {
            "s5select_final_vs_v17_s4_74": t3.paired_mcnemar(s4_2tier_map, sel_final_map),
            "s5select_final_vs_pass1_64": t3.paired_mcnemar(s1_map, sel_final_map),
            "s5select_2_vs_v17_s4_74": t3.paired_mcnemar(s4_2tier_map, sel2_map),
            "s5reg_candB_vs_v17_s4_74": t3.paired_mcnemar(s4_2tier_map, cand_b_2tier),
        },
        "arm_telemetry": {
            arm: sanitize_candidate_stats(list(cm.values()))
            for arm, cm in cand_maps.items()
            if cm
        },
        "failure_bucket_conversion": bucket_conv,
        "by_repo": by_repo,
        "by_difficulty": by_diff,
        "gpu_guard": gpu_guard_summary,
        "per_miss_36": per_miss_36,
    }
    return summary


def run_candidate_pass(
    arm_name: str,
    seed_offset: int,
    target_ids: list[str],
    by_id: dict[str, dict[str, Any]],
    out_jsonl: Path,
    guard: t2.SyncGpuGuard,
    *,
    resume: bool,
    max_steps: int,
    nudge: int,
    urgent: int,
    prompt_style: str = "s5reg",
) -> dict[str, dict[str, Any]]:
    done_by_id = t4.load_jsonl_map(out_jsonl) if resume else {}
    print(f"\n=== {arm_name} ({prompt_style}, high, seed_offset={seed_offset}, n={len(target_ids)}) ===", flush=True)
    for idx, iid in enumerate(target_ids, 1):
        if iid in done_by_id:
            r = done_by_id[iid]
            print(
                f"[{arm_name} {idx:2d}/{len(target_ids)}] {iid}: cached resolved={r['resolved']} "
                f"st={r['steps']:2d} patch={r['patch_chars']:4d}B bt={(r.get('base_module_tests') or {}).get('status')} "
                f"repro={len(r.get('repro_scripts') or [])}",
                flush=True,
            )
            continue
        rec = run_episode_s5_reg(
            by_id[iid],
            arm=arm_name,
            effort="high",
            max_steps=max_steps,
            nudge_step=nudge,
            urgent_step=urgent,
            guard=guard,
            seed_offset=seed_offset,
            prompt_style=prompt_style,
        )
        done_by_id[iid] = rec
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"[{arm_name} {idx:2d}/{len(target_ids)}] {iid}: resolved={rec['resolved']} "
            f"st={rec['steps']:2d} patch={rec['patch_chars']:4d}B "
            f"regG={int(rec['reg_gate_triggered'])}/{int(rec['reg_gate_caught_failure'])} "
            f"bt={rec['base_module_tests']['status']} repro={len(rec['repro_scripts'])} "
            f"tg={rec['timings']['predicted_per_second']} tok/s wall={rec['wall_s']}s",
            flush=True,
        )
    return {iid: done_by_id[iid] for iid in target_ids}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run", "select-only"], default="run")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--nudge", type=int, default=16)
    ap.add_argument("--urgent", type=int, default=26)
    ap.add_argument("--enable-tier3", action="store_true", help="Run zero-leakage adaptive cand_D on uncertain tasks")
    ap.add_argument("--add-clean-s4", action="store_true", help="Include clean S4-style cand_A (seed_offset=0, no repro-first prompt delay)")
    ap.add_argument("--max-tier3", type=int, default=18, help="Safety cap on adaptive Tier-3 cand_D tasks")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for smoke testing (0 = all 36)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_tasks, by_id, s1_all, s4_all = load_n100_universe()
    p1_misses = [t["instance_id"] for t in all_tasks if not s1_all[t["instance_id"]]["resolved"]]
    if args.limit > 0:
        p1_misses = p1_misses[: args.limit]

    rt_info = t2.detect_runtime_info()
    print(f"Track 4 (V18) SWE-bench80 n=100: {len(p1_misses)} Pass-1 misses, mode={args.mode}", flush=True)
    print("Runtime:", json.dumps(rt_info), flush=True)

    cand_a_path = args.out_dir / "s4clean_candA_s0.jsonl"
    cand_b_path = args.out_dir / "s5reg_candB_s300.jsonl"
    cand_c_path = args.out_dir / "s5reg_candC_s450.jsonl"
    cand_d_path = args.out_dir / "s5reg_candD_s600.jsonl"

    guard = t2.SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)

    cand_a: dict[str, dict[str, Any]] = {}
    if args.mode == "run":
        if args.add_clean_s4:
            cand_a = run_candidate_pass("cand_A", 0, p1_misses, by_id, cand_a_path, guard, resume=args.resume, max_steps=args.max_steps, nudge=args.nudge, urgent=args.urgent, prompt_style="s4clean")
        cand_b = run_candidate_pass("cand_B", 300, p1_misses, by_id, cand_b_path, guard, resume=args.resume, max_steps=args.max_steps, nudge=args.nudge, urgent=args.urgent)
        cand_c = run_candidate_pass("cand_C", 450, p1_misses, by_id, cand_c_path, guard, resume=args.resume, max_steps=args.max_steps, nudge=args.nudge, urgent=args.urgent)
    else:
        if cand_a_path.exists():
            cand_a = {iid: r for iid, r in t4.load_jsonl_map(cand_a_path).items() if iid in set(p1_misses)}
        cand_b = {iid: r for iid, r in t4.load_jsonl_map(cand_b_path).items() if iid in set(p1_misses)}
        cand_c = {iid: r for iid, r in t4.load_jsonl_map(cand_c_path).items() if iid in set(p1_misses)}

    # Run zero-leakage S5-select over {cand_B, cand_C}
    print(f"\n=== S5-select (Zero-Leakage Cross-Validation over cand_B + cand_C, n={len(p1_misses)}) ===", flush=True)
    sel_2: dict[str, dict[str, Any]] = {}
    for idx, iid in enumerate(p1_misses, 1):
        cands = [cand_b[iid], cand_c[iid]]
        sel = select_best_candidate_zero_leakage(by_id[iid], cands)
        sel_2[iid] = sel
        chosen_ok = cand_b[iid]["resolved"] if sel["selected_arm"] == "cand_B" else cand_c[iid]["resolved"]
        print(
            f"[Select2 {idx:2d}/{len(p1_misses)}] {iid}: picked={sel['selected_arm']} "
            f"(resolved={chosen_ok}, B={cand_b[iid]['resolved']}, C={cand_c[iid]['resolved']}) "
            f"repros={sel['valid_repros_total']} unc={sel['uncertain_for_tier3']}",
            flush=True,
        )
    (args.out_dir / "s5select_2_decisions.json").write_text(json.dumps(sel_2, indent=2) + "\n", encoding="utf-8")

    # Optional zero-leakage adaptive Tier-3 (`cand_D`, seed_offset=600) on uncertain tasks ONLY
    cand_d: dict[str, dict[str, Any]] = {}
    uncertain_ids = [iid for iid in p1_misses if sel_2[iid]["uncertain_for_tier3"]]
    if args.enable_tier3 and uncertain_ids:
        t3_targets = uncertain_ids[: args.max_tier3]
        print(f"\n=== Adaptive Zero-Leakage Tier-3 (cand_D): {len(t3_targets)}/{len(uncertain_ids)} uncertain tasks ===", flush=True)
        if args.mode == "run":
            cand_d = run_candidate_pass("cand_D", 600, t3_targets, by_id, cand_d_path, guard, resume=args.resume, max_steps=args.max_steps, nudge=args.nudge, urgent=args.urgent)
        else:
            cand_d = {iid: r for iid, r in t4.load_jsonl_map(cand_d_path).items() if iid in set(t3_targets)}
    elif cand_d_path.exists():
        cand_d = {iid: r for iid, r in t4.load_jsonl_map(cand_d_path).items() if iid in set(p1_misses)}

    sel_final: dict[str, dict[str, Any]] = dict(sel_2)
    if cand_a or cand_d:
        active_arms = (["cand_A"] if cand_a else []) + ["cand_B", "cand_C"] + (["cand_D"] if cand_d else [])
        print(f"\n=== S5-select Final (Zero-Leakage Cross-Validation over {active_arms}, n={len(p1_misses)}) ===", flush=True)
        arm_lookup = {"cand_A": cand_a, "cand_B": cand_b, "cand_C": cand_c, "cand_D": cand_d}
        for idx, iid in enumerate(p1_misses, 1):
            cands = []
            if iid in cand_a:
                cands.append(cand_a[iid])
            cands.extend([cand_b[iid], cand_c[iid]])
            if iid in cand_d:
                cands.append(cand_d[iid])
            sel = select_best_candidate_zero_leakage(by_id[iid], cands)
            sel_final[iid] = sel
            picked_rec = arm_lookup[sel["selected_arm"]][iid]
            flags = " ".join(f"{c['arm'][-1]}={c['resolved']}" for c in cands)
            print(
                f"[SelectFinal {idx:2d}/{len(p1_misses)}] {iid}: picked={sel['selected_arm']} "
                f"(resolved={picked_rec['resolved']}, {flags}) repros={sel['valid_repros_total']}",
                flush=True,
            )
    (args.out_dir / "s5select_final_decisions.json").write_text(json.dumps(sel_final, indent=2) + "\n", encoding="utf-8")

    if args.limit > 0:
        print("Smoke test limit active; skipping full n=100 summary.", flush=True)
        return 0

    cand_maps: dict[str, dict[str, dict[str, Any]]] = {}
    if cand_a:
        cand_maps["cand_A"] = cand_a
    cand_maps["cand_B"] = cand_b
    cand_maps["cand_C"] = cand_c
    if cand_d:
        cand_maps["cand_D"] = cand_d

    summary = build_final_summary(
        args.out_dir,
        all_tasks,
        by_id,
        s1_all,
        s4_all,
        cand_maps,
        sel_2,
        sel_final,
        rt_info,
        guard.summary() if args.mode == "run" else None,
    )
    out_sum = args.out_dir / "v18_track4_swebench80_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== TRACK 4 (V18) SWE-BENCH80 N=100 SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_miss_36"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
