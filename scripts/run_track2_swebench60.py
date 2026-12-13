#!/usr/bin/env python3
"""
Track B — SWE-bench Verified 60%+ Push (Arms S1-v2 & S4) on Promoted Daily Runtime.

Targeted refinements derived directly from Track 1 Arm S1's 22 misses (28/50 = 56.0%):
  - Arm S1-v2 (`minimal 0.1`, all 50 tasks):
      1. Preserves S1's winning early edit nudge at step 16 (prevents Parkinson's drift)
         while extending max_steps 28 -> 40 (+12 post-edit test & debug turns).
      2. Adds a second urgency nudge at step 26 (if still unedited) plus a one-line
         post-edit verification nudge when the first patch is detected.
      3. Adds a clean-test-tree guard in the system prompt + live `git diff --name-only`
         warning whenever any tracked test file (`tests/` or `test_*.py`) is modified,
         preventing `test_patch_apply_failed` collisions.
      4. Tracks edits via both `edit_file` and `git status --porcelain` / `git diff`.
  - Arm S4 (`high 0.9`, max_steps=40, ONLY on S1-v2 unresolved tasks):
      Targeted high-reasoning escalation via real Hermes `baki-inkling-budget` middleware
      (`2048` tool / `4096` planning budget, `temp=0.6`, `top_p=0.95`).

Results staged under `/home/asens/.gemini/antigravity/scratch/inkling2-v15-staging/stage_swebench60/`.
Uses isolated ephemeral sandboxes under `/tmp/baki_swebench_sandboxes/` (always cleaned up in `finally:`).
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

# Wire real Hermes runtime + installed baki-inkling-budget middleware plugin
sys.path.insert(0, "/home/asens/.hermes/hermes-agent")
import hermes_bootstrap  # noqa: E402, F401

os.environ.setdefault("HERMES_HOME", "/home/asens/.hermes")
from hermes_cli.middleware import apply_llm_request_middleware  # noqa: E402

sys.path.insert(0, "/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/scripts")
import prepare_swebench_sandboxes as prep  # noqa: E402

KIT = Path("/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit")
WORK = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work")
MANIFEST_PATH = WORK / "swebench_verified_50_manifest.json"
STAGE_G2_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/results/stageG2")
TRACK1_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v14-staging/stage_scaffolding")
OUT_DIR = Path("/home/asens/.gemini/antigravity/scratch/inkling2-v15-staging/stage_swebench60")
BASE_URL = "http://127.0.0.1:8091/v1"
MODEL = "Inkling-2-Mini-GSQ-RCO-IQ3_S"

SYSTEM_PROMPT_V2 = (
    "You are an expert software engineer fixing a real bug in a Python repository. "
    "You have five tools: list_dir, read_file, search_code, edit_file, and run_shell. "
    "Workflow: "
    "(1) Use list_dir and search_code to locate relevant files quickly, then read_file on targeted line ranges; "
    "(2) Reproduce the bug with run_shell (`python -c ...` or a scratch script in `/tmp/`); "
    "(3) Make a minimal, clean fix to source files using edit_file (prefer edit_file over sed/python-in-place for clean diffs); "
    "(4) NEVER modify existing tracked test files under `tests/` or `test_*.py` — keep tracked test files untouched so official evaluation tests apply cleanly (run scratch verification via `python -c` or `/tmp/`); "
    "(5) After editing, ALWAYS run a focused reproduction and relevant existing tests via run_shell to verify your fix and check for regressions before finishing; "
    "(6) Monitor your remaining step budget shown at the end of tool outputs; once verified, stop calling tools and summarize your fix concisely."
)

CODING_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and subdirectories in the repository (fast alternative to ls/find).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path inside the repository (default '.')."},
                    "pattern": {"type": "string", "description": "Optional filename glob filter, e.g. '*matrix*.py' (default '')."},
                    "max_depth": {"type": "integer", "description": "Directory traversal depth 1..4 (default 2)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of lines from a file inside the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file inside the repository."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default start_line + 199, max 250 lines)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search repository files for a text substring or regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text or regex pattern to search for."},
                    "path": {"type": "string", "description": "Optional relative subdirectory or file to scope search (default '.')."},
                    "is_regex": {"type": "boolean", "description": "Treat query as regex if true (default false)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique string in a repository source file with new_str. Prefer edit_file over shell edits. Do not modify tracked test files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "old_str": {"type": "string", "description": "Exact existing substring to replace (must appear once)."},
                    "new_str": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command inside the isolated repository sandbox (pytest, python -c, git diff, etc.). Timeout 45s.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute inside the sandbox root."},
                },
                "required": ["command"],
            },
        },
    },
]


def detect_runtime_info() -> dict[str, Any]:
    env_link = KIT / "config" / "daily_hermes_default.env"
    info: dict[str, Any] = {
        "daily_env_target": str(env_link.resolve()) if env_link.exists() else None,
        "llama_cpp_commit": None,
        "server_bin": None,
    }
    if env_link.exists():
        for ln in env_link.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("LLAMA_CPP_COMMIT="):
                info["llama_cpp_commit"] = ln.split("=", 1)[1].strip().strip('"')
            elif ln.startswith("SERVER_BIN="):
                info["server_bin"] = ln.split("=", 1)[1].strip().strip('"')
    return info


class SyncGpuGuard:
    """BakiGpuGuard thermal/VRAM monitor (card1: pause >=89C junction / >=92C mem, abort >=98C)."""

    def __init__(
        self,
        card_index: int = 1,
        junction_pause_c: float = 89.0,
        junction_abort_c: float = 98.0,
        mem_pause_c: float = 92.0,
        *,
        dev_path: str | None = None,
        expected_pci_slot: str | None = None,
        min_vram_free_mib: float | None = None,
        poll_interval_s: float = 3.0,
        max_cooldown_s: float = 300.0,
    ):
        self.dev = dev_path if dev_path is not None else f"/sys/class/drm/card{card_index}/device"
        self.expected_pci_slot = expected_pci_slot
        self.min_vram_free_mib_gate = min_vram_free_mib
        self.poll_interval_s = max(0.001, float(poll_interval_s))
        self.max_cooldown_s = max(0.01, float(max_cooldown_s))
        self.junction_pause_c = junction_pause_c
        self.junction_abort_c = junction_abort_c
        self.mem_pause_c = mem_pause_c
        self.thermal_pauses = 0
        self.thermal_pause_total_s = 0.0
        self.peak_junction_c = 0.0
        self.peak_mem_c = 0.0
        self.min_vram_free_mib = 1e9
        self.power_samples: list[float] = []

    def _ri(self, p: str) -> int | None:
        try:
            return int(Path(p).read_text().strip())
        except OSError:
            return None

    def verify_device_identity(self) -> str | None:
        if not self.expected_pci_slot:
            return None
        uevent_p = Path(self.dev) / "uevent"
        try:
            txt = uevent_p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise RuntimeError(f"GPU IDENTITY CHECK FAILED: cannot read {uevent_p}: {exc}") from exc
        pci_slot = None
        for ln in txt.splitlines():
            if ln.startswith("PCI_SLOT_NAME="):
                pci_slot = ln.split("=", 1)[1].strip()
                break
        if pci_slot != self.expected_pci_slot:
            raise RuntimeError(
                f"GPU IDENTITY MISMATCH: expected PCI {self.expected_pci_slot!r}, got {pci_slot!r} at {self.dev}"
            )
        return pci_slot

    def snap(self) -> dict[str, Any]:
        used = self._ri(f"{self.dev}/mem_info_vram_used")
        total = self._ri(f"{self.dev}/mem_info_vram_total")
        j_c = m_c = None
        for lp in sorted(glob.glob(f"{self.dev}/hwmon/hwmon*/temp*_label")):
            try:
                lbl = Path(lp).read_text().strip().lower()
                v = self._ri(lp.replace("_label", "_input"))
                if v is not None:
                    if lbl == "junction":
                        j_c = round(v / 1000.0, 1)
                    elif lbl == "mem":
                        m_c = round(v / 1000.0, 1)
            except OSError:
                pass
        pw = None
        for pp in sorted(glob.glob(f"{self.dev}/hwmon/hwmon*/power1_average")) + sorted(glob.glob(f"{self.dev}/hwmon/hwmon*/power1_input")):
            v = self._ri(pp)
            if v is not None and v > 0:
                pw = round(v / 1_000_000.0, 2)
                break
        free_mib = round((total - used) / 1048576.0, 2) if (used is not None and total is not None) else None
        if j_c is not None and j_c > self.peak_junction_c:
            self.peak_junction_c = j_c
        if m_c is not None and m_c > self.peak_mem_c:
            self.peak_mem_c = m_c
        if free_mib is not None and free_mib < self.min_vram_free_mib:
            self.min_vram_free_mib = free_mib
        if pw is not None:
            self.power_samples.append(pw)
        return {
            "vram_free_mib": free_mib,
            "junction_c": j_c,
            "mem_c": m_c,
            "power_w": pw,
        }

    def _validate_telemetry(self, s: dict[str, Any], *, context: str = "preflight") -> None:
        missing = [k for k in ("junction_c", "mem_c", "vram_free_mib") if s.get(k) is None]
        if missing:
            raise RuntimeError(f"GPU TELEMETRY MISSING ({context}): missing {', '.join(missing)} on {self.dev}")
        if s["junction_c"] >= self.junction_abort_c:
            raise RuntimeError(f"GPU THERMAL ABORT ({context}): junction={s['junction_c']}C >= {self.junction_abort_c}C")
        if self.min_vram_free_mib_gate is not None and s["vram_free_mib"] < self.min_vram_free_mib_gate:
            raise RuntimeError(
                f"GPU VRAM RESERVE VIOLATION ({context}): free={s['vram_free_mib']} MiB < {self.min_vram_free_mib_gate} MiB"
            )

    def wait_if_hot(self) -> dict[str, Any]:
        self.verify_device_identity()
        s = self.snap()
        self._validate_telemetry(s, context="preflight")
        if s["junction_c"] >= self.junction_pause_c or s["mem_c"] >= self.mem_pause_c:
            self.thermal_pauses += 1
            t0 = time.monotonic()
            while True:
                time.sleep(self.poll_interval_s)
                s = self.snap()
                # Missing sensors during cooldown MUST fail closed, never signal recovery
                self._validate_telemetry(s, context="cooldown")
                j_ok = s["junction_c"] <= (self.junction_pause_c - 6.0)
                m_ok = s["mem_c"] <= (self.mem_pause_c - 6.0)
                if j_ok and m_ok:
                    break
                if (time.monotonic() - t0) >= self.max_cooldown_s:
                    raise RuntimeError(
                        f"GPU COOLDOWN TIMEOUT after {self.max_cooldown_s:.1f}s "
                        f"(junction={s['junction_c']}C, mem={s['mem_c']}C)"
                    )
            self.thermal_pause_total_s += time.monotonic() - t0
        return s

    def summary(self) -> dict[str, Any]:
        return {
            "peak_junction_c": round(self.peak_junction_c, 1),
            "peak_mem_c": round(self.peak_mem_c, 1),
            "min_vram_free_mib": round(self.min_vram_free_mib, 2) if self.min_vram_free_mib < 1e8 else None,
            "mean_power_w": round(sum(self.power_samples) / len(self.power_samples), 2) if self.power_samples else None,
            "thermal_pauses": self.thermal_pauses,
            "thermal_pause_total_s": round(self.thermal_pause_total_s, 1),
        }


def _is_tracked_test_file(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    parts = norm.split("/")
    fname = parts[-1] if parts else ""
    if any(p in ("tests", "test", "testing") for p in parts[:-1]):
        return True
    if fname.startswith("test_") and fname.endswith(".py"):
        return True
    if fname.endswith("_test.py"):
        return True
    return False


class IsolatedRepoSandbox:
    """Strictly isolated single-issue sandbox with 5 coding tools + clean-test-tree inspection."""

    BLOCKED_PATTERNS = ("9119", "8091", "/home/asens", "curl ", "wget ", "ssh ", "scp ", "rm -rf /", "sudo ")

    def __init__(self, repo_key: str, base_commit: str, instance_id: str) -> None:
        self.repo_key = repo_key
        self.base_commit = base_commit
        self.instance_id = instance_id
        sb_parent = Path("/tmp/baki_swebench_sandboxes")
        sb_parent.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix=f"{instance_id}_", dir=str(sb_parent)))
        self.scratch_dir = Path(tempfile.mkdtemp(prefix=f"{instance_id}_scratch_", dir=str(sb_parent)))
        prep.export_clean_sandbox(repo_key, base_commit, self.root)

    def cleanup(self) -> None:
        for path in (self.root, self.scratch_dir):
            if not path.exists():
                continue
            try:
                shutil.rmtree(path)
            except OSError:
                subprocess.run(["chmod", "-R", "u+w", str(path)], capture_output=True)
                shutil.rmtree(path, ignore_errors=True)

    def _safe_path(self, rel: str) -> Path:
        rel = rel.lstrip("/") if rel.startswith("/") and not rel.startswith(str(self.root)) else rel
        p = (self.root / rel).resolve()
        rr = self.root.resolve()
        if rr not in p.parents and p != rr:
            raise ValueError(f"Path escapes sandbox: {rel}")
        return p

    def list_dir(self, path: str = ".", pattern: str = "", max_depth: int = 2) -> str:
        try:
            base = self._safe_path(path or ".")
        except ValueError as e:
            return f"ERROR: {e}"
        if not base.exists():
            return f"ERROR: path not found: {path}"
        if base.is_file():
            return f"FILE: {path}"
        try:
            depth_cap = max(1, min(4, int(max_depth or 2)))
        except (TypeError, ValueError):
            depth_cap = 2
        pat = (pattern or "").strip()
        rr = self.root.resolve()
        entries: list[str] = []
        base_depth = len(base.parts)
        for cur_root, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in (".git", "__pycache__", ".pytest_cache", ".mypy_cache"))
            cur_p = Path(cur_root)
            rel_depth = len(cur_p.parts) - base_depth
            if rel_depth >= depth_cap:
                dirnames[:] = []
            for d in dirnames:
                rel = str((cur_p / d).relative_to(rr)) + "/"
                if not pat or fnmatch.fnmatch(d, pat) or fnmatch.fnmatch(rel, pat):
                    entries.append(rel)
            for fn in sorted(filenames):
                if fn.endswith(".pyc"):
                    continue
                rel = str((cur_p / fn).relative_to(rr))
                if not pat or fnmatch.fnmatch(fn, pat) or fnmatch.fnmatch(rel, pat):
                    entries.append(rel)
            if len(entries) >= 300:
                break
        if not entries:
            return f"NO ENTRIES in {path!r}" + (f" matching {pat!r}" if pat else "")
        shown = entries[:120]
        out = "\n".join(shown)
        if len(entries) > 120:
            out += f"\n... ({len(entries) - 120}+ more entries truncated; narrow path or pattern)"
        if len(out) > 4000:
            out = out[:4000] + "\n...[truncated]"
        return out

    def read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        try:
            p = self._safe_path(path)
        except ValueError as e:
            return f"ERROR: {e}"
        if not p.is_file():
            return f"ERROR: file not found: {path}"
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as e:
            return f"ERROR: {e}"
        s = max(1, int(start_line or 1))
        e = min(len(lines), int(end_line) if end_line else s + 199)
        if e - s > 249:
            e = s + 249
        body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
        if len(body) > 9000:
            body = body[:9000] + "\n...[truncated]"
        return f"FILE {path} (lines {s}-{e} of {len(lines)}):\n{body}"

    def search_code(self, query: str, path: str = ".", is_regex: bool = False) -> str:
        if not query:
            return "ERROR: empty query"
        try:
            base = self._safe_path(path or ".")
        except ValueError as e:
            return f"ERROR: {e}"
        if not base.exists():
            return f"ERROR: path not found: {path}"
        cmd = ["grep", "-rnI", "--exclude-dir=.git", "--exclude-dir=__pycache__"]
        cmd.append("-E" if is_regex else "-F")
        cmd.extend([query, str(base)])
        try:
            proc = subprocess.run(cmd, cwd=str(self.root), capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return "ERROR: search timed out"
        lines = proc.stdout.splitlines()
        if not lines:
            return f"NO MATCHES for {query!r} in {path}"
        rr = str(self.root.resolve()) + "/"
        cleaned = [ln.replace(rr, "") for ln in lines[:60]]
        out = "\n".join(cleaned)
        if len(lines) > 60:
            out += f"\n... ({len(lines) - 60} more matches truncated)"
        if len(out) > 4000:
            out = out[:4000] + "\n...[truncated]"
        return out

    def edit_file(self, path: str, old_str: str, new_str: str) -> str:
        try:
            p = self._safe_path(path)
        except ValueError as e:
            return f"ERROR: {e}"
        if old_str == "":
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(new_str, encoding="utf-8")
            return f"OK: wrote new file {path} ({len(new_str)} chars)"
        if not p.is_file():
            return f"ERROR: file not found: {path}"
        txt = p.read_text(encoding="utf-8", errors="replace")
        cnt = txt.count(old_str)
        if cnt == 0:
            return f"ERROR: old_str not found in {path}. Read the file lines carefully and match exact indentation."
        if cnt > 1:
            return f"ERROR: old_str matched {cnt} times in {path}. Include more surrounding context so it matches uniquely."
        p.write_text(txt.replace(old_str, new_str, 1), encoding="utf-8")
        return f"OK: edited {path}"

    def run_shell(self, command: str, timeout_s: int = 45) -> str:
        for bad in self.BLOCKED_PATTERNS:
            if bad in command:
                return f"ERROR: command blocked by sandbox policy ({bad!r})"
        vbin = prep.VENVS / self.repo_key / "bin"
        src_root = self.root / "src" if (self.root / "src").is_dir() and self.repo_key in ("pytest", "flask") else self.root
        env = {
            "PATH": f"{vbin}:/usr/bin:/bin",
            "PYTHONPATH": f"{src_root}:{self.root}",
            "HOME": str(self.scratch_dir),
            "TMPDIR": str(self.scratch_dir),
            "TEMP": str(self.scratch_dir),
            "TMP": str(self.scratch_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "LANG": "C.UTF-8",
        }
        proc = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(self.root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
            out = (stdout + "\n" + stderr).strip()
            if len(out) > 4000:
                out = out[:1800] + "\n...[middle truncated]...\n" + out[-1800:]
            return f"EXIT_CODE={proc.returncode}\n{out}"
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
            return f"ERROR: shell command timed out after {timeout_s}s"

    def dispatch(self, name: str, args: dict[str, Any]) -> str:
        if name == "list_dir":
            return self.list_dir(str(args.get("path", ".")), str(args.get("pattern", "")), args.get("max_depth", 2))
        if name == "read_file":
            return self.read_file(str(args.get("path", "")), args.get("start_line", 1), args.get("end_line"))
        if name == "search_code":
            return self.search_code(str(args.get("query", "")), str(args.get("path", ".")), bool(args.get("is_regex", False)))
        if name == "edit_file":
            return self.edit_file(str(args.get("path", "")), str(args.get("old_str", "")), str(args.get("new_str", "")))
        if name == "run_shell":
            return self.run_shell(str(args.get("command", "")))
        return f"ERROR: unknown tool {name}"

    @staticmethod
    def _is_scratch_untracked_file(rel: str) -> bool:
        norm = rel.replace("\\", "/").lstrip("./")
        parts = norm.split("/")
        fname = parts[-1] if parts else ""
        if any(p in ("__pycache__", ".pytest_cache", ".mypy_cache", ".git") for p in parts):
            return True
        if fname.endswith((".pyc", ".pyo")):
            return True
        if "/" not in norm and (
            "repro" in fname.lower()
            or fname.startswith(("_baki_tmp_", "check_", "verify_"))
        ):
            return True
        return False

    def _build_disposable_index(self) -> tuple[Path, dict[str, str]]:
        """Build a disposable git index containing staged, unstaged, and allowed new source files."""
        idx_path = self.scratch_dir / ".baki_patch_index"
        if idx_path.exists():
            idx_path.unlink()
        env = os.environ.copy()
        env["GIT_INDEX_FILE"] = str(idx_path)
        subprocess.run(["git", "read-tree", "HEAD"], cwd=str(self.root), env=env, check=True, capture_output=True, timeout=15)
        # Update all tracked modifications (staged or unstaged) against working tree
        subprocess.run(["git", "add", "-u"], cwd=str(self.root), env=env, check=True, capture_output=True, timeout=15)
        # Include newly created non-scratch files (so new source files are captured in full diffs)
        ls_p = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=str(self.root),
            capture_output=True,
            text=True,
            timeout=15,
        )
        new_files = [
            ln.strip()
            for ln in ls_p.stdout.splitlines()
            if ln.strip() and not self._is_scratch_untracked_file(ln.strip())
        ]
        if new_files:
            subprocess.run(["git", "add", "--", *new_files], cwd=str(self.root), env=env, check=True, capture_output=True, timeout=15)
        return idx_path, env

    def modified_tracked_files(self) -> list[str]:
        idx_path, env = self._build_disposable_index()
        try:
            p = subprocess.run(
                ["git", "diff", "--cached", "--name-only", "HEAD"],
                cwd=str(self.root),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
        finally:
            if idx_path.exists():
                idx_path.unlink()

    def has_any_working_diff(self) -> bool:
        return bool(self.modified_tracked_files())

    def extract_patch(self) -> str:
        idx_path, env = self._build_disposable_index()
        try:
            p = subprocess.run(
                ["git", "diff", "--cached", "HEAD"],
                cwd=str(self.root),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return p.stdout
        finally:
            if idx_path.exists():
                idx_path.unlink()


def post_via_hermes_middleware(
    payload: dict[str, Any],
    effort: str,
    *,
    session_id: str,
    step_idx: int,
) -> tuple[dict[str, Any] | None, int, str | None, dict[str, Any]]:
    """Run REAL Hermes `baki-inkling-budget` middleware then POST to promoted daily `:8091`."""
    req_in = dict(payload)
    req_in["reasoning_effort"] = effort
    mw_out = apply_llm_request_middleware(
        req_in,
        task_id=session_id,
        turn_id=f"step_{step_idx}",
        api_request_id=f"{session_id}_{step_idx}",
        session_id=session_id,
        platform="baki_swebench_track2",
        model=MODEL,
        provider="custom",
        base_url=BASE_URL,
        api_mode="chat_completions",
        api_call_count=step_idx,
    )
    wire = dict(mw_out.payload)
    extra = wire.pop("extra_body", None)
    if isinstance(extra, dict):
        wire.update(extra)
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
            f"{BASE_URL}/chat/completions",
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


def grade_patch_clean(task: dict[str, Any], model_patch: str) -> dict[str, Any]:
    if not model_patch.strip():
        return {
            "resolved": False,
            "reason": "empty_patch",
            "f2p_pass": 0,
            "f2p_total": len(task["FAIL_TO_PASS"]),
            "p2p_pass": 0,
            "p2p_total": len(task["PASS_TO_PASS"]),
        }
    td = Path(tempfile.mkdtemp(prefix=f"baki_grade_{task['instance_id']}_", dir="/tmp/baki_swebench_sandboxes"))
    try:
        prep.export_clean_sandbox(task["repo_key"], task["base_commit"], td)
        ok_mp, msg_mp = prep.apply_patch_str(td, model_patch)
        if not ok_mp:
            return {
                "resolved": False,
                "reason": f"model_patch_apply_failed:{msg_mp[:120]}",
                "f2p_pass": 0,
                "f2p_total": len(task["FAIL_TO_PASS"]),
                "p2p_pass": 0,
                "p2p_total": len(task["PASS_TO_PASS"]),
            }
        ok_tp, msg_tp = prep.apply_patch_str(td, task["test_patch"])
        if not ok_tp:
            return {
                "resolved": False,
                "reason": f"test_patch_apply_failed:{msg_tp[:120]}",
                "f2p_pass": 0,
                "f2p_total": len(task["FAIL_TO_PASS"]),
                "p2p_pass": 0,
                "p2p_total": len(task["PASS_TO_PASS"]),
            }
        res = prep.run_official_tests(task["repo"], td, task["test_patch"], task["FAIL_TO_PASS"], task["PASS_TO_PASS"], timeout_s=120)
        return {
            "resolved": bool(res.get("resolved", False)),
            "reason": "resolved" if res.get("resolved") else (res.get("error") or "tests_failed"),
            "f2p_pass": res.get("f2p_pass", 0),
            "f2p_total": res.get("f2p_total", len(task["FAIL_TO_PASS"])),
            "p2p_pass": res.get("p2p_pass", 0),
            "p2p_total": res.get("p2p_total", len(task["PASS_TO_PASS"])),
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)


def run_one_issue(
    task: dict[str, Any],
    *,
    arm: str,
    effort: str,
    max_steps: int,
    nudge_step: int,
    urgent_step: int,
    guard: SyncGpuGuard,
) -> dict[str, Any]:
    iid = task["instance_id"]
    t0 = time.monotonic()
    sb = IsolatedRepoSandbox(task["repo_key"], task["base_commit"], iid)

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
        "Please investigate the codebase, implement a clean minimal fix to source files "
        "(without modifying existing tracked test files), and verify with focused tests."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT_V2},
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
                "model": MODEL,
                "messages": messages,
                "tools": CODING_TOOLS,
                "tool_choice": "auto",
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 40,
                "seed": 42 + step,
                "max_tokens": 3584,
            }
            data, code, err, mw_meta = post_via_hermes_middleware(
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
                    res_str = sb.dispatch(fn_name, parsed)
                    if fn_name == "edit_file" and res_str.startswith("OK:"):
                        if not has_edited:
                            has_edited = True
                            first_edit_step = step

                footer = f"\n[Step {step}/{max_steps} | remaining: {remaining}]"
                is_last_tc = (tc_idx == len(tcs) - 1)
                if is_last_tc:
                    # Check actual git tracked diff accurately (handles both edit_file and run_shell edits)
                    mod_files = sb.modified_tracked_files()
                    has_tracked_diff = bool(mod_files)
                    if has_tracked_diff and not has_edited:
                        has_edited = True
                        first_edit_step = step

                    # Clean-test-tree guard: warn if any tracked test file is modified
                    bad_test_files = [f for f in mod_files if _is_tracked_test_file(f)]
                    if bad_test_files:
                        test_tree_warn_count += 1
                        listed = ", ".join(bad_test_files[:4])
                        footer += (
                            f"\n[Test-Tree Guard] Tracked test file(s) modified ({listed}). "
                            f"Revert them with `git checkout -- {' '.join(bad_test_files[:4])}` and run scratch checks via `python -c` or `/tmp/` so official test patches apply cleanly."
                        )

                    # One-line post-edit verification nudge on first detected patch
                    if has_tracked_diff and (not post_edit_verify_nudged) and remaining > 0:
                        post_edit_verify_nudged = True
                        footer += (
                            "\nPatch detected — run a focused reproduction & related test subset via run_shell, "
                            "and do not modify existing tracked test files."
                        )
                    elif (not has_tracked_diff) and remaining > 0:
                        # Escalating two-stage unedited nudges: step 16 (S1) and step 26 (urgent)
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

                    # Context warning at 72K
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

        model_patch = sb.extract_patch()
    finally:
        sb.cleanup()

    wall_s = round(time.monotonic() - t0, 2)
    grade = grade_patch_clean(task, model_patch)

    mean_pw = round(sum(power_samples) / len(power_samples), 2) if power_samples else None
    est_energy_j = round(mean_pw * wall_s, 1) if mean_pw is not None else None
    tg_tok_s = round(sum_pred_n / (sum_pred_ms / 1000.0), 2) if sum_pred_ms > 0 else None
    cache_hit = round(sum_cache_n / max(1, sum_cache_n + sum_prompt_n), 4)
    dspark_acc = round(sum_draft_acc / sum_draft_n, 4) if sum_draft_n > 0 else None

    return {
        "arm": arm,
        "instance_id": iid,
        "repo": task["repo"],
        "difficulty": task["difficulty"],
        "effort": effort,
        "max_steps": max_steps,
        "nudge_step": nudge_step,
        "urgent_step": urgent_step,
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


def load_done(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["instance_id"]] = r
    return out


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def paired_compare(base_map: dict[str, bool], cand_map: dict[str, bool], ids: list[str]) -> dict[str, Any]:
    both_pass = sum(1 for i in ids if base_map.get(i) and cand_map.get(i))
    gained = [i for i in ids if (not base_map.get(i)) and cand_map.get(i)]
    lost = [i for i in ids if base_map.get(i) and (not cand_map.get(i))]
    both_fail = sum(1 for i in ids if (not base_map.get(i)) and (not cand_map.get(i)))
    base_n = sum(1 for i in ids if base_map.get(i))
    cand_n = sum(1 for i in ids if cand_map.get(i))
    return {
        "n": len(ids),
        "base_resolved": base_n,
        "cand_resolved": cand_n,
        "delta_resolved": cand_n - base_n,
        "delta_pp": round(100.0 * (cand_n - base_n) / max(1, len(ids)), 2),
        "both_pass": both_pass,
        "gained": len(gained),
        "lost": len(lost),
        "both_fail": both_fail,
        "mcnemar_exact_p": mcnemar_exact_p(len(gained), len(lost)),
        "gained_ids": gained,
        "lost_ids": lost,
    }


def classify_s1_miss_bucket(r: dict[str, Any]) -> str:
    if r.get("resolved"):
        return "resolved"
    reason = str((r.get("grade") or {}).get("reason", ""))
    if "test_patch_apply_failed" in reason:
        return "test_patch_apply_failed"
    if reason == "empty_patch":
        return "empty_patch_capped" if r.get("hit_step_cap") else "empty_patch_early"
    if r.get("hit_step_cap"):
        return "tests_failed_capped"
    return "tests_failed_early"


def summarize_arm(recs: list[dict[str, Any]], guard_summary: dict[str, Any]) -> dict[str, Any]:
    n = len(recs)
    resolved = sum(1 for r in recs if r.get("resolved"))
    empty_patch = sum(1 for r in recs if (r.get("grade") or {}).get("reason") == "empty_patch")
    nonempty = n - empty_patch
    nonempty_prec = round(resolved / max(1, nonempty), 4) if nonempty else 0.0
    hit_cap = sum(1 for r in recs if r.get("hit_step_cap"))
    test_conflicts = sum(1 for r in recs if "test_patch_apply_failed" in str((r.get("grade") or {}).get("reason", "")))
    first_edits = [r["first_edit_step"] for r in recs if r.get("first_edit_step") is not None]
    sum_pn = sum((r.get("timings") or {}).get("sum_prompt_n", 0) for r in recs)
    sum_cn = sum((r.get("timings") or {}).get("sum_cache_n", 0) for r in recs)
    sum_pred = sum((r.get("timings") or {}).get("predicted_n", 0) for r in recs)
    sum_pred_ms = sum((r.get("timings") or {}).get("predicted_ms", 0.0) for r in recs)
    sum_dn = sum((r.get("timings") or {}).get("draft_n", 0) for r in recs)
    sum_da = sum((r.get("timings") or {}).get("draft_n_accepted", 0) for r in recs)
    energies = [(r.get("gpu") or {}).get("est_energy_j") for r in recs if (r.get("gpu") or {}).get("est_energy_j") is not None]
    vrams = [(r.get("gpu") or {}).get("min_vram_free_mib") for r in recs if (r.get("gpu") or {}).get("min_vram_free_mib") is not None]
    tool_totals: Counter[str] = Counter()
    for r in recs:
        for k, v in (r.get("tool_counts") or {}).items():
            tool_totals[k] += int(v)
    by_repo = {}
    for repo in sorted({r["repo"] for r in recs}):
        sub = [r for r in recs if r["repo"] == repo]
        by_repo[repo] = {
            "resolved": sum(1 for x in sub if x["resolved"]),
            "empty_patch": sum(1 for x in sub if (x.get("grade") or {}).get("reason") == "empty_patch"),
            "n": len(sub),
        }
    by_diff = {}
    for d in sorted({r["difficulty"] for r in recs}):
        sub = [r for r in recs if r["difficulty"] == d]
        by_diff[d] = {
            "resolved": sum(1 for x in sub if x["resolved"]),
            "empty_patch": sum(1 for x in sub if (x.get("grade") or {}).get("reason") == "empty_patch"),
            "n": len(sub),
        }
    total_j = round(sum(energies), 1) if energies else None
    return {
        "n": n,
        "resolved": resolved,
        "resolved_rate": round(resolved / max(1, n), 4),
        "empty_patch": empty_patch,
        "nonempty_patches": nonempty,
        "patch_precision": nonempty_prec,
        "hit_step_cap": hit_cap,
        "test_patch_conflicts": test_conflicts,
        "test_tree_warns_total": sum(int(r.get("test_tree_warn_count") or 0) for r in recs),
        "urgent_nudges_total": sum(int(r.get("urgent_nudge_count") or 0) for r in recs),
        "mean_first_edit_step": round(sum(first_edits) / len(first_edits), 2) if first_edits else None,
        "mean_steps": round(sum(r["steps"] for r in recs) / max(1, n), 2),
        "mean_tool_calls": round(sum(r["tool_calls"] for r in recs) / max(1, n), 2),
        "tool_counts_total": dict(tool_totals),
        "max_prompt_tokens_peak": max(((r.get("timings") or {}).get("max_prompt_tokens", 0) for r in recs), default=0),
        "context_warned_count": sum(1 for r in recs if r.get("context_warned")),
        "context_capped_count": sum(1 for r in recs if r.get("context_capped")),
        "mean_wall_s": round(sum(r["wall_s"] for r in recs) / max(1, n), 2),
        "total_wall_s": round(sum(r["wall_s"] for r in recs), 1),
        "prefix_cache_hit_ratio": round(sum_cn / max(1, sum_cn + sum_pn), 4),
        "mean_tg_tok_s": round(sum_pred / (sum_pred_ms / 1000.0), 2) if sum_pred_ms > 0 else None,
        "dspark_acceptance_rate": round(sum_da / sum_dn, 4) if sum_dn > 0 else None,
        "mean_joules_per_issue": round(sum(energies) / len(energies), 1) if energies else None,
        "total_joules": total_j,
        "kj_per_solve": round((total_j / 1000.0) / resolved, 2) if (total_j and resolved) else None,
        "min_vram_free_mib": round(min(vrams), 2) if vrams else None,
        "http_500_total": sum(int(r.get("http_500_count") or 0) for r in recs),
        "json_parse_errors_total": sum(int(r.get("json_parse_errors") or 0) for r in recs),
        "by_repo": by_repo,
        "by_difficulty": by_diff,
        "gpu_guard": guard_summary,
    }


def run_arm_loop(
    *,
    arm: str,
    tasks: list[dict[str, Any]],
    out_jsonl: Path,
    effort: str,
    max_steps: int,
    nudge_step: int,
    urgent_step: int,
    guard: SyncGpuGuard,
) -> dict[str, dict[str, Any]]:
    done = load_done(out_jsonl)
    print(f"\n[Track B Arm {arm.upper()}] effort={effort} max_steps={max_steps} nudge@{nudge_step}/{urgent_step} total={len(tasks)} resumed={len(done)}", flush=True)
    for idx, t in enumerate(tasks, 1):
        iid = t["instance_id"]
        if iid in done:
            continue
        rec = run_one_issue(
            t,
            arm=arm,
            effort=effort,
            max_steps=max_steps,
            nudge_step=nudge_step,
            urgent_step=urgent_step,
            guard=guard,
        )
        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        done[iid] = rec
        res_cnt = sum(1 for x in done.values() if x.get("resolved"))
        emp_cnt = sum(1 for x in done.values() if (x.get("grade") or {}).get("reason") == "empty_patch")
        print(
            f"  [{arm.upper()} {idx:2d}/{len(tasks)}] {iid:30s} res={str(rec['resolved']):5s} "
            f"reason={rec['grade']['reason'][:18]:18s} steps={rec['steps']:2d} ed@{str(rec['first_edit_step']):>4s} "
            f"tw={rec['test_tree_warn_count']} pt={rec['timings']['max_prompt_tokens']:5d} wall={rec['wall_s']:5.1f}s "
            f"tg={rec['timings']['predicted_per_second']} vram={rec['gpu']['min_vram_free_mib']}MiB "
            f"| cum={res_cnt}/{len(done)} ({100.0*res_cnt/len(done):.1f}%) empty={emp_cnt}",
            flush=True,
        )
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["s1v2", "s4", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = manifest["tasks"]
    if args.limit:
        tasks = tasks[: args.limit]
    task_ids = [t["instance_id"] for t in tasks]

    s1v2_jsonl = OUT_DIR / "s1v2_minimal_40_earlynudge.jsonl"
    s4_jsonl = OUT_DIR / "s4_high_40_escalated.jsonl"
    sum_path = OUT_DIR / "track2_swebench60_summary.json"

    g1_sum: dict[str, Any] = {}
    g4_sum: dict[str, Any] = {}
    if args.arm in ("s1v2", "all"):
        g1 = SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)
        run_arm_loop(
            arm="s1v2",
            tasks=tasks,
            out_jsonl=s1v2_jsonl,
            effort="minimal",
            max_steps=40,
            nudge_step=16,
            urgent_step=26,
            guard=g1,
        )
        g1_sum = g1.summary()

    if args.arm in ("s4", "all"):
        done_s1v2 = load_done(s1v2_jsonl)
        unresolved = [t for t in tasks if not (done_s1v2.get(t["instance_id"]) or {}).get("resolved")]
        g4 = SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)
        run_arm_loop(
            arm="s4",
            tasks=unresolved,
            out_jsonl=s4_jsonl,
            effort="high",
            max_steps=40,
            nudge_step=16,
            urgent_step=26,
            guard=g4,
        )
        g4_sum = g4.summary()

    # Load baselines for paired McNemar & S1 failure-bucket conversion analysis
    g2_p1 = load_done(STAGE_G2_DIR / "swebench_v13_pass1_minimal.jsonl")
    g2_p2 = load_done(STAGE_G2_DIR / "swebench_v13_pass2_high_escalated.jsonl")
    done_s1 = load_done(TRACK1_DIR / "s1_minimal_28_nudge.jsonl")
    done_s2 = load_done(TRACK1_DIR / "s2_minimal_55_nudge.jsonl")
    done_s3 = load_done(TRACK1_DIR / "s3_high_55_escalated.jsonl")
    done_s1v2 = load_done(s1v2_jsonl)
    done_s4 = load_done(s4_jsonl)

    s1v2_list = [done_s1v2[i] for i in task_ids if i in done_s1v2]
    s4_list = [done_s4[i] for i in task_ids if i in done_s4]

    s1v2_sum = summarize_arm(s1v2_list, g1_sum) if s1v2_list else None
    s4_sum = summarize_arm(s4_list, g4_sum) if s4_list else None

    g2_p1_map = {i: bool((g2_p1.get(i) or {}).get("resolved")) for i in task_ids}
    g2_comb_map = {i: bool((g2_p1.get(i) or {}).get("resolved") or (g2_p2.get(i) or {}).get("resolved")) for i in task_ids}
    s1_map = {i: bool((done_s1.get(i) or {}).get("resolved")) for i in task_ids}
    s23_map = {i: bool((done_s2.get(i) or {}).get("resolved") or (done_s3.get(i) or {}).get("resolved")) for i in task_ids}
    s1v2_map = {i: bool((done_s1v2.get(i) or {}).get("resolved")) for i in task_ids}
    comb_map = {i: bool((done_s1v2.get(i) or {}).get("resolved") or (done_s4.get(i) or {}).get("resolved")) for i in task_ids}

    comb_resolved = sum(1 for i in task_ids if comb_map[i])
    s4_recovered = sum(1 for i in task_ids if (not s1v2_map[i]) and comb_map[i])
    comb_total_j = round(((s1v2_sum or {}).get("total_joules") or 0.0) + ((s4_sum or {}).get("total_joules") or 0.0), 1)

    # S1 failure-bucket conversion table
    bucket_conv: dict[str, dict[str, Any]] = {}
    for iid in task_ids:
        if iid not in done_s1:
            continue
        b = classify_s1_miss_bucket(done_s1[iid])
        ent = bucket_conv.setdefault(b, {"s1_count": 0, "s1v2_resolved": 0, "s1v2_plus_s4_resolved": 0, "converted_s1v2_ids": [], "converted_s4_ids": []})
        ent["s1_count"] += 1
        if s1v2_map[iid]:
            ent["s1v2_resolved"] += 1
            if b != "resolved":
                ent["converted_s1v2_ids"].append(iid)
        if comb_map[iid]:
            ent["s1v2_plus_s4_resolved"] += 1
            if (not s1v2_map[iid]) and b != "resolved":
                ent["converted_s4_ids"].append(iid)

    summary = {
        "runtime": detect_runtime_info(),
        "n_tasks": len(task_ids),
        "s1v2_minimal_40_earlynudge": s1v2_sum,
        "s4_high_40_escalated": s4_sum,
        "s1v2_plus_s4_combined": {
            "s1v2_resolved": (s1v2_sum or {}).get("resolved", 0),
            "s4_recovered": s4_recovered,
            "combined_resolved": comb_resolved,
            "combined_rate": round(comb_resolved / max(1, len(task_ids)), 4),
            "incremental_pp": round(100.0 * s4_recovered / max(1, len(task_ids)), 2),
            "total_energy_j": comb_total_j,
            "kj_per_solve": round((comb_total_j / 1000.0) / comb_resolved, 2) if comb_resolved else None,
        },
        "s1_failure_bucket_conversion": bucket_conv,
        "paired_mcnemar": {
            "s1v2_vs_g2_pass1": paired_compare(g2_p1_map, s1v2_map, task_ids) if len(s1v2_list) == len(task_ids) else None,
            "s1v2_vs_s1": paired_compare(s1_map, s1v2_map, task_ids) if len(s1v2_list) == len(task_ids) else None,
            "s1v2_s4_vs_g2_combined": paired_compare(g2_comb_map, comb_map, task_ids) if len(s1v2_list) == len(task_ids) else None,
            "s1v2_s4_vs_s1": paired_compare(s1_map, comb_map, task_ids) if len(s1v2_list) == len(task_ids) else None,
            "s1v2_s4_vs_s23": paired_compare(s23_map, comb_map, task_ids) if len(s1v2_list) == len(task_ids) else None,
        },
    }
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRACK B SUMMARY WRITTEN ===", sum_path, flush=True)
    if s1v2_sum:
        print(f"S1-v2: {s1v2_sum['resolved']}/{s1v2_sum['n']} ({s1v2_sum['resolved_rate']*100:.1f}%), empty={s1v2_sum['empty_patch']}, tg={s1v2_sum['mean_tg_tok_s']} tok/s", flush=True)
    if s4_sum:
        print(f"S4: +{s4_recovered}/{s4_sum['n']}, S1-v2+S4={comb_resolved}/{len(task_ids)} ({100.0*comb_resolved/len(task_ids):.1f}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
