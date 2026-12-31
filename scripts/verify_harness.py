# -*- coding: utf-8 -*-
"""Offline verification & .agent/receipt.json generator with 3-strike loop/cost brake."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

TR_TZ = timezone(timedelta(hours=3))
REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = REPO_ROOT / ".agent" / "receipt.json"

PYTHON_FILES_TO_COMPILE = [
    "api.py",
    "artifact_validation.py",
    "autopsy_learning.py",
    "catalog_db.py",
    "historical_memory.py",
    "faz3_features.py",
    "preliminary_feed.py",
    "seismic_engine.py",
    "telegram_bot.py",
    "baseline_builder.py",
    "scripts/backfill_afad.py",
    "scripts/build_historical_major.py",
    "scripts/build_node_baselines.py",
    "scripts/inspect_pre_event.py",
    "scripts/run_faz2_backtest.py",
    "scripts/run_faz3_backtest.py",
    "scripts/verify_harness.py",
    "scripts/write_baseline_manifest.py",
    "tests/test_smoke.py",
    ".agent/hooks/guard_pre_tool.py",
    ".agent/hooks/stop_verify.py",
]

ACTIVE_SDK_FILES = [
    "api.py",
    "artifact_validation.py",
    "autopsy_learning.py",
    "catalog_db.py",
    "historical_memory.py",
    "faz3_features.py",
    "preliminary_feed.py",
    "seismic_engine.py",
    "telegram_bot.py",
]

SECRET_SCAN_FILES = [
    "api.py",
    "artifact_validation.py",
    "autopsy_learning.py",
    "catalog_db.py",
    "historical_memory.py",
    "faz3_features.py",
    "preliminary_feed.py",
    "seismic_engine.py",
    "telegram_bot.py",
    "baseline_builder.py",
    "frontend/index.html",
    "AGENTS.md",
    "scripts/backfill_afad.py",
    "scripts/build_historical_major.py",
    "scripts/build_node_baselines.py",
    "scripts/inspect_pre_event.py",
    "scripts/run_faz3_backtest.py",
    "scripts/verify_harness.py",
    "scripts/write_baseline_manifest.py",
    "tests/test_smoke.py",
    ".agent/hooks/guard_pre_tool.py",
    ".agent/hooks/stop_verify.py",
    ".agent/mcp-templates/toolbox-staging.tools.yaml",
    ".agent/mcp-templates/mcp_config.staging.example.json",
]

_LEGACY_GENAI_RE = re.compile(
    r"(?:import\s+google\.generativeai|from\s+google\s+import\s+generativeai|\bgemini-(?:1\.5|2\.0|2\.5)\b)",
    re.IGNORECASE,
)
_GOOGLE_API_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{35}")
_TELEGRAM_TOKEN_RE = re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b")


def _load_stop_verify():
    path = REPO_ROOT / ".agent" / "hooks" / "stop_verify.py"
    spec = importlib.util.spec_from_file_location("stop_verify", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _select_venv_python() -> str:
    win_py = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    if win_py.exists():
        return str(win_py)
    posix_py = REPO_ROOT / ".venv" / "bin" / "python"
    if posix_py.exists():
        return str(posix_py)
    return sys.executable


def _load_previous_receipt() -> dict[str, Any]:
    if not RECEIPT_PATH.exists():
        return {}
    try:
        data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_receipt(payload: dict[str, Any]) -> None:
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _check_py_compile() -> dict[str, Any]:
    t0 = time.monotonic()
    errors: list[str] = []
    compiled = 0
    for rel in PYTHON_FILES_TO_COMPILE:
        target = REPO_ROOT / rel
        if not target.exists():
            errors.append(f"Missing Python file: {rel}")
            continue
        try:
            py_compile.compile(str(target), doraise=True)
            compiled += 1
        except py_compile.PyCompileError as exc:
            errors.append(f"{rel}: {exc}")
    duration_ms = round((time.monotonic() - t0) * 1000.0, 1)
    if errors:
        return {"name": "py_compile", "status": "failed", "duration_ms": duration_ms, "details": "; ".join(errors)}
    return {"name": "py_compile", "status": "passed", "duration_ms": duration_ms, "details": f"{compiled} files compiled cleanly"}


def _check_static_policy(branch: str, has_changes: bool, allow_main: bool) -> tuple[dict[str, Any], bool]:
    t0 = time.monotonic()
    errors: list[str] = []

    for rel in ACTIVE_SDK_FILES:
        path = REPO_ROOT / rel
        if path.exists():
            text = path.read_text(encoding="utf-8", errors="replace")
            match = _LEGACY_GENAI_RE.search(text)
            if match:
                errors.append(f"Legacy Gemini SDK/model reference '{match.group(0)}' in {rel}")

    for rel in SECRET_SCAN_FILES:
        path = REPO_ROOT / rel
        if path.exists():
            text = path.read_text(encoding="utf-8", errors="replace")
            if _GOOGLE_API_KEY_RE.search(text):
                errors.append(f"Hardcoded Google API key pattern detected in {rel}")
            if _TELEGRAM_TOKEN_RE.search(text):
                errors.append(f"Hardcoded Telegram token pattern detected in {rel}")

    nodes_path = REPO_ROOT / "baseline_nodes_025.json"
    try:
        nodes = json.loads(nodes_path.read_text(encoding="utf-8"))
        if not isinstance(nodes, dict) or len(nodes) < 900:
            errors.append("baseline_nodes_025.json must contain >= 900 nodes")
        else:
            req_keys = {"lat", "lon", "mc", "b_baseline", "sigma_baseline", "sigma_natural", "n_long"}
            for node_key, meta in nodes.items():
                missing = req_keys - set(meta.keys())
                if missing:
                    errors.append(f"Node {node_key} missing keys: {sorted(missing)}")
                    break
    except Exception as exc:
        errors.append(f"baseline_nodes_025.json invalid: {exc}")

    grid_path = REPO_ROOT / "baseline_b_values.json"
    try:
        grids = json.loads(grid_path.read_text(encoding="utf-8"))
        if not isinstance(grids, dict) or not grids:
            errors.append("baseline_b_values.json must be a non-empty JSON object")
    except Exception as exc:
        errors.append(f"baseline_b_values.json invalid: {exc}")

    hist_path = REPO_ROOT / "historical_major_earthquakes.json"
    try:
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        if not isinstance(hist, list) or len(hist) < 50:
            errors.append("historical_major_earthquakes.json must contain >= 50 entries")
        else:
            req_hist_keys = {"date", "year", "latitude", "longitude", "magnitude", "location"}
            for idx_h, ev in enumerate(hist):
                if not isinstance(ev, dict) or not req_hist_keys.issubset(ev.keys()):
                    errors.append(f"historical_major_earthquakes.json[{idx_h}] missing required keys")
                    break
                yr = int(ev["year"])
                mag = float(ev["magnitude"])
                if yr < 1900 or yr > 2011 or mag < 5.5:
                    errors.append(
                        f"historical_major_earthquakes.json[{idx_h}] out of bounds (year={yr}, mag={mag})"
                    )
                    break
    except Exception as exc:
        errors.append(f"historical_major_earthquakes.json invalid: {exc}")

    html_path = REPO_ROOT / "frontend" / "index.html"
    if not html_path.exists() or "{{GOOGLE_MAPS_API_KEY}}" not in html_path.read_text(encoding="utf-8"):
        errors.append("frontend/index.html missing {{GOOGLE_MAPS_API_KEY}} placeholder")

    branch_policy_ok = True
    if has_changes and not allow_main:
        if branch in ("main", "prod") or not branch.startswith("agent/"):
            branch_policy_ok = False
            errors.append(f"Branch policy violation: changes exist on '{branch}' (must be on 'agent/<task>')")

    duration_ms = round((time.monotonic() - t0) * 1000.0, 1)
    if errors:
        return (
            {"name": "static_policy", "status": "failed", "duration_ms": duration_ms, "details": "; ".join(errors)},
            branch_policy_ok,
        )
    return (
        {
            "name": "static_policy",
            "status": "passed",
            "duration_ms": duration_ms,
            "details": "SDK/secrets/baseline JSON/template/branch policy verified",
        },
        branch_policy_ok,
    )


def _check_frontend_js() -> dict[str, Any]:
    t0 = time.monotonic()
    node_bin = shutil.which("node")
    if not node_bin:
        return {
            "name": "frontend_js_syntax",
            "status": "skipped",
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "details": "node binary not found on PATH",
        }

    html_path = REPO_ROOT / "frontend" / "index.html"
    html = html_path.read_text(encoding="utf-8")
    scripts = [
        m.group(1)
        for m in re.finditer(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S | re.I)
        if m.group(1).strip()
    ]
    if not scripts:
        return {
            "name": "frontend_js_syntax",
            "status": "failed",
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "details": "No inline <script> blocks found in frontend/index.html",
        }

    errors: list[str] = []
    for idx, block in enumerate(scripts):
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tmp:
                tmp.write(block.replace("{{GOOGLE_MAPS_API_KEY}}", "TEST_KEY"))
                tmp_path = Path(tmp.name)
            res = subprocess.run(
                [node_bin, "--check", str(tmp_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                check=False,
            )
            if res.returncode != 0:
                errors.append(f"block {idx}: {(res.stderr or res.stdout).strip()}")
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    duration_ms = round((time.monotonic() - t0) * 1000.0, 1)
    if errors:
        return {"name": "frontend_js_syntax", "status": "failed", "duration_ms": duration_ms, "details": "; ".join(errors)}
    return {
        "name": "frontend_js_syntax",
        "status": "passed",
        "duration_ms": duration_ms,
        "details": f"{len(scripts)} inline JS blocks passed node --check",
    }


def _check_unit_smoke_tests(venv_python: str) -> dict[str, Any]:
    t0 = time.monotonic()
    env = os.environ.copy()
    env["SISMIK_HARNESS_OFFLINE"] = "1"
    try:
        res = subprocess.run(
            [venv_python, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "name": "unit_smoke_tests",
            "status": "failed",
            "duration_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "details": "unittest timed out after 60s",
        }

    duration_ms = round((time.monotonic() - t0) * 1000.0, 1)
    output_tail = "\n".join((res.stdout + "\n" + res.stderr).strip().splitlines()[-12:])
    if res.returncode != 0:
        return {"name": "unit_smoke_tests", "status": "failed", "duration_ms": duration_ms, "details": output_tail}

    summary_line = next(
        (line.strip() for line in reversed((res.stderr + "\n" + res.stdout).splitlines()) if line.strip().startswith("Ran ")),
        "unittest passed",
    )
    return {"name": "unit_smoke_tests", "status": "passed", "duration_ms": duration_ms, "details": summary_line}


def main() -> int:
    parser = argparse.ArgumentParser(description="Sismik Radar Receipt Harness verifier")
    parser.add_argument("--block", type=str, default=None, help="Record status=blocked with reason and exit 2")
    parser.add_argument("--reset-strikes", action="store_true", help="Reset consecutive failure counter before running")
    parser.add_argument("--allow-main", action="store_true", help="Allow read-only verification on main branch")
    args = parser.parse_args()

    stop_verify = _load_stop_verify()
    state = stop_verify.compute_workspace_fingerprint(REPO_ROOT)
    changed_files = sorted(set(state["branch_diff_files"]) | set(state["dirty_files"]))
    now_tr = datetime.now(TR_TZ).replace(microsecond=0).isoformat()
    venv_python = _select_venv_python()

    if args.block is not None:
        receipt = {
            "schema_version": "1.0",
            "status": "blocked",
            "timestamp_tr": now_tr,
            "branch": state["branch"],
            "branch_policy_ok": bool(args.allow_main or not state["has_changes"] or state["branch"].startswith("agent/")),
            "head_commit": state["head_commit"],
            "workspace_fingerprint": state["fingerprint"],
            "changed_files": changed_files,
            "checks": [],
            "consecutive_failures": 3,
            "last_error_signature": "manual-block",
            "blocked_reason": args.block,
            "notes": ["Manuel veya üst düzey döngü freni nedeniyle blocked durumuna çekildi."],
        }
        _write_receipt(receipt)
        print(f"[BLOCKED] Receipt written to {RECEIPT_PATH}: {args.block}")
        return 2

    prev_receipt = {} if args.reset_strikes else _load_previous_receipt()

    check_compile = _check_py_compile()
    check_policy, branch_policy_ok = _check_static_policy(state["branch"], state["has_changes"], args.allow_main)
    check_js = _check_frontend_js()
    check_tests = _check_unit_smoke_tests(venv_python)
    checks = [check_compile, check_policy, check_js, check_tests]

    failed_checks = [c for c in checks if c["status"] == "failed"]

    if not failed_checks:
        status = "passed"
        consecutive_failures = 0
        error_signature = None
        blocked_reason = None
        exit_code = 0
        notes = [
            "Tum kontroller cevrimdisi ve izole gecici SQLite uzerinde gecti; canli DB/API/Telegram tetiklenmedi."
        ]
    else:
        sig_input = "|".join(f"{c['name']}:{str(c['details'])[:200]}" for c in failed_checks)
        error_signature = hashlib.sha256(sig_input.encode("utf-8")).hexdigest()[:16]
        prev_sig = prev_receipt.get("last_error_signature")
        prev_count = int(prev_receipt.get("consecutive_failures") or 0)
        consecutive_failures = (prev_count + 1) if prev_sig == error_signature else 1

        if consecutive_failures >= 3:
            status = "blocked"
            blocked_reason = (
                "Aynı doğrulama hatası üst üste 3 kez tekrarlandı (Döngü ve Maliyet Freni tetiklendi). "
                "Sonsuz döngüyü önlemek için duruldu."
            )
            exit_code = 2
            notes = [blocked_reason]
        else:
            status = "failed"
            blocked_reason = None
            exit_code = 1
            notes = [
                f"Basarisiz kontroller: {', '.join(c['name'] for c in failed_checks)} "
                f"(ardisik hata: {consecutive_failures}/3)."
            ]

    receipt = {
        "schema_version": "1.0",
        "status": status,
        "timestamp_tr": now_tr,
        "branch": state["branch"],
        "branch_policy_ok": branch_policy_ok,
        "head_commit": state["head_commit"],
        "workspace_fingerprint": state["fingerprint"],
        "changed_files": changed_files,
        "checks": checks,
        "consecutive_failures": consecutive_failures,
        "last_error_signature": error_signature,
        "blocked_reason": blocked_reason,
        "notes": notes,
    }
    _write_receipt(receipt)

    for c in checks:
        print(f"[{c['status'].upper():7s}] {c['name']} ({c['duration_ms']} ms): {c['details']}")
    print(f"Receipt status={status} branch={state['branch']} -> {RECEIPT_PATH}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
