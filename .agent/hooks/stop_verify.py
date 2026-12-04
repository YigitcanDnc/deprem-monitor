# -*- coding: utf-8 -*-
"""Antigravity Stop hook enforcing 'No Receipt, No Merge' and the 3-strike brake."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

_IGNORED_RUNTIME_PATHS = {".agent/receipt.json", ".agent/state"}


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        check=False,
    )


def _extract_porcelain_path(line: str) -> str:
    raw_path = line[3:].strip() if len(line) > 3 else line.strip()
    if " -> " in raw_path:
        raw_path = raw_path.split(" -> ", 1)[1].strip()
    return raw_path.strip('"').replace("\\", "/").rstrip("/")


def _is_ignored_runtime_path(rel_path: str) -> bool:
    norm = rel_path.strip().replace("\\", "/").rstrip("/")
    return norm in _IGNORED_RUNTIME_PATHS or norm.startswith(".agent/state/")


def compute_workspace_fingerprint(repo_root: Path) -> dict[str, Any]:
    """Compute a deterministic fingerprint of branch, HEAD, dirty state, and diffs."""
    branch = _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() or "unknown"
    head_commit = _git(repo_root, "rev-parse", "HEAD").stdout.strip() or "unknown"

    porcelain_lines = _git(repo_root, "status", "--porcelain", "-uall").stdout.splitlines()
    filtered_status: list[str] = []
    dirty_files: list[str] = []
    untracked_hashes: list[str] = []

    for line in porcelain_lines:
        if not line.strip():
            continue
        rel_path = _extract_porcelain_path(line)
        if _is_ignored_runtime_path(rel_path):
            continue
        filtered_status.append(line)
        dirty_files.append(rel_path)
        if line.startswith("??"):
            full_path = repo_root / rel_path
            if full_path.is_file() and full_path.stat().st_size <= 2 * 1024 * 1024:
                digest = hashlib.sha256(full_path.read_bytes()).hexdigest()
                untracked_hashes.append(f"{rel_path}:{digest}")

    diff_unstaged = _git(repo_root, "diff", "--no-ext-diff").stdout
    diff_staged = _git(repo_root, "diff", "--cached", "--no-ext-diff").stdout

    branch_diff_files: list[str] = []
    if branch != "main" and _git(repo_root, "rev-parse", "--verify", "main").returncode == 0:
        branch_diff_raw = _git(repo_root, "diff", "--name-only", "main...HEAD").stdout.splitlines()
        branch_diff_files = [
            p.strip().replace("\\", "/")
            for p in branch_diff_raw
            if p.strip() and not _is_ignored_runtime_path(p)
        ]

    has_changes = bool(filtered_status) or bool(branch_diff_files)
    fp_parts = [
        branch,
        head_commit,
        *sorted(filtered_status),
        *sorted(untracked_hashes),
        diff_unstaged,
        diff_staged,
    ]
    fingerprint = hashlib.sha256("\n".join(fp_parts).encode("utf-8")).hexdigest()

    return {
        "branch": branch,
        "head_commit": head_commit,
        "dirty_files": sorted(set(dirty_files)),
        "branch_diff_files": sorted(set(branch_diff_files)),
        "has_changes": has_changes,
        "fingerprint": fingerprint,
    }


def evaluate_stop(
    payload: dict[str, Any],
    repo_root: Path,
    workspace_state: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Decide whether the agent may stop or must produce/update .agent/receipt.json."""
    termination_reason = str(payload.get("terminationReason") or "NO_TOOL_CALL")
    if termination_reason != "NO_TOOL_CALL":
        return {"decision": "allow"}

    state = workspace_state if workspace_state is not None else compute_workspace_fingerprint(repo_root)
    if not state.get("has_changes"):
        return {"decision": "allow"}

    receipt_path = repo_root / ".agent" / "receipt.json"
    if receipt_path.exists():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except Exception:
            receipt = None

        if isinstance(receipt, dict):
            same_fp = receipt.get("workspace_fingerprint") == state["fingerprint"]
            status = receipt.get("status")

            if status == "blocked" and same_fp:
                return {"decision": "allow"}

            if (
                status == "passed"
                and same_fp
                and receipt.get("branch") == state["branch"]
                and receipt.get("branch_policy_ok") is True
            ):
                return {"decision": "allow"}

            if payload.get("continuationActive") and int(receipt.get("consecutive_failures") or 0) >= 3:
                return {"decision": "allow"}

    return {
        "decision": "continue",
        "reason": (
            "No Receipt, No Merge: Mevcut değişiklikler için geçerli ve güncel `.agent/receipt.json` "
            "bulunamadı (veya branch politikası/kontroller geçmedi). Lütfen `python scripts/verify_harness.py` "
            "çalıştırıp tüm kontrolleri geçin; aynı hata 3 kez üst üste tekrarlarsa `status: blocked` ile durun."
        ),
    }


def main() -> None:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except Exception:
        payload = {}

    repo_root = Path(__file__).resolve().parents[2]
    result = evaluate_stop(payload, repo_root)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
