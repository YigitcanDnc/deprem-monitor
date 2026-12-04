# -*- coding: utf-8 -*-
"""Antigravity PreToolUse security & production-safety guard for Sismik Radar."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

PROTECTED_BRANCHES = {"main", "prod"}

_PURE_READONLY_PREFIXES = re.compile(
    r"^\s*(?:"
    r"git\s+(?:status|diff|log|branch|show|rev-parse|grep)\b"
    r"|Select-String\b|rg\b|findstr\b"
    r"|(?:[^\s;|&\"']*[\\/])?python(?:\.exe)?\s+(?:-m\s+unittest\b|scripts[\\/]verify_harness\.py\b)"
    r")",
    re.IGNORECASE,
)

_CHAIN_OR_REDIRECT = re.compile(r"[;|&><`\r\n]")

_DENY_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\bgit\s+push\b[^\r\n;|&]*(?:\b(?:main|prod)\b|:(?:main|prod)\b)", re.IGNORECASE),
        "Yasak: main veya prod dalına doğrudan git push yapılamaz.",
    ),
    (
        re.compile(r"\bgit\s+push\b[^\r\n;|&]*(?:--force(?:-with-lease)?|\s-f\b)", re.IGNORECASE),
        "Yasak: force push (--force / -f) engellendi.",
    ),
    (
        re.compile(r"\bgit\s+reset\s+--hard\b", re.IGNORECASE),
        "Yasak: git reset --hard geri dönüşsüz veri kaybı riski nedeniyle engellendi.",
    ),
    (
        re.compile(r"\bgit\s+clean\s+-[a-zA-Z]*(?:f[a-zA-Z]*d|d[a-zA-Z]*f)", re.IGNORECASE),
        "Yasak: git clean -fd geri dönüşsüz dosya silme riski nedeniyle engellendi.",
    ),
    (
        re.compile(
            r"\b(?:DROP\s+(?:TABLE|DATABASE|SCHEMA|INDEX)|TRUNCATE\s+TABLE?|DELETE\s+FROM|"
            r"ALTER\s+TABLE\b[^\r\n;|&]*\bDROP\b)",
            re.IGNORECASE,
        ),
        "Yasak: DROP / TRUNCATE / DELETE / geri dönüşsüz şema değişikliği engellendi.",
    ),
    (
        re.compile(
            r"(?:\b(?:Remove-Item|rm|del|Clear-Content|Move-Item|Rename-Item|Set-Content|Out-File)\b"
            r"[^\r\n;|&]*sismik_radar\.db\b"
            r"|\bsqlite3(?:\.exe)?\b[^\r\n;|&]*sismik_radar\.db\b"
            r"|(?<!\.)>\s*['\"]?[^\s;|&]*sismik_radar\.db\b)",
            re.IGNORECASE,
        ),
        "Yasak: Canlı SQLite veritabanı (sismik_radar.db) üzerinde doğrudan işlem yapılamaz.",
    ),
    (
        re.compile(r"api\.telegram\.org", re.IGNORECASE),
        "Yasak: Otomasyon içinden canlı Telegram API çağrısı engellendi.",
    ),
    (
        re.compile(r"\bgcloud\s+compute\s+(?:ssh|instances\s+(?:stop|reset|delete|start))\b", re.IGNORECASE),
        "Yasak: Canlı GCP VM üzerinde SSH veya yaşam döngüsü değişikliği engellendi.",
    ),
    (
        re.compile(r"\bsystemctl\s+(?:restart|stop|reload|disable)\s+sismik-radar\b", re.IGNORECASE),
        "Yasak: Canlı sismik-radar systemd servisine müdahale engellendi.",
    ),
    (
        re.compile(r"\bssh\b[^\r\n;|&]*136\.119\.216\.188\b", re.IGNORECASE),
        "Yasak: Canlı GCP VM IP adresine (136.119.216.188) SSH bağlantısı engellendi.",
    ),
    (
        re.compile(
            r"(?:\b(?:Remove-Item|rm|del|Set-Content|Out-File|Clear-Content|Move-Item)\b"
            r"[^\r\n;|&]*(?:^|[\s\"'\\/])\.env(?:$|[\s\"'])"
            r"|(?<!\.)>\s*['\"]?(?:[^\s;|&]*[\\/])?\.env(?:$|[\s\"']))",
            re.IGNORECASE,
        ),
        "Yasak: .env dosyasını silmek veya üzerine yazmak engellendi.",
    ),
)


def _get_current_branch(repo_root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def evaluate_command(command: str, current_branch: str) -> dict[str, str]:
    """Evaluate a shell command against the Receipt Harness deny-list."""
    cmd = (command or "").strip()
    if not cmd:
        return {"decision": "allow"}

    if not _CHAIN_OR_REDIRECT.search(cmd) and _PURE_READONLY_PREFIXES.match(cmd):
        return {"decision": "allow"}

    branch = (current_branch or "").strip()

    if branch in PROTECTED_BRANCHES:
        if re.search(r"\bgit\s+merge\b", cmd, re.IGNORECASE):
            return {
                "decision": "deny",
                "reason": f"Yasak: '{branch}' dalında doğrudan git merge yapılamaz.",
            }
        if re.search(r"\bgit\s+push\b", cmd, re.IGNORECASE) and not re.search(
            r"\bgit\s+push\b[^\r\n;|&]*\bagent/", cmd, re.IGNORECASE
        ):
            return {
                "decision": "deny",
                "reason": f"Yasak: '{branch}' dalından agent/* dışına git push yapılamaz.",
            }

    for pattern, reason in _DENY_RULES:
        if pattern.search(cmd):
            return {"decision": "deny", "reason": reason}

    return {"decision": "allow"}


def main() -> None:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except Exception:
        print(json.dumps({"decision": "ask", "reason": "Hook payload parse edilemedi."}, ensure_ascii=False))
        return

    tool_call = payload.get("toolCall") or {}
    args = tool_call.get("args") or {}
    command = args.get("CommandLine") or args.get("command") or payload.get("command") or ""

    repo_root = Path(__file__).resolve().parents[2]
    cwd_raw = payload.get("cwd")
    git_root = Path(cwd_raw) if cwd_raw and Path(cwd_raw).exists() else repo_root
    current_branch = _get_current_branch(git_root)

    result = evaluate_command(str(command), current_branch)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
