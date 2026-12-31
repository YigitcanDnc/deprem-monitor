# -*- coding: utf-8 -*-
"""Validation and manifest verification helpers for Sismik Radar artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any

REQUIRED_NODE_KEYS = frozenset(
    {"lat", "lon", "mc", "b_baseline", "sigma_baseline", "sigma_natural", "n_long"}
)
MIN_VALID_NODES = 900


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def validate_node_baselines(data: Any) -> tuple[dict[str, dict], list[str]]:
    """Validate 0.25-degree ZMAP baseline node records and drop invalid entries."""
    if not isinstance(data, dict):
        return {}, ["baseline payload is not a JSON object"]

    valid: dict[str, dict] = {}
    errors: list[str] = []

    for node_key, meta in data.items():
        if not isinstance(meta, dict):
            errors.append(f"{node_key}: metadata is not a dict")
            continue

        missing = REQUIRED_NODE_KEYS - set(meta.keys())
        if missing:
            errors.append(f"{node_key}: missing keys {sorted(missing)}")
            continue

        if not all(_is_finite_number(meta[k]) for k in REQUIRED_NODE_KEYS):
            errors.append(f"{node_key}: non-finite or non-numeric required field")
            continue

        lat = float(meta["lat"])
        lon = float(meta["lon"])
        mc = float(meta["mc"])
        b_baseline = float(meta["b_baseline"])
        sigma_baseline = float(meta["sigma_baseline"])
        sigma_natural = float(meta["sigma_natural"])
        n_long = int(meta["n_long"])

        if not (34.0 <= lat <= 44.0):
            errors.append(f"{node_key}: lat out of bounds ({lat})")
            continue
        if not (24.0 <= lon <= 46.0):
            errors.append(f"{node_key}: lon out of bounds ({lon})")
            continue
        if not (0.0 <= mc <= 5.0):
            errors.append(f"{node_key}: mc out of bounds ({mc})")
            continue
        if not (0.2 <= b_baseline <= 3.0):
            errors.append(f"{node_key}: b_baseline out of bounds ({b_baseline})")
            continue
        if not (0.0 < sigma_baseline < 1.5 and 0.0 < sigma_natural < 1.5):
            errors.append(f"{node_key}: sigma out of bounds ({sigma_baseline}, {sigma_natural})")
            continue
        if n_long < 1:
            errors.append(f"{node_key}: n_long must be >= 1 ({n_long})")
            continue

        valid[str(node_key)] = dict(meta)

    return valid, errors


def compute_sha256(path: str) -> str:
    """Compute line-ending-normalized (CRLF -> LF) hex SHA-256 digest of a file."""
    with open(path, "rb") as f:
        raw = f.read()
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def load_manifest(path: str) -> dict[str, Any]:
    """Load a manifest JSON object from disk."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError("Manifest payload must be a JSON object")
    return payload


def verify_manifest(json_path: str, manifest_path: str) -> tuple[bool, str]:
    """Verify an artifact file against its optional sidecar manifest."""
    if not os.path.exists(manifest_path):
        return True, "absent"
    try:
        manifest = load_manifest(manifest_path)
    except Exception as exc:
        return False, f"manifest unreadable: {type(exc).__name__}"

    if manifest.get("schema_version") != 1:
        return False, f"unsupported schema_version: {manifest.get('schema_version')}"

    expected_sha = str(manifest.get("sha256") or "").strip().lower()
    if not expected_sha:
        return False, "manifest missing sha256"

    try:
        actual_sha = compute_sha256(json_path).lower()
    except Exception as exc:
        return False, f"artifact unreadable: {type(exc).__name__}"

    if actual_sha != expected_sha:
        return False, f"sha256 mismatch (expected {expected_sha[:12]}, got {actual_sha[:12]})"

    return True, "ok"
