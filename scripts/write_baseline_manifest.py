# -*- coding: utf-8 -*-
"""Generate a schema-versioned sidecar manifest for baseline_nodes_025.json."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import artifact_validation  # noqa: E402
import seismic_engine  # noqa: E402


def _get_git_commit() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip() or None
    except Exception:
        pass
    return None


def write_manifest(
    json_path: str = "baseline_nodes_025.json",
    manifest_path: str | None = None,
) -> dict:
    out_path = manifest_path or f"{os.path.splitext(json_path)[0]}.manifest.json"
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    valid_nodes, errors = artifact_validation.validate_node_baselines(data)
    if errors:
        raise ValueError(f"Baseline validation failed ({len(errors)} errors): {errors[:3]}")

    manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "artifact": os.path.basename(json_path),
        "sha256": artifact_validation.compute_sha256(json_path),
        "node_count": len(valid_nodes),
        "params": {
            "radius_km": seismic_engine.DEFAULT_RADIUS_KM,
            "n_live": seismic_engine.DEFAULT_N_LIVE,
            "max_window_days": seismic_engine.DEFAULT_MAX_WINDOW_DAYS,
            "shrinkage_n0": seismic_engine.DEFAULT_SHRINKAGE_N0,
        },
        "git_commit": _get_git_commit(),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Write baseline_nodes_025 manifest JSON")
    parser.add_argument("--input", default="baseline_nodes_025.json", help="Baseline JSON path")
    parser.add_argument("--out", default=None, help="Output manifest path")
    args = parser.parse_args()
    manifest = write_manifest(args.input, args.out)
    print(
        f"Manifest written: {args.out or os.path.splitext(args.input)[0] + '.manifest.json'} "
        f"(nodes={manifest['node_count']}, sha256={manifest['sha256'][:12]})"
    )


if __name__ == "__main__":
    main()
