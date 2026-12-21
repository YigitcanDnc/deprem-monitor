# -*- coding: utf-8 -*-
"""
Sismik Radar - Tek Komutluk Salt-Okunur Deprem-Öncesi Adli Röntgen Aracı

Kullanım örnekleri:
    python scripts/inspect_pre_event.py --query Van
    python scripts/inspect_pre_event.py --query Muradiye --min-mag 5.0
    python scripts/inspect_pre_event.py --event-id 654321
    python scripts/inspect_pre_event.py --query Van --sync-db
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Iterator

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import autopsy_learning  # noqa: E402
import catalog_db  # noqa: E402
import telegram_bot  # noqa: E402


def _load_baselines(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def _open_readonly(db_path: str) -> Iterator[sqlite3.Connection]:
    resolved = Path(db_path).resolve()
    conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _format_report_block(idx: int, rec: dict) -> str:
    metrics = rec.get("metrics") or {}
    mech_badge = telegram_bot.MECHANISM_LABELS_TR.get(
        str(rec.get("dominant_mechanism") or ""), str(rec.get("dominant_mechanism") or "-")
    )
    lines = [
        f"=== [{idx}] M{float(rec['magnitude']):.1f} · {rec['location']} ===",
        f"Olay ID         : {rec['event_id']}",
        f"Zaman (TR)      : {rec['event_time_tr']} (UTC: {rec['event_time_utc']})",
        f"Konum / Derinlik: {rec['latitude']:.4f}, {rec['longitude']:.4f} | {rec['depth']:.1f} km",
        f"En Yakın Düğüm  : {rec.get('nearest_node_key') or '-'} (Ön-Durum: {rec.get('pre_alert_level') or '-'})",
        f"Ön-Mekanizma    : {mech_badge}",
        f"Ön-Tanı         : {rec['missed_alert_reason']}",
        (
            f"b-Analizi       : b60={rec.get('b_live_60')} | b30={rec.get('b_live_30')} | "
            f"b-pos={rec.get('b_positive')} | Yerel Zemin={rec.get('b_baseline')} (Z={rec.get('z_local')}) | "
            f"Ulusal Baz={rec.get('b_prior')} (Z={rec.get('z_national')})"
        ),
        (
            f"Faz 3 Sinyaller : 7g Öncü={rec.get('foreshock_count_7d')} (24s={rec.get('foreshock_count_24h')}, "
            f"Max M{float(rec.get('max_foreshock_mag_7d') or 0.0):.1f}) | "
            f"ETAS={rec.get('etas_log_ratio')} | STA/LTA={rec.get('sta_lta_30_180')} | "
            f"Benioff={rec.get('benioff_ratio_30_180')} | Sessizlik={rec.get('iet_quiescence_ratio')}x | "
            f"Q90-Mc={rec.get('mag_q90_excess')} | Derinlik Kayması={rec.get('depth_shift_km'):+.1f} km"
        ),
        f"Bileşik Skor    : {float(rec.get('composite_precursor_score') or 0.0):.3f}",
    ]

    traj = list(metrics.get("trajectory") or [])
    if traj:
        traj_str = " -> ".join(
            f"{pt['label']}(n30={pt['count_30d']}, b={pt['b_val']}, etas={pt['etas_log_ratio']})"
            for pt in traj
        )
        lines.append(f"Seyir           : {traj_str}")

    fores = list(metrics.get("recent_foreshocks_7d") or [])
    if fores:
        lines.append("Son 7g Öncüler  :")
        for f in fores:
            lines.append(
                f"  - M{float(f['magnitude']):.1f} · {f['location']} ({f['timestamp']}, {f['depth']:.1f} km)"
            )
    else:
        lines.append("Son 7g Öncüler  : 50 km silindir içinde kayıtlı öncü yok")
    return "\n".join(lines)


def inspect_events(
    *,
    db_path: str,
    baselines: dict[str, dict],
    query: str = "",
    event_id: str = "",
    min_mag: float = 4.5,
    days: int = 365,
    limit: int = 5,
    sync_db: bool = False,
) -> list[dict]:
    if sync_db:
        catalog_db.init_db(db_path)
        with catalog_db.open_connection(db_path) as conn:
            autopsy_learning.run_incremental_autopsy_and_learning(
                conn, baselines, min_mag=min_mag, lookback_days=days
            )
            items = catalog_db.get_event_autopsies(conn, limit=max(limit, 100), min_mag=min_mag)
            if event_id:
                items = [r for r in items if str(r["event_id"]) == str(event_id)]
            elif query:
                items = telegram_bot.filter_earthquakes_by_region(items, query)
            return items[:limit]

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"SQLite veritabanı bulunamadı: {db_path}")

    with _open_readonly(db_path) as conn:
        cutoff_all = (datetime.now(timezone.utc) - timedelta(days=int(days) + 400)).strftime("%Y-%m-%dT%H:%M:%S")
        df_raw = pd.read_sql_query(
            """
            SELECT event_id, event_time_utc, event_time_tr, latitude, longitude, depth, magnitude, location
            FROM earthquakes
            WHERE event_time_utc >= ?
              AND in_turkey_polygon = 1
              AND is_shallow = 1
              AND is_quarry_like = 0
            ORDER BY event_time_utc ASC
            """,
            conn,
            params=(cutoff_all,),
        )
        cutoff_target = (datetime.now(timezone.utc) - timedelta(days=int(days))).strftime("%Y-%m-%dT%H:%M:%S")
        if event_id:
            rows = conn.execute(
                "SELECT event_id, event_time_utc, event_time_tr, latitude, longitude, depth, magnitude, location "
                "FROM earthquakes WHERE event_id = ?",
                (str(event_id),),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT event_id, event_time_utc, event_time_tr, latitude, longitude, depth, magnitude, location
                FROM earthquakes
                WHERE event_time_utc >= ?
                  AND magnitude >= ? - 1e-9
                  AND in_turkey_polygon = 1
                  AND is_shallow = 1
                  AND is_quarry_like = 0
                ORDER BY event_time_utc DESC
                """,
                (cutoff_target, float(min_mag)),
            ).fetchall()

    targets = [
        {
            "event_id": str(r["event_id"]),
            "event_time_utc": str(r["event_time_utc"]),
            "event_time_tr": str(r["event_time_tr"]),
            "latitude": float(r["latitude"]),
            "longitude": float(r["longitude"]),
            "depth": float(r["depth"]),
            "magnitude": float(r["magnitude"]),
            "location": str(r["location"]),
        }
        for r in rows
    ]
    if query and not event_id:
        targets = telegram_bot.filter_earthquakes_by_region(targets, query)

    targets = targets[: max(1, int(limit))]
    df_sorted = autopsy_learning._prepare_catalog_df(df_raw)
    return [
        autopsy_learning.compute_event_autopsy(ev, df_sorted, baselines, catalog_prepared=True)
        for ev in targets
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Sismik Radar Deprem-Öncesi Adli Röntgen CLI (Varsayılan: Salt-Okunur)")
    parser.add_argument("--db", default=None, help="SQLite veritabanı yolu (varsayılan: data/sismik_radar.db)")
    parser.add_argument("--baselines", default=str(REPO_ROOT / "baseline_nodes_025.json"), help="0.25° düğüm JSON yolu")
    parser.add_argument("--query", default="", help="Şehir/bölge filtresi (ör. Van, Muradiye)")
    parser.add_argument("--event-id", default="", help="Belirli bir AFAD event_id")
    parser.add_argument("--min-mag", type=float, default=4.5, help="Minimum büyüklük (varsayılan: 4.5)")
    parser.add_argument("--days", type=int, default=365, help="Geriye bakış gün sayısı (varsayılan: 365)")
    parser.add_argument("--limit", type=int, default=5, help="Gösterilecek olay sayısı (varsayılan: 5)")
    parser.add_argument("--sync-db", action="store_true", help="Sonuçları SQLite otopsi/öğrenme tablolarına yaz")
    args = parser.parse_args()

    db_path = args.db or catalog_db.get_db_path()
    baselines = _load_baselines(Path(args.baselines))
    results = inspect_events(
        db_path=db_path,
        baselines=baselines,
        query=args.query,
        event_id=args.event_id,
        min_mag=args.min_mag,
        days=args.days,
        limit=args.limit,
        sync_db=args.sync_db,
    )
    if not results:
        print("Eşleşen M>=%.1f sığ Türkiye depremi bulunamadı." % args.min_mag)
        return 0

    for idx, rec in enumerate(results, start=1):
        print(_format_report_block(idx, rec))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
