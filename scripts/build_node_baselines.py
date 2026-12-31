# -*- coding: utf-8 -*-
"""
Faz 1 Sabit 0.25° ZMAP Düğüm Zemin (Baseline) Üretici
SQLite deposundaki (data/sismik_radar.db) filtrelenmiş (Türkiye poligonu + sığ <= 40 km + doğal)
2021+ AFAD kataloğunu decluster ederek her 0.25° düğüm için sabit Mc, b_baseline ve sigma_natural hesaplar.

Kullanım:
  python scripts/build_node_baselines.py
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import catalog_db  # noqa: E402
import seismic_engine  # noqa: E402
from scripts import write_baseline_manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Faz 1 sabit 0.25° ZMAP düğüm baseline üreticisi")
    parser.add_argument("--db", default=None, help="SQLite veritabanı yolu (varsayılan: data/sismik_radar.db)")
    parser.add_argument("--out", default="baseline_nodes_025.json", help="Çıktı JSON dosyası")
    parser.add_argument("--since", default="2021-01-01T00:00:00", help="Başlangıç UTC tarihi")
    args = parser.parse_args()

    with catalog_db.open_connection(args.db) as conn:
        df = pd.read_sql_query(
            """
            SELECT event_id, latitude, longitude, depth, magnitude, location,
                   event_time_tr AS timestamp, event_time_utc
            FROM earthquakes
            WHERE event_time_utc >= ?
              AND in_turkey_polygon = 1
              AND is_shallow = 1
              AND is_quarry_like = 0
              -- Türkiye Mc eşiğinin (>=1.1) altındaki mikro-gürültüyü ön-eleme amaçlı sabit alt sınır
              AND magnitude >= 1.0
            ORDER BY event_time_utc ASC
            """,
            conn,
            params=(args.since,),
        )

    print(f"Filtrelenmiş 2021+ AFAD olayı okundu: {len(df):,}")
    nodes = seismic_engine.build_node_baselines_from_df(df)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(nodes, f, ensure_ascii=False, indent=2, sort_keys=True)

    if nodes:
        write_baseline_manifest.write_manifest(args.out)
        mcs = [n["mc"] for n in nodes.values()]
        bs = [n["b_baseline"] for n in nodes.values()]
        nats = [n["sigma_natural"] for n in nodes.values()]
        print(
            f"Üretildi: {args.out} -> {len(nodes)} aktif 0.25° ZMAP düğümü | "
            f"Medyan Mc={np.median(mcs):.1f}, Medyan b={np.median(bs):.3f}, "
            f"Medyan sigma_nat={np.median(nats):.3f}"
        )
    else:
        print("Uyarı: Yeterli olaya sahip düğüm bulunamadı.")


if __name__ == "__main__":
    main()
