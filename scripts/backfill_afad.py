# -*- coding: utf-8 -*-
"""
AFAD Arşiv + Canlı Pencere SQLite Doldurma (Backfill) Aracı
Kullanım:
  python scripts/backfill_afad.py
  python scripts/backfill_afad.py --csv /yol/afad_aralik.csv
  python scripts/backfill_afad.py --force-csv --days 10
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import catalog_db  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Sismik Radar AFAD SQLite katalog doldurma aracı")
    parser.add_argument(
        "--csv",
        action="append",
        dest="csv_paths",
        help="İçe aktarılacak AFAD CSV yolu (birden fazla kez verilebilir). Varsayılan: afad_2012_2026_temiz.csv",
    )
    parser.add_argument("--force-csv", action="store_true", help="DB dolu olsa bile varsayılan CSV'yi yeniden yükle")
    parser.add_argument("--db", default=None, help="SQLite veritabanı yolu (varsayılan: data/sismik_radar.db)")
    parser.add_argument("--skip-api", action="store_true", help="Canlı AFAD apiv2 çekimini atla")
    parser.add_argument("--days", type=int, default=10, help="AFAD apiv2 kayan havuz gün penceresi (varsayılan: 10)")
    args = parser.parse_args()

    db_path = catalog_db.init_db(args.db)
    print(f"SQLite hazırlandı: {db_path}")

    with catalog_db.open_connection(db_path) as conn:
        stats_before = catalog_db.get_db_stats(conn)

        csv_list = args.csv_paths or []
        if not csv_list:
            default_csv = "afad_2012_2026_temiz.csv"
            if os.path.exists(default_csv) and (args.force_csv or stats_before["total_events"] < 100000):
                csv_list = [default_csv]

        for csv_path in csv_list:
            if not os.path.exists(csv_path):
                print(f"Uyarı: CSV bulunamadı, atlandı -> {csv_path}")
                continue
            print(f"AFAD CSV içe aktarılıyor: {csv_path} ...")
            written = catalog_db.seed_from_afad_csv(conn, csv_path)
            print(f"CSV upsert tamamlandı: {written:,} satır işlendi.")

        if not args.skip_api:
            print(f"AFAD apiv2 güncel kayan havuz çekiliyor (son {args.days} gün) ...")
            api_written = catalog_db.backfill_afad_recent(conn, days=args.days)
            print(f"AFAD apiv2 upsert tamamlandı: {api_written:,} olay güncellendi.")

        stats_after = catalog_db.get_db_stats(conn)
        print(
            "DB Özeti -> "
            f"Toplam: {stats_after['total_events']:,} | "
            f"Tarih Aralığı (UTC): {stats_after['min_time_utc']} .. {stats_after['max_time_utc']} | "
            f"Son 400 Gün: {stats_after['events_400d']:,} "
            f"(Filtreli TR+Sığ+Doğal: {stats_after['events_filtered_400d']:,})"
        )

        # Çok günlük boşluk kontrolü (ör. AFAD apiv2'nin ~1000 olay sınırından doğan ara dönem)
        rows = conn.execute(
            """
            SELECT event_time_utc
            FROM earthquakes
            WHERE event_time_utc >= '2026-01-01'
            ORDER BY event_time_utc ASC
            """
        ).fetchall()
        if len(rows) > 1:
            from datetime import datetime

            max_gap_days = 0.0
            gap_pair = None
            prev_dt = datetime.fromisoformat(rows[0]["event_time_utc"])
            for r in rows[1:]:
                cur_dt = datetime.fromisoformat(r["event_time_utc"])
                diff = (cur_dt - prev_dt).total_seconds() / 86400.0
                if diff > max_gap_days:
                    max_gap_days = diff
                    gap_pair = (rows[0]["event_time_utc"], prev_dt.isoformat(), cur_dt.isoformat())
                prev_dt = cur_dt
            if max_gap_days > 2.0 and gap_pair:
                print(
                    f"Not: 2026 kataloğunda {max_gap_days:.1f} günlük ara tespit edildi "
                    f"({gap_pair[1]} -> {gap_pair[2]}). AFAD web katalogundan bu aralığı CSV indirip "
                    "`python scripts/backfill_afad.py --csv <dosya.csv>` ile boşluğu kapatabilirsiniz."
                )


if __name__ == "__main__":
    main()
