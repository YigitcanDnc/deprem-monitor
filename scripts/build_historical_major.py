# -*- coding: utf-8 -*-
"""
Kaggle / AFAD / KOERI tarihsel CSV kataloglarından 1900–2011 M >= 5.5
Türkiye büyük depremler referans dosyasını (`historical_major_earthquakes.json`) üretir.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
import re
import sys
from typing import Optional

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import catalog_db  # noqa: E402
import seismic_engine  # noqa: E402


def _find_col(columns: list[str], candidates: tuple[str, ...]) -> Optional[str]:
    lowered = {col: col.strip().lower().replace("ü", "u").replace("ı", "i").replace("ö", "o").replace("ş", "s").replace("ç", "c").replace("ğ", "g") for col in columns}
    for cand in candidates:
        for orig, norm in lowered.items():
            if norm == cand:
                return orig
    for cand in candidates:
        for orig, norm in lowered.items():
            if cand in norm:
                return orig
    return None


def _slugify(text: str) -> str:
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.translate(tr_map).lower()).strip("-")
    return cleaned[:24] or "tr"


def build_historical_records_from_csvs(
    csv_paths: list[str],
    min_magnitude: float = 5.5,
    start_year: int = 1900,
    end_year: int = 2011,
    source_label: str = "Kaggle/AFAD-Tarihsel",
) -> list[dict]:
    """Verilen CSV dosyalarından poligon/yıl/büyüklük filtreli ve tekilleştirilmiş kayıtları üretir."""
    raw_rows: list[dict] = []

    for csv_path in csv_paths:
        df = None
        for enc in ("utf-8", "utf-8-sig", "iso-8859-9", "latin1"):
            try:
                df = pd.read_csv(csv_path, encoding=enc)
                break
            except Exception:
                continue
        if df is None or df.empty:
            continue

        cols = list(df.columns)
        date_col = _find_col(cols, ("date", "olus tarihi", "tarih", "time", "datetime", "timestamp"))
        time_col = _find_col(cols, ("origin_time", "olus zamani", "saat", "time"))
        lat_col = _find_col(cols, ("latitude", "lat", "enlem"))
        lon_col = _find_col(cols, ("longitude", "lon", "lng", "boylam"))
        depth_col = _find_col(cols, ("depth", "derinlik", "depth_km"))
        mag_col = _find_col(cols, ("mw", "magnitude", "mag", "xm", "ml", "ms", "mb", "buyukluk"))
        loc_col = _find_col(cols, ("location", "yer", "region", "konum", "place"))

        if not (date_col and lat_col and lon_col and mag_col):
            continue

        if time_col and time_col != date_col:
            dt_series = pd.to_datetime(
                df[date_col].astype(str).str.strip() + " " + df[time_col].astype(str).str.strip(),
                errors="coerce",
                dayfirst=True,
            )
            missing_dt = dt_series.isna()
            if missing_dt.any():
                dt_series = dt_series.fillna(pd.to_datetime(df[date_col], errors="coerce", dayfirst=True))
        else:
            dt_series = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)

        lat_series = pd.to_numeric(df[lat_col], errors="coerce")
        lon_series = pd.to_numeric(df[lon_col], errors="coerce")
        mag_series = pd.to_numeric(df[mag_col], errors="coerce")
        depth_series = pd.to_numeric(df[depth_col], errors="coerce") if depth_col else pd.Series([15.0] * len(df))

        for idx in range(len(df)):
            dt_val = dt_series.iloc[idx]
            lat_val = lat_series.iloc[idx]
            lon_val = lon_series.iloc[idx]
            mag_val = mag_series.iloc[idx]
            if pd.isna(dt_val) or pd.isna(lat_val) or pd.isna(lon_val) or pd.isna(mag_val):
                continue

            year = int(dt_val.year)
            mag_f = round(float(mag_val), 1)
            lat_f = round(float(lat_val), 4)
            lon_f = round(float(lon_val), 4)
            if year < start_year or year > end_year or mag_f < min_magnitude:
                continue
            if not catalog_db.point_in_turkey_polygon(lat_f, lon_f):
                continue

            depth_val = depth_series.iloc[idx]
            depth_f = round(float(depth_val), 1) if pd.notna(depth_val) and not math.isnan(float(depth_val)) else 15.0
            if depth_f > catalog_db.MAX_SHALLOW_DEPTH_KM:
                continue

            loc_val = str(df[loc_col].iloc[idx]).strip() if loc_col and pd.notna(df[loc_col].iloc[idx]) else "Türkiye"
            raw_rows.append({
                "_ts": dt_val.to_pydatetime(),
                "date": dt_val.strftime("%Y-%m-%d"),
                "year": year,
                "latitude": lat_f,
                "longitude": lon_f,
                "depth_km": depth_f,
                "magnitude": mag_f,
                "location": loc_val or "Türkiye",
                "source": source_label,
            })

    # En büyük büyüklük öncelikli 2 saat / 50 km tekilleştirme
    raw_rows.sort(key=lambda r: (-r["magnitude"], r["_ts"]))
    kept: list[dict] = []
    for item in raw_rows:
        is_dup = False
        for existing in kept:
            dt_hours = abs((item["_ts"] - existing["_ts"]).total_seconds()) / 3600.0
            if dt_hours <= 2.0:
                dist_km = seismic_engine._haversine_km(
                    item["latitude"], item["longitude"], existing["latitude"], existing["longitude"]
                )
                if dist_km <= 50.0:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(item)

    kept.sort(key=lambda r: (r["date"], -r["magnitude"]))
    out: list[dict] = []
    for row in kept:
        row_copy = dict(row)
        row_copy.pop("_ts", None)
        row_copy["id"] = f"hist-{row_copy['date']}-{_slugify(row_copy['location'])}"
        out.append(row_copy)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="1900-2011 M>=5.5 Tarihsel Büyük Depremler JSON Üreticisi")
    parser.add_argument("--csv", action="append", required=True, help="Kaggle/AFAD/KOERI CSV dosya yolu (tekrarlanabilir)")
    parser.add_argument("--min-mag", type=float, default=5.5, help="Minimum büyüklük (varsayılan: 5.5)")
    parser.add_argument("--start-year", type=int, default=1900, help="Başlangıç yılı (varsayılan: 1900)")
    parser.add_argument("--end-year", type=int, default=2011, help="Bitiş yılı (varsayılan: 2011)")
    parser.add_argument("--out", default="historical_major_earthquakes.json", help="Çıktı JSON yolu")
    args = parser.parse_args()

    records = build_historical_records_from_csvs(
        args.csv,
        min_magnitude=args.min_mag,
        start_year=args.start_year,
        end_year=args.end_year,
    )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"{len(records)} tarihsel büyük deprem -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
