# -*- coding: utf-8 -*-
"""
Legacy Laboratuvar Zemin b-Değeri (0.5° / 0.25° Grid) Üretici
- Yalnızca `/api/analyze-history` laboratuvar CSV ucu için eski (legacy) 0.5° referans üretir.
- Canlı ZMAP izleme boru hattı `seismic_engine.py` + `scripts/build_node_baselines.py`
  (`baseline_nodes_025.json`) kullanır.
- Varsayılan olarak afad_2012_2026_temiz.csv (yoksa afad_katalog.csv) dosyasını okur.
- 2021+ stabil ağ verisini (M >= 1.0) kullanarak 0.5° ve 0.25° gridler için Aki-Utsu b-değerini hesaplar.
"""
from collections import Counter
import json
import os

import numpy as np
import pandas as pd


def calculate_mc_and_b(magnitudes):
    if len(magnitudes) < 50:
        return None, len(magnitudes)

    mags_rounded = np.round(magnitudes, 1)
    counts = Counter(mags_rounded)
    if not counts:
        return None, 0

    maxc = max(counts.keys(), key=lambda k: counts[k])
    mc = maxc + 0.2

    valid_mags = mags_rounded[mags_rounded >= mc - 1e-9]
    n_valid = len(valid_mags)

    if n_valid < 50:
        return None, n_valid

    mean_mag = np.mean(valid_mags)
    try:
        b_val = np.log10(np.e) / (mean_mag - (mc - 0.05))
        return round(float(b_val), 3), n_valid
    except Exception:
        return None, n_valid


def build_baselines(csv_path=None):
    if csv_path is None:
        csv_path = "afad_2012_2026_temiz.csv" if os.path.exists("afad_2012_2026_temiz.csv") else "afad_katalog.csv"

    print(f"Zemin Etüdü Başladı. AFAD verisi okunuyor: {csv_path}")

    df = None
    for enc in ("utf-8-sig", "utf-8", "iso-8859-9", "cp1254"):
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError(f"CSV dosyası okunamadı: {csv_path}")

    df["ParsedDate"] = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    if df["ParsedDate"].isna().mean() > 0.2:
        df["ParsedDate"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")

    df = df.dropna(subset=["Latitude", "Longitude", "Magnitude", "ParsedDate"])
    df = df[(df["ParsedDate"] >= pd.Timestamp("2021-01-01")) & (df["Magnitude"] >= 1.0)].copy()

    min_date = df["ParsedDate"].min().strftime("%d.%m.%Y")
    max_date = df["ParsedDate"].max().strftime("%d.%m.%Y")
    print(f"Rafine Edilmiş Tarih Aralığı: {min_date} - {max_date} ({len(df):,} deprem)")

    for step, out_file in ((0.5, "baseline_b_values.json"), (0.25, os.path.join("research", "baseline_b_values_025.json"))):
        grid_lat = np.floor(df["Latitude"] / step) * step
        grid_lon = np.floor(df["Longitude"] / step) * step

        baselines = {}
        skipped = 0
        for (lat, lon), group in df.groupby([grid_lat, grid_lon]):
            b_val, n_valid = calculate_mc_and_b(group["Magnitude"].values)
            if b_val is not None:
                baselines[f"{float(lat)},{float(lon)}"] = b_val
            elif n_valid > 0:
                skipped += 1

        os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(baselines, f, indent=4, sort_keys=True)
        print(f"Kaydedildi ({step}°): {out_file} -> {len(baselines)} grid aktif ({skipped} atlandı)")


if __name__ == "__main__":
    build_baselines()
