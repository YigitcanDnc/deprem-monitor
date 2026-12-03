# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import json
import random
from datetime import timedelta

def calculate_b_value_gr(magnitudes, mc=2.0):
    valid_mags = [m for m in magnitudes if m >= mc]
    if len(valid_mags) < 15:
        return None
    mean_mag = np.mean(valid_mags)
    if mean_mag <= (mc - 0.05):
        return None
    return (1.0 / (mean_mag - (mc - 0.05))) / np.log(10)

def run_false_positive_test(csv_filename="afad_2012_2026_temiz.csv", baseline_file="fay_anatomisi.json"):
    print("1. Veriler Yükleniyor...")
    with open(baseline_file, 'r', encoding='utf-8') as f:
        fay_anatomisi = json.load(f)

    df = pd.read_csv(csv_filename, sep=None, engine='python', encoding='windows-1254', encoding_errors='replace')
    df.columns = [col.lower().strip() for col in df.columns]
    
    lat_col = next((c for c in df.columns if 'lat' in c or 'enlem' in c), None)
    lon_col = next((c for c in df.columns if 'lon' in c or 'boylam' in c), None)
    mag_col = next((c for c in df.columns if 'mag' in c or 'büyüklük' in c or 'buyukluk' in c), None)
    time_col = next((c for c in df.columns if 'date' in c or 'time' in c or 'tarih' in c or 'zaman' in c), None)

    df[lat_col] = pd.to_numeric(df[lat_col], errors='coerce')
    df[lon_col] = pd.to_numeric(df[lon_col], errors='coerce')
    df[mag_col] = pd.to_numeric(df[mag_col], errors='coerce')
    df['ParsedDate'] = pd.to_datetime(df[time_col], dayfirst=True, errors='coerce')
    
    df = df.dropna(subset=[lat_col, lon_col, mag_col, 'ParsedDate']).sort_values('ParsedDate')

    df['grid_lat'] = np.floor(df[lat_col] / 0.5) * 0.5
    df['grid_lon'] = np.floor(df[lon_col] / 0.5) * 0.5
    df['grid_key'] = df['grid_lat'].astype(str) + "," + df['grid_lon'].astype(str)

    # Felaket gridlerini hariç tut
    excluded_grids = ['37.5,37.0', '38.0,39.0', '38.0,27.0']
    available_grids = [g for g in fay_anatomisi.keys() if g not in excluded_grids]
    
    # Listeden rastgele 5 test gridi seç
    random.seed(42) # Her çalıştırdığımızda aynı gridler gelsin diye sabitliyoruz
    test_grids = random.sample(available_grids, 5)

    # Hedef Tarih: Hiçbir büyük olayın olmadığı sakin bir tarih seçiyoruz (Örn: 1 Kasım 2022)
    target_date = pd.to_datetime("2022-11-01")

    print("\n2. Sahte Alarm (False Positive) Simülasyonu Başlıyor...\n")
    print("Test Dönemi: 1 Mayıs 2022 - 1 Kasım 2022 (Sakin Dönem)\n")

    for grid in test_grids:
        baseline = fay_anatomisi[grid]
        grid_df = df[df['grid_key'] == grid].copy()
        grid_df = grid_df[grid_df['ParsedDate'] < target_date]

        print(f"--- Kontrol Gridi ({grid}) ---")
        print(f"  > Normal Median = {baseline['median_b']}, MAD = {baseline['mad_std']}")

        start_sim_date = target_date - timedelta(days=180)
        current_date = start_sim_date

        min_z = 0
        alarm_count = 0

        while current_date <= target_date:
            window_start = current_date - timedelta(days=365)
            past_quakes = grid_df[(grid_df['ParsedDate'] > window_start) & (grid_df['ParsedDate'] <= current_date)]

            if len(past_quakes) >= 15:
                eval_quakes = past_quakes.tail(50)[mag_col].tolist()
                b_val = calculate_b_value_gr(eval_quakes, mc=2.0)

                if b_val:
                    z_score = (b_val - baseline['median_b']) / baseline['mad_std']
                    if z_score < min_z:
                        min_z = z_score
                    if z_score <= -1.5:
                        alarm_count += 1

            current_date += timedelta(days=1)

        if alarm_count > 0:
            print(f"  [BAŞARISIZ] Sistem bu sakin dönemde {alarm_count} gün boyunca SAHTE ALARM verdi! (En dip Z: {min_z:.2f})\n")
        else:
            print(f"  [BAŞARILI] Sistem sessiz kaldı. Sahte alarm yok. (En dip Z: {min_z:.2f})\n")

if __name__ == "__main__":
    run_false_positive_test()