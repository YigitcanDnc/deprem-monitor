# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from datetime import timedelta

def calculate_b_value_gr(magnitudes, mc=2.0):
    valid_mags = [m for m in magnitudes if m >= mc]
    if len(valid_mags) < 15:
        return None
    mean_mag = np.mean(valid_mags)
    if mean_mag <= (mc - 0.05):
        return None
    return (1.0 / (mean_mag - (mc - 0.05))) / np.log(10)

def run_high_res_backtest(csv_filename="afad_2012_2026_temiz.csv"):
    print("1. Yüksek Çözünürlüklü Veri Kataloğu Yükleniyor (0.25° Sınırları)...")
    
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

    # KRİTİK DEĞİŞİKLİK: 0.25 derece çözünürlük kalıbı
    df['grid_lat'] = np.floor(df[lat_col] / 0.25) * 0.25
    df['grid_lon'] = np.floor(df[lon_col] / 0.25) * 0.25
    df['grid_key'] = df['grid_lat'].astype(str) + "," + df['grid_lon'].astype(str)

    # İlgili depremlerin çevresindeki 0.25'lik alt paftalar
    target_zones = {
        "Elazığ (2020) Paftaları": {
            "date": "2020-01-24",
            "grids": ["38.25,39.0", "38.0,39.0", "38.25,38.75"]
        },
        "Maraş (2023) Paftaları": {
            "date": "2023-02-06",
            "grids": ["37.25,37.0", "37.5,37.0", "37.0,37.0", "37.25,37.25"]
        }
    }

    print("\n2. Dinamik Baseline Üretimi ve SimüLSYON Başlıyor...\n")

    for zone_name, info in target_zones.items():
        target_date = pd.to_datetime(info['date'])
        print(f"=== {zone_name} Analizi ===")
        
        for grid in info['grids']:
            grid_df = df[df['grid_key'] == grid].copy()
            # Geleceği görmeyi engelle
            grid_df = grid_df[grid_df['ParsedDate'] < target_date]
            
            if len(grid_df) < 50:
                print(f"  Pafta {grid} -> Yetersiz veri (Deprem sayısı < 50), atlandı.")
                continue

            # --- DİNAMİK BASELINE HESABI (0.25° İÇİN ON-THE-FLY) ---
            start_date = pd.to_datetime("2013-01-01")
            current_date = start_date
            historical_b_values = []

            while current_date <= target_date:
                window_start = current_date - timedelta(days=365)
                past_quakes = grid_df[(grid_df['ParsedDate'] > window_start) & (grid_df['ParsedDate'] <= current_date)]
                
                if len(past_quakes) >= 15:
                    eval_quakes = past_quakes.tail(50)[mag_col].tolist()
                    b_val = calculate_b_value_gr(eval_quakes, mc=2.0)
                    if b_val:
                        historical_b_values.append(b_val)
                current_date += timedelta(days=5) # Hız için 5 gün adımla baseline kuruyoruz

            if len(historical_b_values) < 12:
                print(f"  Pafta {grid} -> Yetersiz istatistiksel pencere, atlandı.")
                continue

            # Paftaya özel Robust İstatistikler
            median_b = np.median(historical_b_values)
            mad_std = 1.4826 * np.median(np.abs(historical_b_values - median_b))
            
            if mad_std == 0: 
                mad_std = 0.05 # Sıfıra bölme emniyeti

            # Adaptif Eşik Ayarı
            adaptive_threshold = -1.20 * (0.15 / mad_std)
            if adaptive_threshold > -0.50: adaptive_threshold = -0.50

            print(f"  > Pafta [{grid}] | Dinamik Median: {median_b:.3f} | MAD: {mad_std:.3f} | Eşik: {adaptive_threshold:.2f}")

            # --- BACKTEST TARAMASI (SON 1 YIL) ---
            sim_start = target_date - timedelta(days=365)
            current_date = sim_start
            min_z = 0
            consecutive_days = 0
            alarm_triggered = False
            alarm_day = None

            while current_date <= target_date:
                window_start = current_date - timedelta(days=365)
                past_quakes = grid_df[(grid_df['ParsedDate'] > window_start) & (grid_df['ParsedDate'] <= current_date)]

                if len(past_quakes) >= 15:
                    eval_quakes = past_quakes.tail(50)[mag_col].tolist()
                    b_val = calculate_b_value_gr(eval_quakes, mc=2.0)
                    
                    if b_val:
                        z_score = (b_val - median_b) / mad_std
                        if z_score < min_z:
                            min_z = z_score
                        
                        if z_score <= adaptive_threshold:
                            consecutive_days += 1
                            if consecutive_days >= 3 and not alarm_triggered:
                                alarm_triggered = True
                                alarm_day = (target_date - current_date).days
                        else:
                            consecutive_days = 0

                current_date += timedelta(days=1)

            if alarm_triggered:
                print(f"    [ALARM TETİKLENDİ] Depreme {alarm_day} gün kala kilitlenme yakalandı! (En dip Z: {min_z:.2f})")
            else:
                print(f"    [SESSİZ] Son 1 yılda alarm yok. (En dip Z: {min_z:.2f})")
        print()

if __name__ == "__main__":
    run_high_res_backtest()