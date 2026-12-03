# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import json
import os
from datetime import timedelta

def calculate_b_value_gr(magnitudes, mc=2.0):
    valid_mags = [m for m in magnitudes if m >= mc]
    if len(valid_mags) < 15:
        return None
    mean_mag = np.mean(valid_mags)
    if mean_mag <= (mc - 0.05):
        return None
    return (1.0 / (mean_mag - (mc - 0.05))) / np.log(10)

def run_backtest(csv_filename="afad_2012_2026_temiz.csv", baseline_file="fay_anatomisi.json"):
    print("1. Veriler ve Referanslar Yükleniyor...")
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

    targets = {
        "Elazığ (2020)": {"grid": "38.0,39.0", "date": "2020-01-24"},
        "Maraş (2023)": {"grid": "37.5,37.0", "date": "2023-02-06"}
    }

    print("\n2. Backtesting Simülasyonu Başlıyor (10 Yıllık Olay Günlüğü & CSV Çıktısı)...\n")
    
    # Çıktı klasörü oluştur
    if not os.path.exists('z_score_logs'):
        os.makedirs('z_score_logs')

    for name, info in targets.items():
        grid = info['grid']
        target_date = pd.to_datetime(info['date'])

        if grid not in fay_anatomisi:
            continue

        baseline = fay_anatomisi[grid]
        grid_df = df[df['grid_key'] == grid].copy()
        grid_df = grid_df[grid_df['ParsedDate'] < target_date]

        fixed_threshold = -1.20
        adaptive_threshold = fixed_threshold * (0.15 / baseline['mad_std'])
        if adaptive_threshold > -0.50:
            adaptive_threshold = -0.50

        print(f"--- {name} Simülasyonu ({grid}) ---")
        print(f"  > Fayın Normali: Median = {baseline['median_b']}, Oynaklık (MAD) = {baseline['mad_std']}")
        print(f"  > Dinamik Alarm Eşiği: {adaptive_threshold:.2f}")

        start_sim_date = pd.to_datetime("2013-01-01")
        current_date = start_sim_date

        min_z = 0
        consecutive_alarm_days = 0
        
        # DeepSeek'in Önerisi: Olay Günlüğü Listesi
        alarm_events = []
        
        # CSV Dosyası Hazırlığı
        csv_path = f"z_score_logs/z_series_{grid.replace(',', '_')}.csv"
        csv_file = open(csv_path, "w", encoding='utf-8')
        csv_file.write("date,z_score,is_alarm\n")

        while current_date <= target_date:
            window_start = current_date - timedelta(days=365)
            past_quakes = grid_df[(grid_df['ParsedDate'] > window_start) & (grid_df['ParsedDate'] <= current_date)]

            if len(past_quakes) >= 15:
                eval_quakes = past_quakes.tail(50)[mag_col].tolist()
                b_val = calculate_b_value_gr(eval_quakes, mc=2.0)

                if b_val:
                    z_score = (b_val - baseline['median_b']) / baseline['mad_std']
                    is_alarm = 0
                    
                    if z_score < min_z:
                        min_z = z_score

                    if z_score <= adaptive_threshold:
                        consecutive_alarm_days += 1
                        if consecutive_alarm_days >= 3:
                            days_before = (target_date - current_date).days
                            
                            # Yeni bir alarm olayını günlüğe kaydet
                            alarm_events.append({
                                "date": current_date.date(),
                                "days_before": days_before,
                                "z_score": round(z_score, 2)
                            })
                            is_alarm = 1
                    else:
                        consecutive_alarm_days = 0
                        
                    # Her günün verisini CSV'ye yaz (Zaman Serisi)
                    csv_file.write(f"{current_date.date()},{z_score:.4f},{is_alarm}\n")

            current_date += timedelta(days=1)
            
        csv_file.close()

        # Olay Günlüğünü Süz (Son 1 Yıl Filtresi)
        recent_alarms = [a for a in alarm_events if a['days_before'] <= 365]
        
        if recent_alarms:
            # Depreme en yakın olanı bul (days_before değeri en KÜÇÜK olan)
            closest_alarm = min(recent_alarms, key=lambda x: x['days_before'])
            print(f"  [GÜNCEL ALARM] Depreme {closest_alarm['days_before']} gün kala KALICI kilitlenme! (Z = {closest_alarm['z_score']})")
        elif alarm_events:
            print(f"  [ESKİ ALARM] 10 yıl içinde kilitlenmeler oldu ama depreme SON 1 YIL KALA eşik aşılamadı.")
        else:
            print("  [SİNYAL YOK] 10 yıl boyunca eşik hiç aşılamadı.")
            
        print(f"  > Tüm süreçte radarın gördüğü en dip Z-Skoru: {min_z:.2f}")
        print(f"  > 10 yıllık EKG verisi kaydedildi: {csv_path}\n")

if __name__ == "__main__":
    run_backtest()