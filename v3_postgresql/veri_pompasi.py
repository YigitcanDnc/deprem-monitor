# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import psycopg2
from psycopg2.extras import execute_values
from datetime import timedelta
import os
from dotenv import load_dotenv

load_dotenv()

def calculate_b_value_gr(magnitudes, mc=2.0):
    valid_mags = [m for m in magnitudes if m >= mc]
    if len(valid_mags) < 15:
        return None
    mean_mag = np.mean(valid_mags)
    if mean_mag <= (mc - 0.05):
        return None
    return (1.0 / (mean_mag - (mc - 0.05))) / np.log(10)

def komsu_gridleri_bul(merkez_lat, merkez_lon, step=0.25):
    gridler = []
    for d_lat in [-step, 0, step]:
        for d_lon in [-step, 0, step]:
            gridler.append(f"{merkez_lat + d_lat},{merkez_lon + d_lon}")
    return gridler

def run_data_pump(csv_filename="afad_2012_2026_temiz.csv"):
    print("1. Veritabanı bağlantısı kuruluyor...")
    conn = psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost")
    )
    cur = conn.cursor()

    print("2. Sismik katalog yükleniyor...")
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

    df['grid_lat'] = np.floor(df[lat_col] / 0.25) * 0.25
    df['grid_lon'] = np.floor(df[lon_col] / 0.25) * 0.25
    df['grid_key'] = df['grid_lat'].astype(str) + "," + df['grid_lon'].astype(str)

    hedef_bolgeler = {
        "Elazığ ve Çevresi": {"lat": 38.25, "lon": 38.75, "target_date": "2020-01-24"},
        "Maraş ve Çevresi": {"lat": 37.00, "lon": 37.00, "target_date": "2023-02-06"}
    }

    tarancak_gridler = {}
    for bolge, info in hedef_bolgeler.items():
        komsular = komsu_gridleri_bul(info['lat'], info['lon'])
        for k in komsular:
            tarancak_gridler[k] = info['target_date']

    print(f"\n3. Toplam {len(tarancak_gridler)} pafta için 10 Yıllık Veri Pompası Başlıyor...")

    FIXED_THRESHOLD = -1.50  # Claude'un isyan ettiği o sabit eşik

    for grid, t_date_str in tarancak_gridler.items():
        target_date = pd.to_datetime(t_date_str)
        grid_df = df[df['grid_key'] == grid].copy()
        grid_df = grid_df[grid_df['ParsedDate'] < target_date]

        if len(grid_df) < 50:
            print(f"  [ATLANDI] {grid} -> Yeterli veri yok.")
            continue

        start_date = pd.to_datetime("2013-01-01")
        current_date = start_date
        historical_b = []

        while current_date <= target_date:
            past_quakes = grid_df[(grid_df['ParsedDate'] > (current_date - timedelta(days=365))) & (grid_df['ParsedDate'] <= current_date)]
            if len(past_quakes) >= 15:
                b_val = calculate_b_value_gr(past_quakes.tail(50)[mag_col].tolist())
                if b_val: historical_b.append(b_val)
            current_date += timedelta(days=5)

        if len(historical_b) < 12:
            print(f"  [ATLANDI] {grid} -> İstatistiksel pencere yetersiz.")
            continue

        median_b = np.median(historical_b)
        mad_std = 1.4826 * np.median(np.abs(historical_b - median_b))
        if mad_std == 0: mad_std = 0.05
        
        cur.execute("""
            INSERT INTO fay_referans (grid_key, median_b, mad_std, adaptive_threshold)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (grid_key) DO UPDATE SET 
            median_b = EXCLUDED.median_b, mad_std = EXCLUDED.mad_std, adaptive_threshold = EXCLUDED.adaptive_threshold;
        """, (grid, float(median_b), float(mad_std), FIXED_THRESHOLD))

        print(f"  [EKLENDİ] {grid} -> Veritabanına işleniyor... (Sabit Eşik: {FIXED_THRESHOLD})")

        current_date = pd.to_datetime("2014-01-01")
        gunluk_kayitlar = []

        while current_date <= target_date:
            past_quakes = grid_df[(grid_df['ParsedDate'] > (current_date - timedelta(days=365))) & (grid_df['ParsedDate'] <= current_date)]
            if len(past_quakes) >= 15:
                b_val = calculate_b_value_gr(past_quakes.tail(50)[mag_col].tolist())
                if b_val:
                    z_score = (b_val - median_b) / mad_std
                    is_alarm = 1 if z_score <= FIXED_THRESHOLD else 0
                    gunluk_kayitlar.append((grid, current_date.strftime('%Y-%m-%d'), float(z_score), is_alarm))
            current_date += timedelta(days=1)

        # Hatalı alarm verilerini güncellesin diye DO UPDATE SET ekledim
        if gunluk_kayitlar:
            execute_values(cur, """
                INSERT INTO z_score_gunlugu (grid_key, tarih, z_score, is_alarm)
                VALUES %s
                ON CONFLICT (grid_key, tarih) DO UPDATE SET
                z_score = EXCLUDED.z_score, is_alarm = EXCLUDED.is_alarm;
            """, gunluk_kayitlar)

        conn.commit()

    cur.close()
    conn.close()
    print("\n[TAMAMLANDI] Sabit eşik ve güvenli bağlantı ile veriler güncellendi!")

if __name__ == "__main__":
    run_data_pump()