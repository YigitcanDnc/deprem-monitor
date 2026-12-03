# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from collections import Counter
import json

# --- AKI-UTSU B-DEGERI HESAPLAMA ---
def calculate_mc_and_b(magnitudes):
    if len(magnitudes) < 50: return None, len(magnitudes)
    
    mags_rounded = np.round(magnitudes, 1)
    counts = Counter(mags_rounded)
    if not counts: return None, 0
    
    maxc = max(counts.keys(), key=lambda k: counts[k])
    mc = maxc + 0.2 
    
    valid_mags = [m for m in magnitudes if m >= mc]
    n_valid = len(valid_mags)
    
    if n_valid < 50: 
        return None, n_valid
    
    mean_mag = np.mean(valid_mags)
    try:
        b_val = np.log10(np.e) / (mean_mag - (mc - 0.05))
        return round(b_val, 3), n_valid
    except:
        return None, n_valid

print("Zemin Etudu Basladi. AFAD verisi okunuyor...")

try:
    df = pd.read_csv('afad_katalog.csv', encoding='utf-8')
except UnicodeDecodeError:
    df = pd.read_csv('afad_katalog.csv', encoding='iso-8859-9')

df['ParsedDate'] = pd.to_datetime(df['Date'], format='%d/%m/%Y %H:%M:%S', errors='coerce')

# --- YENİ: TEMPORAL HOMOJENLİK FİLTRESİ (Son 5 Yıl) ---
# Agin stabil oldugu 2021 ve sonrasi verileri aliyoruz
df = df[df['ParsedDate'] >= pd.Timestamp('2021-01-01')]
df = df[df['Magnitude'] >= 1.0]

min_date = df['ParsedDate'].min().strftime('%d.%m.%Y')
max_date = df['ParsedDate'].max().strftime('%d.%m.%Y')
print(f"\nRafine Edilmis Tarih Araligi: {min_date} - {max_date}")

df = df.dropna(subset=['Latitude', 'Longitude', 'Magnitude'])

df['grid_lat'] = np.floor(df['Latitude'] / 0.5) * 0.5
df['grid_lon'] = np.floor(df['Longitude'] / 0.5) * 0.5

baselines = {}
skipped_count = 0

print("\nBolgelerin 5 yillik (Stabil Ag) stres ortalamalari hesaplaniyor...\n")

for (lat, lon), group in df.groupby(['grid_lat', 'grid_lon']):
    b_val, n_valid = calculate_mc_and_b(group['Magnitude'].values)
    
    if b_val is not None:
        baselines[f"{lat},{lon}"] = b_val
    else:
        if n_valid > 0:
            print(f"ATLANDI ({lat},{lon}): Sadece {n_valid} gecerli deprem (Min: 50)")
            skipped_count += 1

with open('baseline_b_values.json', 'w', encoding='utf-8') as f:
    json.dump(baselines, f, indent=4)

print(f"\nTamamlandi! {len(baselines)} grid basariyla kaydedildi.")
print(f"{skipped_count} grid, istatistiksel gurultu (yetersiz veri) sebebiyle atlandi.")