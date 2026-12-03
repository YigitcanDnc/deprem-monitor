# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import json
import os
from datetime import timedelta

def calculate_b_value_gr(magnitudes, mc=2.0):
    """Gutenberg-Richter b-değerini Maksimum Olabilirlik (ML) ile hesaplar."""
    valid_mags = [m for m in magnitudes if m >= mc]
    if len(valid_mags) < 15:  # İstatistiki kararlılık için minimum eşik
        return None
        
    mean_mag = np.mean(valid_mags)
    if mean_mag <= (mc - 0.05):
        return None
        
    b_val = (1.0 / (mean_mag - (mc - 0.05))) / np.log(10)
    return b_val

def build_baseline(csv_filename="afad_2012_2026_temiz.csv", output_filename="fay_anatomisi.json"):
    if not os.path.exists(csv_filename):
        print(f"HATA: {csv_filename} bulunamadı!")
        return

    print("1. AFAD Kataloğu yükleniyor ve temizleniyor...")
    # 'windows-1254' encoding'i AFAD'daki Türkçe karakterleri (ı, ğ, vb.) okumak için
    df = pd.read_csv(csv_filename, sep=None, engine='python', encoding='windows-1254', encoding_errors='replace')
    
    # Kolon isimlerini standardize etme
    df.columns = [col.lower().strip() for col in df.columns]
    
    lat_col = next((c for c in df.columns if 'lat' in c or 'enlem' in c), None)
    lon_col = next((c for c in df.columns if 'lon' in c or 'boylam' in c), None)
    mag_col = next((c for c in df.columns if 'mag' in c or 'büyüklük' in c or 'buyukluk' in c), None)
    time_col = next((c for c in df.columns if 'date' in c or 'time' in c or 'tarih' in c or 'zaman' in c), None)
    
    if not all([lat_col, lon_col, mag_col, time_col]):
        print("HATA: CSV dosyasında gerekli kolonlar (Enlem, Boylam, Büyüklük, Tarih) bulunamadı.")
        return

    df[lat_col] = pd.to_numeric(df[lat_col], errors='coerce')
    df[lon_col] = pd.to_numeric(df[lon_col], errors='coerce')
    df[mag_col] = pd.to_numeric(df[mag_col], errors='coerce')
    
    # UserWarning'i susturmak için dayfirst=True eklendi
    df['ParsedDate'] = pd.to_datetime(df[time_col], dayfirst=True, errors='coerce')
    
    # Eksik verileri at ve kronolojik (eskiden yeniye) sırala
    df = df.dropna(subset=[lat_col, lon_col, mag_col, 'ParsedDate'])
    df = df.sort_values('ParsedDate').reset_index(drop=True)
    print(f"Toplam geçerli deprem sayısı: {len(df)}")

    # 0.5 derecelik Grid'lere ayırma
    df['grid_lat'] = np.floor(df[lat_col] / 0.5) * 0.5
    df['grid_lon'] = np.floor(df[lon_col] / 0.5) * 0.5
    df['grid_key'] = df['grid_lat'].astype(str) + "," + df['grid_lon'].astype(str)

    fay_anatomisi = {}
    total_grids = df['grid_key'].nunique()
    processed = 0

    print("2. Hibrit Bloklama (Max 12 ay / Min 50 deprem) başlatılıyor...")
    
    for grid_key, grid_df in df.groupby('grid_key'):
        processed += 1
        if processed % 100 == 0:
            print(f"İşlenen Grid: {processed}/{total_grids}")

        b_values = []
        current_window_mags = []
        window_start_time = None
        
        for idx, row in grid_df.iterrows():
            if window_start_time is None:
                window_start_time = row['ParsedDate']
                
            current_window_mags.append(row[mag_col])
            days_passed = (row['ParsedDate'] - window_start_time).days
            
            # Hibrit Kural 1: 50 depreme ulaşıldıysa bloğu kapat ve b hesapla
            if len(current_window_mags) == 50:
                if days_passed <= 365:
                    b_val = calculate_b_value_gr(current_window_mags, mc=2.0)
                    if b_val and 0.4 < b_val < 2.5: # Mantıksız b-değerlerini filtrele
                        b_values.append(b_val)
                # Yeni blok için sıfırla
                current_window_mags = []
                window_start_time = None
                
            # Hibrit Kural 2: 50 depreme ulaşamadan 12 ay geçtiyse bloğu geçersiz say ve sıfırla
            elif days_passed > 365:
                current_window_mags = [row[mag_col]]
                window_start_time = row['ParsedDate']

        # Z-Score için minimum 12 geçerli blok kuralı (Robust İstatistik)
        if len(b_values) >= 12:
            median_b = float(np.median(b_values))
            
            # MAD hesaplaması ve 1.4826 katsayısı ile standart sapmaya dönüştürme
            mad = float(np.median(np.abs(np.array(b_values) - median_b)))
            robust_std = 1.4826 * mad
            
            # Standart sapması sıfıra çok yakın olanları engelle (Z-score patlamasın)
            if robust_std > 0.01: 
                fay_anatomisi[grid_key] = {
                    "median_b": round(median_b, 3),
                    "mad_std": round(robust_std, 3),
                    "n_windows": len(b_values)
                }

    print(f"3. İşlem Tamamlandı! {total_grids} gridin {len(fay_anatomisi)} tanesi Z-Score sözlüğüne girmeyi başardı.")
    
    with open(output_filename, 'w', encoding='utf-8') as f:
        json.dump(fay_anatomisi, f, indent=4, ensure_ascii=False)
    print(f"Fay anatomisi başarıyla '{output_filename}' dosyasına kaydedildi.")

if __name__ == "__main__":
    build_baseline(csv_filename="afad_2012_2026_temiz.csv", output_filename="fay_anatomisi.json")