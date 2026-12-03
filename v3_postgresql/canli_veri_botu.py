# -*- coding: utf-8 -*-
import os
import requests
import psycopg2
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from dotenv import load_dotenv

load_dotenv()

def get_db_connection():
    return psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost")
    )

def calculate_b_value_gr(magnitudes, mc=2.0):
    valid_mags = [m for m in magnitudes if m >= mc]
    if len(valid_mags) < 15:
        return None
    mean_mag = np.mean(valid_mags)
    if mean_mag <= (mc - 0.05):
        return None
    return (1.0 / (mean_mag - (mc - 0.05))) / np.log(10)

def afad_canli_veri_cek_ve_isleri_bitir(csv_filename="afad_2012_2026_temiz.csv"):
    print("1. AFAD API'sine bağlanılıyor (Canlı Veri Hattı)...")
    
    # Python mevzuatına uygun (timezone-aware) güncel tarih kullanımı
    bitis = datetime.now(timezone.utc)
    baslangic = bitis - timedelta(days=1)
    bugunun_tarihi = bitis.strftime('%Y-%m-%d')
    
    url = "https://deprem.afad.gov.tr/apiv2/event/filter"
    params = {
        "start": baslangic.strftime("%Y-%m-%dT%H:%M:%S"),
        "end": bitis.strftime("%Y-%m-%dT%H:%M:%S"),
        "minmag": 1.0
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        if response.status_code != 200:
            print(f"[HATA] AFAD sunucusu yanıt vermedi. Kod: {response.status_code}")
            return
        depremler = response.json()
        print(f"[BAŞARILI] AFAD'dan son 24 saate ait {len(depremler)} adet deprem çekildi.")
    except Exception as e:
        print(f"[HATA] Bağlantı kurulamadı: {e}")
        return

    if not depremler:
        print("Son 24 saatte kaydedilen M>=1.0 deprem yok. Sistem güncel.")
        return

    print("2. Taze veriler veritabanına basılıyor...")
    conn = get_db_connection()
    cur = conn.cursor()
    
    cur.execute("""
        CREATE TABLE IF NOT EXISTS canli_depremler (
            event_id VARCHAR(50) PRIMARY KEY,
            tarih TIMESTAMP,
            enlem NUMERIC,
            boylam NUMERIC,
            derinlik NUMERIC,
            buyukluk NUMERIC,
            grid_key VARCHAR(20)
        );
    """)
    
    yeni_kayit_sayisi = 0
    etkilenen_gridler = set()

    for d in depremler:
        event_id = str(d.get("eventID", ""))
        tarih = d.get("date")
        enlem = float(d.get("latitude", 0))
        boylam = float(d.get("longitude", 0))
        derinlik = float(d.get("depth", 0))
        buyukluk = float(d.get("magnitude", 0))
        
        grid_lat = np.floor(enlem / 0.25) * 0.25
        grid_lon = np.floor(boylam / 0.25) * 0.25
        grid_key = f"{grid_lat},{grid_lon}"
        
        try:
            cur.execute("""
                INSERT INTO canli_depremler 
                (event_id, tarih, enlem, boylam, derinlik, buyukluk, grid_key)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (event_id) DO NOTHING;
            """, (event_id, tarih, enlem, boylam, derinlik, buyukluk, grid_key))
            
            if cur.rowcount > 0:
                yeni_kayit_sayisi += 1
                etkilenen_gridler.add(grid_key)
                
        except Exception as e:
            pass
            
    conn.commit()
    print(f"[BİLGİ] {yeni_kayit_sayisi} yeni deprem işlendi. Hareket gören grid sayısı: {len(etkilenen_gridler)}")

    if not etkilenen_gridler:
        print("Mevcut gridlerimizde Z-skorunu değiştirecek yeni bir hareket yok. İşlem tamam.")
        cur.close()
        conn.close()
        return

    print("3. Etkilenen Gridler İçin Z-Skoru Güncelleniyor...")
    
    # Geçmiş verileri okuyoruz (Sadece büyüklük ve lokasyon lazım)
    df_hist = pd.read_csv(csv_filename, sep=None, engine='python', encoding='windows-1254', encoding_errors='replace')
    df_hist.columns = [col.lower().strip() for col in df_hist.columns]
    
    lat_col = next((c for c in df_hist.columns if 'lat' in c or 'enlem' in c), None)
    lon_col = next((c for c in df_hist.columns if 'lon' in c or 'boylam' in c), None)
    mag_col = next((c for c in df_hist.columns if 'mag' in c or 'büyüklük' in c or 'buyukluk' in c), None)

    df_hist['grid_lat'] = np.floor(pd.to_numeric(df_hist[lat_col], errors='coerce') / 0.25) * 0.25
    df_hist['grid_lon'] = np.floor(pd.to_numeric(df_hist[lon_col], errors='coerce') / 0.25) * 0.25
    df_hist['grid_key'] = df_hist['grid_lat'].astype(str) + "," + df_hist['grid_lon'].astype(str)

    # Veritabanından fay referanslarını alalım (median_b, mad_std, threshold)
    cur.execute("SELECT grid_key, median_b, mad_std, adaptive_threshold FROM fay_referans")
    referanslar = {row[0]: {'median_b': float(row[1]), 'mad_std': float(row[2]), 'esik': float(row[3])} for row in cur.fetchall()}

    guncellenen_grid_sayisi = 0

    for grid in etkilenen_gridler:
        if grid not in referanslar:
            continue # Takip etmediğimiz/referansı olmayan gridleri atla

        # 1. O gridin geçmiş CSV'deki büyüklüklerini al
        gecmis_mag = df_hist[df_hist['grid_key'] == grid][mag_col].dropna().tolist()

        # 2. O gridin veritabanındaki YENİ (canlı) büyüklüklerini al
        cur.execute("SELECT buyukluk FROM canli_depremler WHERE grid_key = %s ORDER BY tarih ASC", (grid,))
        yeni_mag = [float(row[0]) for row in cur.fetchall()]

        # 3. İkisini birleştir ve son 50'yi al
        toplam_mag = gecmis_mag + yeni_mag
        son_50_mag = toplam_mag[-50:]

        b_val = calculate_b_value_gr(son_50_mag)
        
        if b_val:
            ref = referanslar[grid]
            z_score = (b_val - ref['median_b']) / ref['mad_std']
            is_alarm = 1 if z_score <= ref['esik'] else 0

            # 4. Yeni Z-skorunu bugünün tarihiyle PostgreSQL'e upsert et
            cur.execute("""
                INSERT INTO z_score_gunlugu (grid_key, tarih, z_score, is_alarm)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (grid_key, tarih) DO UPDATE SET
                z_score = EXCLUDED.z_score, is_alarm = EXCLUDED.is_alarm;
            """, (grid, bugunun_tarihi, float(z_score), is_alarm))
            
            guncellenen_grid_sayisi += 1

    conn.commit()
    cur.close()
    conn.close()

    print(f"\n[TAMAMLANDI] {guncellenen_grid_sayisi} adet gridin Z-Skoru anlık olarak hesaplandı ve canlı sisteme aktarıldı!")

if __name__ == "__main__":
    afad_canli_veri_cek_ve_isleri_bitir()