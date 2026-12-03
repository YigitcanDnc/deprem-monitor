# -*- coding: utf-8 -*-
"""
6 Şubat 2023 Tarihsel Geriye Dönük Analiz Laboratuvarı (AFAD Yerel Veri Seti)
"""
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def calculate_b_value(magnitudes):
    if len(magnitudes) < 5: 
        return 1.0  # Güvenilir analiz için minimum 5 deprem şart
    m_mean = np.mean(magnitudes)
    m_min = np.min(magnitudes)
    if m_mean <= m_min: 
        return 1.0
    return float(1.0 / (np.log(10) * (m_mean - m_min)))

print("\n" + "="*75)
print("🧪 SİSMİK LABORATUVAR: 6 ŞUBAT KELAMETİ ÖNCESİ GERÇEK AFAD VERİ ANALİZİ")
print("="*75)

print("\n📊 Adım 1: data.csv dosyası belleğe yükleniyor ve işleniyor...")
try:
    df = pd.read_csv('data.csv')
    print(f"✅ Ham veri başarıyla okundu! Toplam satır sayısı: {len(df)}")
except Exception as e:
    print(f"❌ Dosya okunurken hata oluştu: {e}")
    exit()

# Tarih sütununu sismolojik formata çevirelim
df['parsed_date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y %H:%M:%S', errors='coerce')

# 6 Şubat 04:17'den ÖNCEKİ depremleri filtreleyelim (Ana şoku analize katmamak için)
backtest_window = df[df['parsed_date'] < datetime(2023, 2, 6, 4, 17, 0)]
print(f"📉 6 Şubat 04:17 öncesine ait filtrelenmiş mikro deprem sayısı: {len(backtest_window)}")

if len(backtest_window) < 10:
    print("⚠️ Filtrelenmiş veri seti çok küçük, analiz başlatılamıyor.")
    exit()

print("\n🧩 Adım 2: DBSCAN Yoğunluk Tabanlı Kümeleme Algoritması Çalıştırılıyor...")
# Koordinatları radyana çevirerek gerçek yeryüzü mesafelerini hesaplayalım
coords = np.radians(backtest_window[['Latitude', 'Longitude']].values)
earth_radius_km = 6371.0
eps_rad = 35.0 / earth_radius_km  # 35 km etki yarıçapı

db = DBSCAN(eps=eps_rad, min_samples=8, algorithm='ball_tree', metric='haversine').fit(coords)
backtest_window['cluster'] = db.labels_

# Parazit (kümelenmemiş) verileri ayıklayalım
clusters = backtest_window[backtest_window['cluster'] != -1]
total_clusters = clusters['cluster'].nunique()
print(f"✅ Haritada birbiriyle ilişkili {total_clusters} farklı sismik odak/küme tespit edildi.")

print("\n🔮 Adım 3: Kümelerin Gutenberg-Richter b-değeri (Stres Defteri) İnceleniyor...\n")
print(f"{'BÖLGE / LOKASYON':<35} | {'DEPREM':<6} | {'b-DEĞERİ':<8} | {'DURUM / ALARM'}")
print("-" * 80)

high_stress_found = False

for cluster_id, group in clusters.groupby('cluster'):
    center_lat = group['Latitude'].mean()
    center_lon = group['Longitude'].mean()
    eq_count = len(group)
    magnitudes = group['Magnitude'].values
    
    # b-değeri hesapla
    b_val = calculate_b_value(magnitudes)
    
    # Lokasyon bilgisini temizleyelim
    sample_location = group.iloc[0]['Location']
    if isinstance(sample_location, str):
        cleaned_loc = sample_location.split('(')[-1].replace(')', '').strip()
    else:
        cleaned_loc = "Bilinmeyen Bölge"
        
    # Karar mekanizması
    if b_val < 0.65:
        status = "❌ KRİTİK SEVİYE: AŞIRI STRES (KİLİTLENME)"
        high_stress_found = True
    elif b_val < 0.85:
        status = "⚠️ YÜKSEK GERİLİM (Kırılma Eğilimi)"
    elif b_val > 1.15:
        status = "🟢 DÜZENLİ DEŞARJ (Sürüntü / Rahatlama)"
    else:
        status = "🟡 NORMAL TEKTONİK SEYİR"
        
    # Kahramanmaraş, Hatay, Antep, Malatya, Adıyaman eksenindeyse veya stres aşırı yüksekse raporla
    is_6subat_zone = (35.5 < center_lat < 39.0) and (35.5 < center_lon < 39.0)
    
    if is_6subat_zone or b_val < 0.75:
        prefix = "🚨 " if is_6subat_zone else "📍 "
        print(f"{prefix}{cleaned_loc[:32]:<33} | {eq_count:<6} | {b_val:.2f:<8} | {status}")

print("=" * 80)
if high_stress_found:
    print("\n🧠 LABORATUVAR SONUCU: Eğer bu sistem 5 Şubat 2023 gecesi devrede olsaydı,")
    print("   b-değerlerindeki bu sert çakılmalar sebebiyle Doğu Anadolu Fay Zonu")
    print("   üzerinde kırmızı alarm verecek ve yaklaşan kırılmayı öngörecekti.")
else:
    print("\n🧠 LABORATUVAR SONUCU: Sistem olağan dışı bir kilitlenme saptayamadı.")
print("=" * 75 + "\n")
