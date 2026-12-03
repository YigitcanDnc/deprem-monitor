import pandas as pd

# CSV dosyasını oku
csv_path = 'z_score_logs/z_series_37.5_37.0.csv'

try:
    df = pd.read_csv(csv_path)
    df['date'] = pd.to_datetime(df['date'])
    
    # Alarmın tetiklendiği anları (0'dan 1'e geçtiği günleri) bul
    df['alarm_shift'] = df['is_alarm'].diff()
    triggers = df[df['alarm_shift'] == 1]
    
    print("\n--- MARAŞ FAYI 10 YILLIK KİLİTLENME (ALARM) GÜNLÜĞÜ ---")
    
    if triggers.empty:
        print("10 yıl boyunca hiçbir tetiklenme bulunamadı.")
    else:
        for idx, row in triggers.iterrows():
            days_before = (pd.to_datetime("2023-02-06") - row['date']).days
            print(f"Tarih: {row['date'].strftime('%Y-%m-%d')} | Z-Skoru: {row['z_score']:.2f} | Depreme Kalan Gün: {days_before}")
            
    print("-" * 55 + "\n")

except FileNotFoundError:
    print(f"HATA: {csv_path} dosyası bulunamadı. Önce backtest'i çalıştırmalısın.")