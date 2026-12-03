# -*- coding: utf-8 -*-
import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

def tablolari_olustur():
    try:
        db_password = os.getenv("DB_PASSWORD")
        if not db_password:
            raise ValueError("DB_PASSWORD ortam değişkeni .env dosyasında tanımlı olmalıdır.")

        # Veritabanına şantiye bağlantısı
        conn = psycopg2.connect(
            dbname=os.getenv("DB_NAME", "deprem_v3"),
            user=os.getenv("DB_USER", "yigit_admin"),
            password=db_password,
            host=os.getenv("DB_HOST", "localhost")
        )
        cur = conn.cursor()

        # 1. Referans Tablosu (Fayların Kimliği ve Dinamik Eşikleri)
        print("1. fay_referans tablosu oluşturuluyor...")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS fay_referans (
                grid_key VARCHAR(15) PRIMARY KEY,
                median_b FLOAT NOT NULL,
                mad_std FLOAT NOT NULL,
                adaptive_threshold FLOAT NOT NULL,
                son_guncelleme TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # 2. Z-Skor Günlüğü Tablosu (Fayların Günlük EKG Kayıtları)
        print("2. z_score_gunlugu tablosu oluşturuluyor...")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS z_score_gunlugu (
                id SERIAL PRIMARY KEY,
                grid_key VARCHAR(15) REFERENCES fay_referans(grid_key),
                tarih DATE NOT NULL,
                z_score FLOAT NOT NULL,
                is_alarm INTEGER DEFAULT 0,
                UNIQUE(grid_key, tarih)
            )
        """)

        # Komşuluk analizi için tarih ve grid üzerinden ışık hızında arama yapmamızı sağlayacak indeks
        print("3. Komşuluk analizi için indeksler atılıyor...")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_grid_tarih ON z_score_gunlugu(grid_key, tarih);")

        # İşlemleri onayla ve bağlantıyı kapat
        conn.commit()
        cur.close()
        conn.close()
        print("\nTaşıyıcı kolonlar başarıyla döküldü! Veritabanı V3 için hazır.")

    except Exception as e:
        print("\nHata oluştu:", e)

if __name__ == "__main__":
    tablolari_olustur()