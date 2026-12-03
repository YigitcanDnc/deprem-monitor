# -*- coding: utf-8 -*-
import os
import psycopg2
from flask import Flask, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

# .env dosyasını yükle
load_dotenv()

app = Flask(__name__)
# Harita arayüzünün API'ye sorunsuz erişebilmesi için CORS izni
CORS(app)

def get_db_connection():
    """PostgreSQL veritabanına taze bir bağlantı açar."""
    return psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost")
    )

@app.route('/api/anomalies', methods=['GET'])
def get_anomalies():
    """Harita için en güncel sismik anomali röntgenini veritabanından çeker."""
    conn = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        # Her grid'in en son tarihli EKG durumunu getiren SQL
        query = """
            WITH SonKayitlar AS (
                SELECT grid_key, MAX(tarih) as son_tarih
                FROM z_score_gunlugu
                GROUP BY grid_key
            )
            SELECT f.grid_key,
                   f.median_b,
                   f.mad_std,
                   z.z_score,
                   z.is_alarm,
                   z.tarih
            FROM fay_referans f
            JOIN SonKayitlar sk ON f.grid_key = sk.grid_key
            JOIN z_score_gunlugu z ON z.grid_key = sk.grid_key AND z.tarih = sk.son_tarih;
        """
        cur.execute(query)
        rows = cur.fetchall()

        anomalies = []
        for row in rows:
            grid_key = row[0]
            lat, lon = map(float, grid_key.split(','))
            
            anomalies.append({
                "grid_key": grid_key,
                "lat": lat,
                "lon": lon,
                "median_b": round(row[1], 3),
                "mad_std": round(row[2], 3),
                "z_score": round(row[3], 2),
                "is_alarm": bool(row[4]),
                "last_data_date": str(row[5]) # Kilitlenme ve sessizlik analizi için kritik!
            })

        cur.close()
        return jsonify({"status": "success", "data": anomalies})

    except Exception as e:
        print(f"[HATA] API Veritabanından okuyamadı: {e}")
        return jsonify({"status": "error", "message": "Veritabanı bağlantı hatası."}), 500
    
    finally:
        # Bağlantıyı açık unutmamak kritik, yoksa sunucu şişer
        if conn is not None:
            conn.close()

@app.route('/api/health', methods=['GET'])
def health_check():
    """Sunucunun ve veritabanının ayakta olup olmadığını test etmek için."""
    return jsonify({"status": "healthy", "version": "v3-postgresql"})

if __name__ == '__main__':
    # Canlı ortamda host='0.0.0.0' dışarıdan erişime açar
    app.run(host='0.0.0.0', port=5000, debug=False)