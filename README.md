# 🚨 Sismik Radar — Deprem Takip, Anomali Tespiti ve Uyarı Sistemi

Türkiye ve yakın çevresindeki sismik hareketliliği gerçek zamanlı izleyen, **Gardner-Knopoff (1974)** artçı temizleme, **DBSCAN** mekânsal kümeleme ve **Aki-Utsu b-değeri** analizi ile öncü stres birikimini saptayarak **Telegram** üzerinden alarm üreten sistem.

---

## 📁 Proje Yapısı

- **`api.py`** — Ana **Sismik Radar API** ve arka plan Telegram nöbetçisi (`FastAPI`, port `8000`)
  - **Çoklu veri kaynağı:** Birincil Kandilli JSON API (`orhanaydogdu`) + otomatik **doğrudan KOERI (`lst0.asp`) yedek** + USGS (`all_week.geojson`)
  - **Kalıcı durum (`data/radar_state.json`):** Yeniden başlatmalarda 7 günlük deprem önbelleğini ve 12 saatlik Telegram uyarı soğuma sürelerini korur
  - **Uç noktalar:** `/`, `/api/health`, `/api/earthquakes`, `/api/anomalies`, `/api/stats`, `/api/analyze-history`
- **`frontend/`** — Google Maps tabanlı **Sismik Radar** ve **Sismik Laboratuvar** (CSV yükleme / tarihsel analiz) arayüzü (mobil uyumlu)
- **`baseline_b_values.json` & `baseline_builder.py`** — AFAD 5 yıllık stabil ağ verisinden üretilmiş bölgesel `0.5°` zemin b-değeri referans haritası (103 grid; ölçülmemiş gridler için `0.90` varsayılan zemin)
- **`deploy/sismik-radar.service`** — GCP VM (`deprem-monitor-vm`) için 7/24 `systemd` servis tanımı
- **`v3_postgresql/`** — Yerel PostgreSQL (`deprem_v3`) tabanlı V3 `0.25°` grid Z-score ve backtest boru hattı (`api_v3.py`, `canli_veri_botu.py`, `veri_pompasi.py`, `db_kurulum.py`, `backtest_025.py`)
- **`research/`** — Tarihsel laboratuvar ve v2 analiz script'leri (`analyze_6subat_archive.py`, `eski_v2_dosyalari/`, `outputs/`)
- **`legacy_v1/`** — Kasım 2025 Supabase + Gmail SMTP + Railway tabanlı ilk sürüm arşivi

---

## 🚀 Yerelde Çalıştırma

```bash
# 1. Sanal ortam oluştur ve bağımlılıkları kur
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt

# 2. Ortam değişkenlerini ayarla
cp .env.example .env
# .env içine TELEGRAM_TOKEN, TELEGRAM_CHAT_ID ve GOOGLE_MAPS_API_KEY değerlerini girin

# 3. Uygulamayı başlat
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

Tarayıcıda aç: `http://localhost:8000` (Sağlık durumu: `http://localhost:8000/api/health`)

---

## ☁️ VM (`deprem-monitor-vm`) Üzerinde `systemd` İle Kalıcı Çalıştırma

`deploy/sismik-radar.service` dosyası sunucu yeniden başlasa bile uygulamanın otomatik açılmasını ve logların `sismik-radar.log` dosyasına yazılmasını sağlar:

```bash
sudo cp deploy/sismik-radar.service /etc/systemd/system/sismik-radar.service
sudo systemctl daemon-reload
sudo systemctl enable --now sismik-radar
sudo systemctl status sismik-radar
```

> **Güvenlik Notu:** `.env`, `data/`, büyük `.csv` katalogları ve `turkey_fault_lines.json` dosyaları `.gitignore` ile sürüm kontrolü dışında tutulur. Hiçbir API anahtarı veya şifre kaynak kod içinde sabit kodlanmaz.
