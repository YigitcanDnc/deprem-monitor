# 📡 Sismik Radar — İstatistiksel Deprem İzleme ve Bilgi Paneli

Türkiye ve yakın çevresindeki sığ kabuk (`<= 40 km`) sismik hareketliliğini tek yetkili **AFAD** kataloğu üzerinden gerçek zamanlı izleyen, **Uhrhammer (1986)** artçı temizleme, sabit `0.25°` **ZMAP** düğüm analizi (`N_live=60 / 180 gün`), **Aki-Utsu `b`-değeri** ve **van der Elst (2021) `b-positive`** STAI çapraz kontrolü ile istatistiksel değişimleri **Telegram** (`@sismikyigit_bot`, nötr gözlem notu) ve **Gemini 4 Hydrogen** sismotektonik yorumlarıyla sunan bilgi paneli.

> **Bilimsel Kapsam (Faz 2 Molchan Doğrulaması):** `2012–2026` AFAD kataloğu (`403.609+` olay) üzerinde yürütülen nedensel pseudo-prospektif backtest ve olay bazlı Molchan analizine göre `b`-değeri düşüşü tek başına deprem tahmini veya ön-uyarı sağlamaz; sistem yalnızca **istatistiksel stres/deşarj izleme ve bilgi paneli** amacıyla çalışır.

---

## 📁 Proje Yapısı

- **`api.py`** — Ana **Sismik Radar API** (`FastAPI`, port `8000`, 5 dakikalık arka plan taraması, HTTP güvenlik başlıkları, `72` saat soğumalı nötr Telegram gözlem notu, `gemini-4-hydrogen` Interactions API yorumlayıcısı)
  - **Uç noktalar:** `/`, `/api/health`, `/api/earthquakes`, `/api/anomalies`, `/api/stats`, `/api/analyze-history`, `/api/ai-interpret`
- **`catalog_db.py`** — Tek yetkili AFAD SQLite veritabanı katmanı (`data/sismik_radar.db`, `WAL` modu, Türkiye poligon maskesi, derinlik `<= 40 km`, yapay patlatma filtresi, son 72 saat AFAD `apiv2` `event_id` upsert, kalıcılık ve soğuma tabloları)
- **`seismic_engine.py`** — Faz 2 kalibreli analiz motoru (`Uhrhammer 1986` forward-only artçı temizleme, `Wiemer & Wyss 2000` GFT `%95` sabit `Mc`, empirical Bayes shrinkage, `N_live=60 / 180 gün` penceresi, hata yayılımlı `Z`-skoru, `Gamma` sonsal olasılığı, `b-positive` STAI kontrolü, `50 km` pik tekilleştirme)
- **`baseline_nodes_025.json`** — `2021+` AFAD kataloğundan üretilmiş **920** aktif `0.25°` ZMAP düğümü (`Medyan Mc = 1.4`, `Medyan b = 0.870`, `Medyan sigma_nat = 0.117`)
- **`scripts/`** — `backfill_afad.py` (CSV + AFAD `apiv2` SQLite yükleme), `build_node_baselines.py` (`baseline_nodes_025.json` üretimi), `run_faz2_backtest.py` (Faz 2 nedensel Molchan backtesti → `research/outputs/`)
- **`frontend/index.html`** — Google Maps JS API tabanlı semantik, erişilebilir ve XSS korumalı **İstatistiksel İzleme Paneli** + **Sismik Laboratuvar** (CSV yükleme) + **Gemini 4 Hydrogen** sismotektonik yorum arayüzü
- **`colab/Sismik_Radar_Colab_Lab.ipynb`** — Google Colab Pro üzerinde Google Drive arşivindeki AFAD kataloglarıyla Uhrhammer (1986) + `N_LIVE=60 / 180g` + olay bazlı Molchan backtest defteri
- **`deploy/sismik-radar.service`** — GCP VM (`deprem-monitor-vm`, statik IP `136.119.216.188`) için 7/24 `systemd` servis tanımı
- **`AGENTS.md`** — Antigravity Workspace kuralları ve proje hafızası
- **`v3_postgresql/`**, **`research/`**, **`legacy_v1/`** — Tarihsel araştırma, Faz 2 çıktıları (`research/outputs/`) ve arşiv modülleri

---

## ☁️ Google AI Pro Ekosistem Entegrasyonları

- **5 TB Google Drive Arşivi (`Sismik Radar Arşiv`):** [Drive Klasörünü Aç](https://drive.google.com/drive/folders/1VrsqJzEql9n1EcPWPLhY_8kHEfINHQvW) (`afad_2012_2026_temiz.csv`, `afad_gap_2026_05_11.csv`, `baseline_nodes_025.json`, `Sismik_Radar_Colab_Lab.ipynb`, `turkey_fault_lines.json`, `deprem_v3_dump.sql`)
- **Google Colab Pro Laboratuvarı:** [GitHub üzerinden Colab'da Aç](https://colab.research.google.com/github/YigitcanDnc/deprem-monitor/blob/main/colab/Sismik_Radar_Colab_Lab.ipynb) | [Drive kopyasını aç](https://colab.research.google.com/drive/13YrJYodTNOJk8UXURZZdcPg1R7Vg_Jm_)
- **Gemini 4 Hydrogen Sismotektonik Yorumlayıcı:** `.env` içine `GEMINI_API_KEY` ve `GEMINI_MODEL=gemini-4-hydrogen` eklemeniz yeterlidir.

---

## 💻 Antigravity Workspace Kurulumu (İş + Ev Bilgisayarı)

1. Projeyi klonlayın veya güncelleyin:
   ```bash
   git clone https://github.com/YigitcanDnc/deprem-monitor.git
   cd deprem-monitor
   ```
2. Sanal ortam ve `.env` kurulumu:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   Copy-Item .env.example .env
   ```
3. Yerel AFAD SQLite kataloğunu doldurma (opsiyonel — Drive'dan indirilen CSV'lerle):
   ```powershell
   python scripts/backfill_afad.py --csv afad_2012_2026_temiz.csv --csv afad_gap_2026_05_11.csv --days 10
   ```
4. Çalıştırma:
   ```powershell
   uvicorn api:app --host 0.0.0.0 --port 8000 --reload
   ```
   Tarayıcıda aç: `http://localhost:8000` (Sağlık durumu: `http://localhost:8000/api/health`)

---

## 🖥️ VM (`deprem-monitor-vm`) Üzerinde `systemd` İle Kalıcı Çalıştırma

`deploy/sismik-radar.service` dosyası sunucu yeniden başlasa bile uygulamanın statik IP (`136.119.216.188`) üzerinde otomatik açılmasını sağlar:

```bash
sudo cp deploy/sismik-radar.service /etc/systemd/system/sismik-radar.service
sudo cp deploy/journald-sismik.conf.example /etc/systemd/journald.conf.d/sismik.conf
sudo systemctl restart systemd-journald
sudo systemctl daemon-reload
sudo systemctl enable --now sismik-radar
sudo systemctl status sismik-radar
```

> **Operasyon Notu:** Servisi yeniden başlatmadan önce VM üzerindeki `.env` dosyasında `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`, `GOOGLE_MAPS_API_KEY` ve `GEMINI_API_KEY` anahtarlarının mevcut olduğunu doğrulayın; logları `journalctl -u sismik-radar -f` ile izleyin.

> **Güvenlik Notu:** `.env`, `data/`, büyük `.csv`/`.sql` dosyaları ve `turkey_fault_lines.json` `.gitignore` ile sürüm kontrolü dışında tutulur. Hiçbir API anahtarı veya şifre kaynak kod içinde sabit kodlanmaz.
