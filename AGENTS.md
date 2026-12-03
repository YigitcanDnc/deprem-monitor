# Sismik Radar — Workspace Rules & Project Context (`AGENTS.md`)

Bu depo, Türkiye ve yakın çevresi için gerçek zamanlı deprem takibi, Gardner-Knopoff (1974) artçı temizleme, DBSCAN kümeleme, Aki-Utsu Maximum Likelihood `b-değeri` stres analizi, Telegram alarmı (`@sismikyigit_bot`) ve Gemini sismotektonik yorumlayıcısı içeren **Sismik Radar** projesidir.

## 1. Dizin Mimarisi

- `api.py` — Ana **Sismik Radar API** (`FastAPI`, port `8000`, `lifespan` arka plan 5 dk radar taraması, `data/radar_state.json` kalıcı durum, `orhanaydogdu` + doğrudan KOERI `lst0.asp` yedek + USGS veri çekimi, Gemini AI yorumlama).
- `frontend/index.html` — Google Maps JS API tabanlı mobil uyumlu arayüz (**Sismik Radar** + **Sismik Laboratuvar** CSV yükleme + Gemini yorum butonu). API anahtarı `{{GOOGLE_MAPS_API_KEY}}` şablonu üzerinden sunucu tarafından `.env` dosyasından enjekte edilir.
- `baseline_b_values.json` — Tüm Türkiye (`2021–2026`, `201.855` AFAD depremi) `0.5°` grid zemin referans haritası (`216` aktif grid; Balıkesir `39.0,28.0` dahil; kapsanmayan gridler için `0.90` fallback).
- `baseline_builder.py` — AFAD kataloğundan `0.5°` (`baseline_b_values.json`) ve `0.25°` (`research/baseline_b_values_025.json`) zemin referans haritalarını üretir.
- `colab/Sismik_Radar_Colab_Lab.ipynb` — Google Colab Pro üzerinde Google Drive arşivindeki AFAD kataloglarıyla zemin haritası ve Elazığ/Maraş Z-skor EKG backtest çalıştıran notebook.
- `deploy/sismik-radar.service` — GCP VM (`deprem-monitor-vm`) için `systemd` servis dosyası.
- `v3_postgresql/` — Yerel PostgreSQL (`deprem_v3`) `0.25°` grid Z-score ve backtest boru hattı (`api_v3.py`, `canli_veri_botu.py`, `veri_pompasi.py`, `db_kurulum.py`, `backtest_025.py`).
- `research/` — Tarihsel laboratuvar ve v2 analiz script'leri (`analyze_6subat_archive.py`, `eski_v2_dosyalari/`, `baseline_b_values_025.json`, `outputs/`).
- `legacy_v1/` — Kasım 2025 Supabase + Gmail SMTP + Railway arşivi.

## 2. Bulut Altyapısı & Google AI Pro Kaynakları

- **GitHub:** `YigitcanDnc/deprem-monitor` (`main` dalı).
- **GCP Compute Engine VM:**
  - Proje: `deprem-monitor-vm` | VM: `deprem-monitor-vm` | Zone: `us-central1-c` | Machine: `e2-micro` (`Always Free`) | Snapshot politikası: `default-schedule-1` (`3 gün` saklama).
  - ⚠️ **Kritik Operasyon Kuralı:** VM üzerindeki çalışan süreç (`uvicorn`) kesilmeden önce `/home/yigitcan_dincoglu/deprem-monitor/.env` içinde `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID` ve `GOOGLE_MAPS_API_KEY` değerlerinin mevcut olduğundan mutlaka emin olun.
- **GCP Maps Projesi:** `deprem-monitor-475813` (`Maps JavaScript API`).
- **Google Drive Arşivi (5 TB Google One):**
  - Klasör: `Sismik Radar Arşiv` (`ID: 1VrsqJzEql9n1EcPWPLhY_8kHEfINHQvW`) — `https://drive.google.com/drive/folders/1VrsqJzEql9n1EcPWPLhY_8kHEfINHQvW`
  - Colab Notebook: `Sismik_Radar_Colab_Lab.ipynb` (`ID: 13YrJYodTNOJk8UXURZZdcPg1R7Vg_Jm_`) — `https://colab.research.google.com/drive/13YrJYodTNOJk8UXURZZdcPg1R7Vg_Jm_`
  - İçerik: `afad_2012_2026_temiz.csv`, `afad_katalog.csv`, `turkey_fault_lines.json`, `deprem_v3_dump.sql`.

## 3. Geliştirme ve Gemini API Kuralları

- **Gemini SDK Standardı:** `google-genai>=3.5.0` (`from google import genai`) ve `client.interactions.create(...)` kullanın. Eski `google-generativeai` paketini veya legacy `gemini-2.5` / `gemini-2.0` / `gemini-1.5` modellerini **asla kullanmayın**; varsayılan model `gemini-4-hydrogen`'dir.
- **Zaman Dilimi:** Harici veri kaynakları ve iç zaman damgaları Türkiye saati (`UTC+3`) ile tutarlı işlenir; `/api/stats` ve `/api/health` `+03:00` ISO-8601 döndürür.
- **Güvenlik:** `.env`, `data/`, `.venv/`, `*.csv`, `*.sql`, `*.db` ve `turkey_fault_lines.json` dosyaları `.gitignore` kapsamındadır. Kaynak kod veya dokümantasyon içine kesinlikle API anahtarı, token veya veritabanı parolası yazmayın.
- **Bilimsel Doğruluk:** Sistem deprem tahmini yapmaz; Gutenberg-Richter `b-değeri` ve kümeleme üzerinden istatistiksel stres/deşarj izlemesi yapar. Kullanıcıya dönük metinlerde bu sınırı koruyun.
