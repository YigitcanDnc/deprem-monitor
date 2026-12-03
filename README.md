# 🚨 Sismik Radar — Deprem Takip, Anomali Tespiti ve AI Uyarı Sistemi

Türkiye ve yakın çevresindeki sismik hareketliliği gerçek zamanlı izleyen, **Gardner-Knopoff (1974)** artçı temizleme, **DBSCAN** mekânsal kümeleme ve **Aki-Utsu b-değeri** analizi ile öncü stres birikimini saptayarak **Telegram** (`@sismikyigit_bot`) ve **Gemini 4 Hydrogen** sismotektonik yorumlarıyla raporlayan sistem.

---

## 📁 Proje Yapısı

- **`api.py`** — Ana **Sismik Radar API** ve arka plan Telegram nöbetçisi (`FastAPI`, port `8000`)
  - **Çoklu veri kaynağı:** Birincil Kandilli JSON API (`orhanaydogdu`) + otomatik **doğrudan KOERI (`lst0.asp`) yedek** + USGS (`all_week.geojson`)
  - **Gemini 4 Hydrogen AI (`POST /api/ai-interpret` + Telegram entegrasyonu):** `google-genai` Interactions API ile aktif kümeler için anlık sismotektonik yorum üretir
  - **Kalıcı durum (`data/radar_state.json`):** Yeniden başlatmalarda 7 günlük deprem önbelleğini ve 12 saatlik Telegram uyarı soğuma sürelerini korur
  - **Uç noktalar:** `/`, `/api/health`, `/api/earthquakes`, `/api/anomalies`, `/api/stats`, `/api/analyze-history`, `/api/ai-interpret`
- **`frontend/`** — Google Maps tabanlı **Sismik Radar**, **Sismik Laboratuvar** (CSV yükleme / tarihsel analiz) ve **Gemini AI Yorum** arayüzü (mobil uyumlu)
- **`baseline_b_values.json` & `baseline_builder.py`** — Tüm Türkiye (`2021–2026`, `201.855` AFAD depremi) `0.5°` grid zemin referans haritası (**216 aktif grid**; Balıkesir `39.0,28.0` dahil; ölçülmemiş gridler için `0.90` varsayılan zemin)
- **`colab/Sismik_Radar_Colab_Lab.ipynb`** — Google Colab Pro üzerinde büyük AFAD kataloglarından zemin haritası üretme ve Elazığ/Maraş Z-Skor EKG backtest notebook'u
- **`deploy/sismik-radar.service`** — GCP VM (`deprem-monitor-vm`) için 7/24 `systemd` servis tanımı
- **`AGENTS.md`** — Antigravity Workspace kuralları ve proje hafızası (iş + ev bilgisayarlarında otomatik yüklenir)
- **`v3_postgresql/`** — Yerel PostgreSQL (`deprem_v3`) tabanlı V3 `0.25°` grid Z-score ve backtest boru hattı
- **`research/`** — Tarihsel laboratuvar, `baseline_b_values_025.json` (`279` grid) ve v2 analiz script'leri
- **`legacy_v1/`** — Kasım 2025 Supabase + Gmail SMTP + Railway arşivi

---

## ☁️ Google AI Pro Ekosistem Entegrasyonları

- **5 TB Google Drive Arşivi (`Sismik Radar Arşiv`):** [Drive Klasörünü Aç](https://drive.google.com/drive/folders/1VrsqJzEql9n1EcPWPLhY_8kHEfINHQvW) (`afad_2012_2026_temiz.csv`, `afad_katalog.csv`, `turkey_fault_lines.json`, `deprem_v3_dump.sql`)
- **Google Colab Pro Laboratuvarı:** [Colab'da Aç (`Sismik_Radar_Colab_Lab.ipynb`)](https://colab.research.google.com/drive/13YrJYodTNOJk8UXURZZdcPg1R7Vg_Jm_)
- **Gemini AI Sismotektonik Yorumlayıcı:** Google AI Studio / Google Developer Program aylık developer kredinizle alacağınız `GEMINI_API_KEY` değerini `.env` içine eklemeniz yeterlidir (`GEMINI_MODEL=gemini-4-hydrogen`).

---

## 💻 Antigravity Workspace Kurulumu (İş + Ev Bilgisayarı)

1. Projeyi klonlayın (evdeki bilgisayarda ilk kez):
   ```bash
   git clone https://github.com/YigitcanDnc/deprem-monitor.git
   cd deprem-monitor
   ```
   *(Varsa güncellemeleri almak için: `git pull origin main`)*
2. **Antigravity** sol menüsünden **Projects -> Open / Add Project** diyerek `deprem-monitor` klasörünü seçin (`AGENTS.md` sayesinde ajan tüm proje mimarisini ve kurallarını otomatik tanır).
3. Sanal ortam ve `.env` kurulumu:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   cp .env.example .env
   ```
4. Çalıştırma:
   ```bash
   uvicorn api:app --host 0.0.0.0 --port 8000 --reload
   ```
   Tarayıcıda aç: `http://localhost:8000` (Sağlık durumu: `http://localhost:8000/api/health`)

---

## 🖥️ VM (`deprem-monitor-vm`) Üzerinde `systemd` İle Kalıcı Çalıştırma

`deploy/sismik-radar.service` dosyası sunucu yeniden başlasa bile uygulamanın otomatik açılmasını ve logların `sismik-radar.log` dosyasına yazılmasını sağlar:

```bash
sudo cp deploy/sismik-radar.service /etc/systemd/system/sismik-radar.service
sudo systemctl daemon-reload
sudo systemctl enable --now sismik-radar
sudo systemctl status sismik-radar
```

> **Güvenlik Notu:** `.env`, `data/`, büyük `.csv`/`.sql` dosyaları ve `turkey_fault_lines.json` `.gitignore` ile sürüm kontrolü dışında tutulur. Hiçbir API anahtarı veya şifre kaynak kod içinde sabit kodlanmaz.
