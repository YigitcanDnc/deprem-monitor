# Sismik Radar — Workspace Rules & Project Context (`AGENTS.md`)

## 0. Statik Çekirdek Kurallar & Receipt Harness (Değişmez Önek)

> Prompt caching verimliliği için bu bölüm dosya başında sabit tutulur. Altındaki mevcut proje bağlamı ve kurallar aynen korunur.

1. **Otonom Çalışma & Branch Politikası:** Rutin planlama, kodlama ve çevrimdışı doğrulama adımlarında onay beklemeden işi tamamla. Tüm kod/doküman değişikliklerini yalnızca `agent/<gorev-adi>` formatında yeni bir Git dalında yap.
2. **Kesin Yasak Listesi (Deny-List — `.agent/hooks/guard_pre_tool.py` ile zorunlu kılınır):**
   - `main` veya `prod` dalına doğrudan `push` / `merge` / `force-push` yapmak.
   - Canlı SQLite (`data/sismik_radar.db`), GCP VM (`136.119.216.188` / `sismik-radar.service`), PostgreSQL (`deprem_v3`) veya Supabase üzerinde yazma/silme, `DROP`, `TRUNCATE`, `DELETE` ya da geri dönüşsüz şema değişikliği çalıştırmak (tüm testler izole geçici SQLite üzerinde çalışır).
   - Otomasyon/test sırasında canlı Telegram (`@sismikyigit_bot`), AFAD/USGS ağ çağrısı, SMTP e-posta veya ücretli Gemini API çağrısı tetiklemek.
   - `.env` dosyasını silmek, ezmek, loglamak veya commit etmek.
3. **No Receipt, No Merge (Stop Hook — `.agent/hooks/stop_verify.py`):**
   - Değişiklik içeren hiçbir görevi `.\.venv\Scripts\python.exe scripts/verify_harness.py` (veya `python scripts/verify_harness.py`) tüm kontrollerden geçip güncel `.agent/receipt.json` makbuzunu (`status: "passed"`) üretmeden "tamamlandı" olarak kapatma.
4. **Döngü ve Maliyet Freni (3-Strike Brake):**
   - Aynı hatayı üst üste 3 kez çözemezsen sonsuz döngüye girme; `scripts/verify_harness.py` 3. ardışık aynı hatada `.agent/receipt.json` içine otomatik `status: "blocked"` yazar (veya `--block "<neden>"` ile yaz) ve durup kullanıcıya mevcut durumu raporla.
5. **Değişmez Teknoloji & Bilimsel Kurallar:** `google-genai>=3.5.0` + `client.interactions.create(...)` + `gemini-4-hydrogen` (eski SDK/modeller yasak); Türkiye saati `UTC+3` (`+03:00`); nötr istatistiksel gözlem dili (deprem tahmini/erken uyarı iddiası yasak).

Bu depo, Türkiye ve yakın çevresi için tek yetkili AFAD SQLite kataloğu, **Uhrhammer (1986)** asimetrik artçı temizleme, sabit `0.25°` ZMAP (`N_live=60 / 180 gün`) + Aki-Utsu `b-değeri` / `b-positive` STAI stres izlemesi, nötr Telegram gözlem notu (`@sismikyigit_bot`) ve Gemini 4 Hydrogen sismotektonik yorumlayıcısı içeren **Sismik Radar** projesidir.

## 1. Dizin Mimarisi

- `api.py` — Ana **Sismik Radar API** (`FastAPI`, port `8000`, `lifespan` arka plan 5 dk radar taraması, HTTP güvenlik başlıkları middleware'i, `72` saat soğuma + kalıcılık kontrollü nötr Telegram gözlem notu, `gemini-4-hydrogen` AI yorumu).
- `catalog_db.py` — Tek yetkili AFAD SQLite katalog katmanı (`data/sismik_radar.db`, `WAL` modu, Türkiye poligon maskesi, `<= 40.0 km` sığ kabuk filtresi, yapay patlatma filtresi, son 72 saat AFAD `apiv2` `event_id` upsert, kalıcılık ve soğuma durum tabloları).
- `seismic_engine.py` — Faz 2 kalibreli istatistiksel deprem fiziği motoru: vektörize **Uhrhammer (1986)** forward-only artçı temizleme, sabit `0.25°` düğümler, Wiemer & Wyss (2000) GFT (%95 + 0.1) sabit `Mc`, ulusal öncüllü empirical Bayes shrinkage, `N_live=60 / 180 gün` penceresi, `Z`-skoru + `Gamma` sonsal olasılığı, van der Elst (2021) `b-positive` STAI kontrolü ve `50 km` pik tekilleştirme.
- `baseline_nodes_025.json` — Tüm Türkiye (`2021+` filtrelenmiş AFAD kataloğu) `0.25°` ZMAP düğüm referans haritası (**920** aktif düğüm; `Medyan Mc = 1.4`, `Medyan b = 0.870`, `Medyan sigma_nat = 0.117`; ölçülmeyen düğümler analiz dışıdır, `0.90` fallback kaldırılmıştır).
- `scripts/` — `backfill_afad.py` (CSV + AFAD `apiv2` SQLite doldurma), `build_node_baselines.py` (`baseline_nodes_025.json` üretimi), `run_faz2_backtest.py` (Faz 2 nedensel pseudo-prospektif backtest ve olay bazlı Molchan raporu → `research/outputs/`).
- `frontend/index.html` — Google Maps JS API tabanlı semantik, erişilebilir ve XSS korumalı arayüz (**İstatistiksel İzleme Paneli** + **Sismik Laboratuvar** CSV yükleme + ZMAP düğüm kartları + Gemini 4 Hydrogen yorum butonu). API anahtarı `{{GOOGLE_MAPS_API_KEY}}` üzerinden `.env`'den enjekte edilir.
- `baseline_b_values.json` & `baseline_builder.py` — `/api/analyze-history` laboratuvar CSV ucu için `0.5°` tarihsel grid referansı (`216` grid).
- `colab/Sismik_Radar_Colab_Lab.ipynb` — Google Colab Pro üzerinde Google Drive arşivindeki AFAD kataloglarıyla Uhrhammer (1986) + `N_LIVE=60 / 180 gün` + olay bazlı Molchan backtest çalıştıran notebook.
- `deploy/sismik-radar.service` — GCP VM (`deprem-monitor-vm`) için `systemd` servis dosyası.
- `v3_postgresql/` — Yerel PostgreSQL (`deprem_v3`) `0.25°` grid Z-score ve backtest boru hattı arşivi.
- `research/` — Tarihsel laboratuvar, Faz 2 Molchan çıktıları (`research/outputs/`) ve v2 analiz script'leri.
- `legacy_v1/` — Kasım 2025 Supabase + Gmail SMTP + Railway arşivi.

## 2. Bulut Altyapısı & Google AI Pro Kaynakları

- **GitHub:** `YigitcanDnc/deprem-monitor` (`main` dalı).
- **GCP Compute Engine VM:**
  - Proje: `deprem-monitor-vm` | VM: `deprem-monitor-vm` | Zone: `us-central1-c` | Machine: `e2-micro` (`Always Free`, kalıcı `2 GiB` swap `/etc/fstab`) | Statik IPv4: `136.119.216.188` (`sismik-radar-ip`) | Snapshot politikası: `default-schedule-1` (`3 gün` saklama).
  - ⚠️ **Kritik Operasyon Kuralı:** VM üzerindeki çalışan servis (`sismik-radar.service`) yeniden başlatılmadan önce `/home/yigitcan_dincoglu/deprem-monitor/.env` içinde `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`, `GOOGLE_MAPS_API_KEY` ve `GEMINI_API_KEY` değerlerinin mevcut olduğundan mutlaka emin olun.
- **GCP Maps Projesi:** `deprem-monitor-475813` (`Maps JavaScript API`).
- **Google Drive Arşivi (5 TB Google One):**
  - Klasör: `Sismik Radar Arşiv` (`ID: 1VrsqJzEql9n1EcPWPLhY_8kHEfINHQvW`) — `https://drive.google.com/drive/folders/1VrsqJzEql9n1EcPWPLhY_8kHEfINHQvW`
  - Colab Notebook: `Sismik_Radar_Colab_Lab.ipynb` (`ID: 13YrJYodTNOJk8UXURZZdcPg1R7Vg_Jm_`) — `https://colab.research.google.com/drive/13YrJYodTNOJk8UXURZZdcPg1R7Vg_Jm_`
  - İçerik: `afad_2012_2026_temiz.csv`, `afad_gap_2026_05_11.csv`, `baseline_nodes_025.json`, `afad_katalog.csv`, `turkey_fault_lines.json`, `deprem_v3_dump.sql`.

## 3. Geliştirme, Bilimsel Doğruluk ve Gemini API Kuralları

- **Gemini SDK Standardı:** `google-genai>=3.5.0` (`from google import genai`) ve `client.interactions.create(...)` kullanın. Eski `google-generativeai` paketini veya legacy `gemini-2.5` / `gemini-2.0` / `gemini-1.5` modellerini **asla kullanmayın**; varsayılan model `gemini-4-hydrogen`'dir.
- **Zaman Dilimi:** Harici veri kaynakları ve iç zaman damgaları Türkiye saati (`UTC+3`) ile tutarlı işlenir; `/api/stats` ve `/api/health` `+03:00` ISO-8601 döndürür.
- **Güvenlik:** `.env`, `data/`, `.venv/`, `*.csv`, `*.sql`, `*.db` ve `turkey_fault_lines.json` dosyaları `.gitignore` kapsamındadır. Kaynak kod veya dokümantasyon içine kesinlikle API anahtarı, token veya veritabanı parolası yazmayın.
- **Bilimsel Doğruluk (Faz 2 Molchan Politikası):** Faz 2 nedensel doğrulamasında (`2021–2026`, `39` bağımsız Uhrhammer `M >= 5.0` ana şok) `b`-değeri düşüşü tek başına boş modellerin (`Naif M >= 4.0` veya `Salt Aktivite`) üzerinde toplam isabet becerisi göstermediği için sistem **deprem tahmini veya erken uyarı/alarm kanalı değildir**. Arayüz ve Telegram mesajları (`@sismikyigit_bot`) yalnızca nötr **istatistiksel `b`-değeri izleme ve bilgi paneli** dilini kullanır.
