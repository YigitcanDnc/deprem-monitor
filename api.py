# -*- coding: utf-8 -*-
"""
Sismik Radar API - Faz 0 (Tek Yetkili AFAD SQLite Katalog Mimarisi)
- Tek yetkili katalog: AFAD (arşiv + AFAD apiv2 son 72 saat olay ID bazlı revizyon/upsert)
- Türkiye sismotektonik poligon maskesi + derinlik (<= 40 km) + yapay patlatma filtresi
- 400 günlük geçmiş üzerinde vektörize Gardner-Knopoff (1974) asimetrik artçı temizleme
- Zemin referansı olmayan gridlerde 0.90 varsayılanı kaldırıldı (yetersiz veri -> değerlendirme yok)
- Kalıcı SQLite deposu (data/sismik_radar.db) + Telegram (Gemini 4 Hydrogen sismotektonik yorum)
"""
from contextlib import asynccontextmanager
from collections import Counter
from datetime import datetime, timedelta, timezone
import html
from io import StringIO
import asyncio
import json
import os
import threading
import time

from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from google import genai
import numpy as np
import pandas as pd
import requests
from sklearn.cluster import DBSCAN
import uvicorn

import catalog_db

load_dotenv()

TR_TZ = timezone(timedelta(hours=3))
UTC_TZ = timezone.utc
PORT = int(os.getenv("PORT", "8000"))

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"

USGS_WEEK_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_week.geojson"

SCAN_INTERVAL_SECONDS = 300
ALERT_COOLDOWN_SECONDS = 43200
CACHE_TTL_SECONDS = 60
ANOMALY_CACHE_TTL_SECONDS = 300
DECLUSTER_LOOKBACK_DAYS = 400
LIVE_EVAL_WINDOW_DAYS = 30


def get_tr_now() -> datetime:
    """Türkiye saatini (UTC+3) timezone-aware döndürür."""
    return datetime.now(TR_TZ)


def get_utc_naive_now() -> datetime:
    """Dahili karşılaştırmalar için UTC naive datetime döndürür."""
    return datetime.now(UTC_TZ).replace(tzinfo=None)


START_TIME_MONOTONIC = time.monotonic()
_data_lock = threading.Lock()
_anomalies_lock = threading.Lock()
_ai_cache_lock = threading.Lock()
_ai_cache: dict[tuple, str] = {}

_last_fetch_monotonic: float = 0.0
_last_usgs_diag_monotonic: float = 0.0
_catalog_version: int = 0
_anomalies_cache: dict = {"version": -1, "monotonic": 0.0, "payload": {"count": 0, "anomalies": []}}

last_update: datetime = get_tr_now()
baseline_b_values: dict[str, float] = {}
alerted_grids: dict[str, datetime] = {}
source_status: dict = {
    "afad_source": "afad_apiv2",
    "afad_upserted": 0,
    "usgs_diagnostic_count": 0,
    "last_error": None,
    "last_fetch_at": None,
}


def load_baseline_memory() -> None:
    global baseline_b_values
    if os.path.exists("baseline_b_values.json"):
        try:
            with open("baseline_b_values.json", "r", encoding="utf-8") as f:
                baseline_b_values = json.load(f)
            print(f"Zemin Hafızası Yüklendi! Toplam {len(baseline_b_values)} bölge aktif.")
        except Exception as e:
            print(f"Hafıza yüklenirken hata oluştu: {e}")


def send_telegram_alert(message: str) -> bool:
    if not TELEGRAM_TOKEN or not CHAT_ID:
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": message, "parse_mode": "HTML"}
    try:
        resp = requests.post(url, data=payload, timeout=10)
        resp.raise_for_status()
        return True
    except Exception as e:
        print(f"Telegram Gönderim Hatası: {e}")
        return False


def generate_seismic_ai_commentary(anom: dict) -> str | None:
    """Gemini 4 Hydrogen (Interactions API) ile sismotektonik küme yorumu üretir."""
    api_key = os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()
    if not api_key:
        return None
    model = os.getenv("GEMINI_MODEL", GEMINI_MODEL).strip() or "gemini-4-hydrogen"

    cache_key = (
        str(anom.get("grid_key", "")),
        str(anom.get("description", "")),
        int(anom.get("earthquake_count", 0) or 0),
        str(anom.get("alert_level", "")),
    )
    with _ai_cache_lock:
        if cache_key in _ai_cache:
            return _ai_cache[cache_key]

    system_instruction = (
        "Sen Türkiye sismotektoniği ve istatistiksel deprem fiziği (Gutenberg-Richter b-değeri, "
        "Gardner-Knopoff artçı temizleme, DBSCAN kümeleme) konusunda uzman bir sismoloji ve inşaat mühendisliği "
        "asistanısın. Yanıtın kesinlikle Türkçe, net, bilimsel ve iki bölümden oluşsun:\n"
        "1) İlk paragrafta 2-3 cümleyle verilen koordinat ve bölgeye göre muhtemel aktif fay kuşağını "
        "(KAFZ, DAFZ, Ege Graben Sistemi, Helenik/Kıbrıs Yayı vb.), güncel b-değerinin zemin ortalamasına "
        "göre sapmasını, artçı temizliği sonrası kalan olay sayısını ve maksimum büyüklüğü yorumla.\n"
        "2) Son satırda mutlaka yeni satırla 'Özet Değerlendirme:' başlığını kullan ve mevcut stres/risk "
        "izleme düzeyine göre şu üç etiketten tam olarak birini seç: 'Düşük / Rutin Takip', "
        "'Orta Düzey Gerilim — Yakın İzleme' veya 'Yüksek Stres Birikimi — Kritik Takip'. Seçilen etiketin "
        "ardından kullanıcıya pratik tehlike/izleme durumunu sade, net tek bir cümleyle özetle "
        "(ör. 'Özet Değerlendirme: Orta Düzey Gerilim — Yakın İzleme — ...'). Bu analizin kesin bir "
        "deprem tahmini olmadığını, yalnızca istatistiksel stres/deşarj izlemesi olduğunu açıkça hissettir."
    )
    prompt = (
        f"Bölge: {anom.get('location', 'Bilinmiyor')}\n"
        f"Grid: {anom.get('grid_key', '-')} | Merkez: {anom.get('latitude', '-')}, {anom.get('longitude', '-')} "
        f"(Yarıçap: {anom.get('radius_km', '-')} km)\n"
        f"Alarm Seviyesi: {anom.get('alert_level', '-')}\n"
        f"Güncel b-Değeri: {anom.get('description', '-')} | Zemin b-Değeri: {anom.get('baseline', '-')}\n"
        f"Artçılar Hariç Sarsıntı Sayısı: {anom.get('earthquake_count', 0)} | "
        f"Maksimum Büyüklük: M{anom.get('max_magnitude', 0)}\n"
        f"Sistem Notu: {anom.get('user_note', '')}"
    )

    try:
        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(
            model=model,
            input=prompt,
            system_instruction=system_instruction,
            store=False,
        )
        text = (interaction.output_text or "").strip()
        if text:
            with _ai_cache_lock:
                if len(_ai_cache) >= 200:
                    _ai_cache.clear()
                _ai_cache[cache_key] = text
        return text or None
    except Exception as e:
        print(f"Gemini AI Yorum Hatası: {e}")
        return None


def calculate_mc_and_b(magnitudes):
    if len(magnitudes) < 30:
        return None, None, None

    mags_rounded = np.round(magnitudes, 1)
    counts = Counter(mags_rounded)
    if not counts:
        return None, None, None

    maxc = max(counts.keys(), key=lambda k: counts[k])
    mc = float(maxc) + 0.2

    valid_mags = [float(m) for m in magnitudes if m >= mc]
    n_valid = len(valid_mags)

    if n_valid < 30:
        return None, mc, None

    mean_mag = float(np.mean(valid_mags))
    denom = mean_mag - (mc - 0.05)
    if denom <= 0:
        return None, mc, None

    b_val = float(np.log10(np.e)) / denom
    sigma_b = b_val / float(np.sqrt(n_valid))
    return b_val, mc, sigma_b


def decluster_dataframe(
    df: pd.DataFrame,
    mag_col: str = "magnitude",
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    time_col: str = "ParsedDate",
) -> pd.DataFrame:
    """
    Artçı depremleri Gardner-Knopoff (1974) algoritmasıyla ASİMETRİK (Forward-Only) temizler.
    NumPy arama (searchsorted) ile 400 günlük katalogda dahi milisaniyeler içinde çalışır.
    """
    if df.empty:
        return df

    df = df.sort_values(by=time_col, ascending=True).reset_index(drop=True)
    n = len(df)
    if n <= 1:
        return df

    parsed_dt = pd.to_datetime(df[time_col])
    if getattr(parsed_dt.dt, "tz", None) is not None:
        parsed_dt = parsed_dt.dt.tz_convert(UTC_TZ).dt.tz_localize(None)
    ts_sec = (parsed_dt - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.float64)

    mags = df[mag_col].to_numpy(dtype=np.float64)
    lats_rad = np.radians(df[lat_col].to_numpy(dtype=np.float64))
    lons_rad = np.radians(df[lon_col].to_numpy(dtype=np.float64))

    is_main = np.ones(n, dtype=bool)
    r_windows = 10.0 ** (0.1254 * mags + 0.2268)
    t_days_arr = np.where(mags < 6.5, 10.0 ** (0.5555 * mags - 1.1), 10.0 ** (0.032 * mags + 2.3))
    t_sec_arr = t_days_arr * 86400.0

    for i in range(n):
        if not is_main[i]:
            continue

        t0 = ts_sec[i]
        j_start = int(np.searchsorted(ts_sec, t0, side="right"))
        j_end = int(np.searchsorted(ts_sec, t0 + t_sec_arr[i], side="right"))
        if j_end <= j_start:
            continue

        main_mag = mags[i]
        cand_mask = is_main[j_start:j_end] & (mags[j_start:j_end] < main_mag)
        if not np.any(cand_mask):
            continue

        cand_idx = np.flatnonzero(cand_mask) + j_start
        dlat = lats_rad[cand_idx] - lats_rad[i]
        dlon = lons_rad[cand_idx] - lons_rad[i]
        a = np.sin(dlat * 0.5) ** 2 + np.cos(lats_rad[i]) * np.cos(lats_rad[cand_idx]) * (np.sin(dlon * 0.5) ** 2)
        distances = 6371.0 * 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))

        aftershocks = cand_idx[distances <= r_windows[i]]
        if len(aftershocks) > 0:
            is_main[aftershocks] = False

    return df.iloc[np.flatnonzero(is_main)].copy()


def _fetch_usgs_diagnostic_count() -> int:
    """USGS beslemesinden salt tanı/karşılaştırma amaçlı olay sayısını okur (SQLite veya b hesabına girmez)."""
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(USGS_WEEK_URL, headers=headers, timeout=6)
    resp.raise_for_status()
    count = 0
    for feature in resp.json().get("features", []):
        coords = feature.get("geometry", {}).get("coordinates", [])
        if len(coords) >= 2:
            lon, lat = float(coords[0]), float(coords[1])
            if 25.0 <= lon <= 45.0 and 35.0 <= lat <= 43.0:
                count += 1
    return count


def fetch_live_data(force: bool = False) -> None:
    """Tek yetkili AFAD v2 akışını (72 saatlik revizyon upsert) SQLite veritabanına yazar."""
    global last_update, source_status, _last_fetch_monotonic, _last_usgs_diag_monotonic, _catalog_version

    with _data_lock:
        now_mono = time.monotonic()
        if not force and _last_fetch_monotonic > 0 and (now_mono - _last_fetch_monotonic) < CACHE_TTL_SECONDS:
            return

        errors: list[str] = []
        afad_upserted = 0
        usgs_diag = source_status.get("usgs_diagnostic_count", 0)

        try:
            with catalog_db.open_connection() as conn:
                stats_before = catalog_db.get_db_stats(conn)
                if stats_before["events_24h"] == 0:
                    afad_upserted = catalog_db.backfill_afad_recent(conn, days=10)
                else:
                    afad_upserted = catalog_db.sync_afad_live(conn, lookback_hours=72)
        except Exception as e:
            errors.append(f"AFAD senkronizasyon hatası: {e}")
            print(f"AFAD Hatası: {e}")

        if force or _last_usgs_diag_monotonic == 0.0 or (now_mono - _last_usgs_diag_monotonic) > 300:
            try:
                usgs_diag = _fetch_usgs_diagnostic_count()
                _last_usgs_diag_monotonic = now_mono
            except Exception as e:
                errors.append(f"USGS tanı hatası: {e}")

        last_update = get_tr_now()
        _last_fetch_monotonic = now_mono
        if afad_upserted > 0:
            _catalog_version += 1

        source_status = {
            "afad_source": "afad_apiv2",
            "afad_upserted": afad_upserted,
            "usgs_diagnostic_count": usgs_diag,
            "last_error": " | ".join(errors) if errors else None,
            "last_fetch_at": last_update.isoformat(),
        }


async def background_radar_scan() -> None:
    print("Telegram nöbetçisi (AFAD Tek Katalog) başlatıldı. 5 dakikada bir tarama yapacak.")
    await asyncio.sleep(2)
    first_pass = True

    while True:
        if not first_pass:
            await asyncio.sleep(SCAN_INTERVAL_SECONDS)
        first_pass = False

        try:
            await asyncio.to_thread(fetch_live_data, True)
            anom_data = await asyncio.to_thread(get_live_anomalies)
            now_utc = get_utc_naive_now()

            for anom in anom_data.get("anomalies", []):
                if anom["alert_level"] in ("red", "orange"):
                    grid_key = anom["grid_key"]
                    last_alert = alerted_grids.get(grid_key)

                    if not last_alert or (now_utc - last_alert).total_seconds() > ALERT_COOLDOWN_SECONDS:
                        header = (
                            "🔴 YÜKSEK b-DEĞERİ ANOMALİSİ (Deneysel)"
                            if anom["alert_level"] == "red"
                            else "⚠️ ORTA b-DEĞERİ ANOMALİSİ (Deneysel)"
                        )
                        msg = f"{header}\n\n📍 <b>Bölge:</b> {anom['location']}\n"
                        msg += f"📊 <b>b-Değeri:</b> {anom['description']} (Zemin: {anom['baseline']})\n"
                        msg += "📡 <b>Kaynak:</b> AFAD Tek Katalog (Poligon + &lt;=40 km)\n"
                        msg += f"📈 <b>Sarsıntı (Artçılar Hariç):</b> {anom['earthquake_count']}\n"
                        msg += f"🔥 <b>Max Büyüklük:</b> M{anom['max_magnitude']}\n\n"
                        msg += f"📝 <b>Not:</b> {anom['user_note']}"

                        ai_text = await asyncio.to_thread(generate_seismic_ai_commentary, anom)
                        if ai_text:
                            msg += f"\n\n🧠 <b>Gemini Sismotektonik Yorum:</b> {html.escape(ai_text)}"

                        if await asyncio.to_thread(send_telegram_alert, msg):
                            alerted_grids[grid_key] = now_utc
                            with catalog_db.open_connection() as conn:
                                catalog_db.record_alert_sent(
                                    conn,
                                    grid_key,
                                    anom["alert_level"],
                                    anom["earthquake_count"],
                                    sent_at_utc=now_utc,
                                )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"Arkaplan Tarama Hatası: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global alerted_grids, _catalog_version
    catalog_db.init_db()
    load_baseline_memory()

    with catalog_db.open_connection() as conn:
        stats = catalog_db.get_db_stats(conn)
        if stats["total_events"] == 0 and os.path.exists("afad_2012_2026_temiz.csv"):
            print("Veritabanı boş: afad_2012_2026_temiz.csv SQLite deposuna aktarılıyor...")
            catalog_db.seed_from_afad_csv(conn, "afad_2012_2026_temiz.csv")
            stats = catalog_db.get_db_stats(conn)
        alerted_grids = catalog_db.load_alert_cooldowns(conn, ALERT_COOLDOWN_SECONDS)
        _catalog_version += 1
        print(
            f"SQLite hazır: {stats['total_events']:,} AFAD olayı, "
            f"{len(alerted_grids)} aktif soğuma kaydı."
        )

    task = asyncio.create_task(background_radar_scan())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Sismik Radar API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.exists("frontend"):
    app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    try:
        with open("frontend/index.html", "r", encoding="utf-8") as f:
            html_content = f.read()
        maps_key = os.getenv("GOOGLE_MAPS_API_KEY", "").strip()
        return html_content.replace("{{GOOGLE_MAPS_API_KEY}}", maps_key)
    except Exception as e:
        return f"<h1>Hata</h1><p>frontend/index.html dosyası bulunamadı: {e}</p>"


@app.get("/api/health")
def health_check():
    with catalog_db.open_connection() as conn:
        db_stats = catalog_db.get_db_stats(conn)

    return {
        "status": "healthy",
        "service": "sismik-radar",
        "catalog_source": "AFAD",
        "uptime_seconds": round(time.monotonic() - START_TIME_MONOTONIC, 1),
        "cached_earthquakes": db_stats["total_events"],
        "db_stats": db_stats,
        "baseline_grids": len(baseline_b_values),
        "polygon_filter": True,
        "max_depth_km": catalog_db.MAX_SHALLOW_DEPTH_KM,
        "fallback_baseline_removed": True,
        "telegram_configured": bool(TELEGRAM_TOKEN and CHAT_ID),
        "maps_key_configured": bool(os.getenv("GOOGLE_MAPS_API_KEY", "").strip()),
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()),
        "gemini_model": os.getenv("GEMINI_MODEL", GEMINI_MODEL).strip() or "gemini-4-hydrogen",
        "last_update": last_update.isoformat(),
        "source_status": source_status,
    }


@app.post("/api/ai-interpret")
async def ai_interpret(payload: dict = Body(...)):
    api_key = os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()
    model = os.getenv("GEMINI_MODEL", GEMINI_MODEL).strip() or "gemini-4-hydrogen"
    if not api_key:
        return {
            "status": "disabled",
            "model": model,
            "commentary": (
                "AI yorumu için .env dosyasında GEMINI_API_KEY tanımlanmalıdır "
                "(Google AI Studio / Developer Program kredisi ile ücretsiz kullanabilirsiniz)."
            ),
        }

    text = await asyncio.to_thread(generate_seismic_ai_commentary, payload)
    if not text:
        return {
            "status": "error",
            "model": model,
            "commentary": "Gemini API şu anda yanıt üretemedi. Lütfen anahtarınızı ve kotanızı kontrol edin.",
        }
    return {"status": "ok", "model": model, "commentary": text}


@app.get("/api/earthquakes")
def get_earthquakes(hours: int = 48):
    fetch_live_data()
    with catalog_db.open_connection() as conn:
        filtered_eqs = catalog_db.get_recent_earthquakes(conn, hours=hours)
    return {"earthquakes": filtered_eqs}


def _compute_live_anomalies() -> dict:
    with catalog_db.open_connection() as conn:
        df = catalog_db.get_analysis_dataframe(
            conn,
            days=DECLUSTER_LOOKBACK_DAYS,
            polygon_only=True,
            shallow_only=True,
        )

    if df.empty or len(df) < 30:
        return {"count": 0, "anomalies": []}

    df["ParsedDate"] = pd.to_datetime(df["event_time_utc"])
    df = decluster_dataframe(df, "magnitude", "latitude", "longitude", "ParsedDate")

    eval_cutoff = get_utc_naive_now() - timedelta(days=LIVE_EVAL_WINDOW_DAYS)
    eval_df = df[df["ParsedDate"] >= eval_cutoff].copy()
    if len(eval_df) < 30:
        return {"count": 0, "anomalies": []}

    coords = np.radians(eval_df[["latitude", "longitude"]].values)
    eps_rad = 35.0 / 6371.0
    db_scan = DBSCAN(eps=eps_rad, min_samples=8, algorithm="ball_tree", metric="haversine").fit(coords)
    eval_df["cluster"] = db_scan.labels_
    clusters = eval_df[eval_df["cluster"] != -1]

    anomalies = []
    for _, group in clusters.groupby("cluster"):
        mags = group["magnitude"].values
        b_val, mc, sigma_b = calculate_mc_and_b(mags)
        if b_val is None or sigma_b is None:
            continue

        center_lat = float(group["latitude"].mean())
        center_lon = float(group["longitude"].mean())
        grid_lat = float(np.floor(center_lat / 0.5) * 0.5)
        grid_lon = float(np.floor(center_lon / 0.5) * 0.5)
        grid_key = f"{grid_lat},{grid_lon}"

        # Faz 0 kuralı: 0.90 varsayılanı yok — zemin ölçümü olmayan grid değerlendirme dışı kalır.
        if grid_key not in baseline_b_values:
            continue
        baseline = float(baseline_b_values[grid_key])

        max_mag = float(np.max(mags))
        eq_count = int(len(group))

        lat_diff = (float(group["latitude"].max()) - float(group["latitude"].min())) * 111.0
        lon_diff = (float(group["longitude"].max()) - float(group["longitude"].min())) * 85.0
        radius_km = min(max(max(lat_diff, lon_diff) / 2.0 + 10.0, 20.0), 80.0)

        conservative_b = b_val + sigma_b
        deviation = (baseline - conservative_b) / baseline

        if deviation > 0.2:
            alert_level = "red"
            user_note = (
                f"YÜKSEK b-DEĞERİ DÜŞÜŞÜ (Deneysel, Grid: {grid_key}): İstatistiksel b-değeri "
                f"zemin ortalamasının %{deviation * 100:.1f} altında. (Güncel b: {b_val:.2f}, Zemin b: {baseline:.2f})"
            )
        elif deviation > 0.1:
            alert_level = "orange"
            user_note = (
                f"ORTA DÜZEY b-DEĞERİ DÜŞÜŞÜ (Deneysel, Grid: {grid_key}): İstatistiksel b-değeri "
                f"zemin ortalamasının %{deviation * 100:.1f} altında. (Güncel b: {b_val:.2f}, Zemin b: {baseline:.2f})"
            )
        else:
            alert_level = "yellow"
            user_note = (
                f"OLAĞAN SEYİR (Grid: {grid_key}): Enerji çıkışı bölgesel zemin aralığında seyrediyor. "
                f"(Güncel b: {b_val:.2f}, Zemin b: {baseline:.2f})"
            )

        anomalies.append({
            "latitude": center_lat,
            "longitude": center_lon,
            "radius_km": radius_km,
            "alert_level": alert_level,
            "description": f"{b_val:.2f} ±{sigma_b:.2f}",
            "earthquake_count": eq_count,
            "max_magnitude": max_mag,
            "user_note": user_note,
            "location": str(group.iloc[0]["location"]) if "location" in group.columns else "Canlı Küme",
            "grid_key": grid_key,
            "baseline_confidence": "measured",
            "baseline": baseline,
        })

    return {"count": len(anomalies), "anomalies": anomalies}


@app.get("/api/anomalies")
def get_live_anomalies():
    with catalog_db.open_connection() as conn:
        stats = catalog_db.get_db_stats(conn)
    if stats["events_24h"] == 0:
        fetch_live_data()

    with _anomalies_lock:
        now_mono = time.monotonic()
        if (
            _anomalies_cache["version"] == _catalog_version
            and (now_mono - _anomalies_cache["monotonic"]) < ANOMALY_CACHE_TTL_SECONDS
        ):
            return _anomalies_cache["payload"]

        payload = _compute_live_anomalies()
        _anomalies_cache["version"] = _catalog_version
        _anomalies_cache["monotonic"] = time.monotonic()
        _anomalies_cache["payload"] = payload
        return payload


@app.get("/api/stats")
def get_stats():
    with catalog_db.open_connection() as conn:
        stats = catalog_db.get_db_stats(conn)
    if stats["events_24h"] == 0:
        fetch_live_data()
        with catalog_db.open_connection() as conn:
            stats = catalog_db.get_db_stats(conn)

    total_24h = stats["events_24h"]
    anom_data = get_live_anomalies()

    return {
        "total_24h": total_24h,
        "total_24h_str": f"{total_24h:,}".replace(",", "."),
        "max_magnitude_24h": float(stats["max_magnitude_24h"]),
        "active_anomalies": anom_data["count"],
        "last_update": last_update.isoformat(),
    }


@app.post("/api/analyze-history")
async def analyze_history(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        try:
            text = contents.decode("utf-8")
        except UnicodeDecodeError:
            text = contents.decode("iso-8859-9", errors="replace")

        df = pd.read_csv(StringIO(text))

        date_col = next((col for col in df.columns if any(x in col.lower() for x in ("date", "time", "tarih", "zaman"))), None)
        lat_col = next((col for col in df.columns if any(x in col.lower() for x in ("lat", "enlem"))), "Latitude")
        lon_col = next((col for col in df.columns if any(x in col.lower() for x in ("lon", "boylam"))), "Longitude")
        depth_col = next((col for col in df.columns if any(x in col.lower() for x in ("depth", "derinlik"))), None)
        mag_col = next((col for col in df.columns if any(x in col.lower().replace("ü", "u") for x in ("mag", "buyukluk", "magnitude"))), "Magnitude")
        loc_col = next((col for col in df.columns if any(x in col.lower() for x in ("loc", "yer", "konum"))), None)

        if date_col:
            df["ParsedDate"] = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
        else:
            df["ParsedDate"] = pd.Timestamp.now()

        df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
        df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
        df[mag_col] = pd.to_numeric(df[mag_col], errors="coerce")
        df = df.dropna(subset=[lat_col, lon_col, mag_col, "ParsedDate"]).copy()

        # Poligon + derinlik (<= 40 km) filtresi
        poly_mask = [catalog_db.point_in_turkey_polygon(float(la), float(lo)) for la, lo in zip(df[lat_col], df[lon_col])]
        df = df[poly_mask].copy()
        if depth_col:
            df[depth_col] = pd.to_numeric(df[depth_col], errors="coerce")
            df = df[df[depth_col].fillna(0.0) <= catalog_db.MAX_SHALLOW_DEPTH_KM].copy()

        df = decluster_dataframe(df, mag_col, lat_col, lon_col, "ParsedDate")

        total_eq = len(df)
        if total_eq < 30:
            return {"error": "Veri seti akademik analiz için çok küçük (Temizlik sonrası min. 30 deprem gerekli).", "anomalies": []}

        min_date = df["ParsedDate"].min()
        max_date = df["ParsedDate"].max()

        start_date_str = min_date.strftime("%d.%m.%Y") if pd.notnull(min_date) else "Bilinmiyor"
        end_date_str = max_date.strftime("%d.%m.%Y") if pd.notnull(max_date) else "Bilinmiyor"
        total_eq_str = f"{total_eq:,}".replace(",", ".")

        df["TimeWindow"] = (df["ParsedDate"] - min_date).dt.days // 30

        anomalies = []
        eps_rad = 35.0 / 6371.0

        for _, window_df in df.groupby("TimeWindow"):
            if len(window_df) < 30:
                continue

            window_df = window_df.copy()
            coords = np.radians(window_df[[lat_col, lon_col]].values)
            db_scan = DBSCAN(eps=eps_rad, min_samples=8, algorithm="ball_tree", metric="haversine").fit(coords)
            window_df["cluster"] = db_scan.labels_
            clusters = window_df[window_df["cluster"] != -1]

            for _, group in clusters.groupby("cluster"):
                mags = group[mag_col].values
                b_val, mc, sigma_b = calculate_mc_and_b(mags)
                if b_val is None or sigma_b is None:
                    continue

                center_lat = float(group[lat_col].mean())
                center_lon = float(group[lon_col].mean())
                g_lat = float(np.floor(center_lat / 0.5) * 0.5)
                g_lon = float(np.floor(center_lon / 0.5) * 0.5)
                g_key = f"{g_lat},{g_lon}"

                if g_key not in baseline_b_values:
                    continue
                b_baseline = float(baseline_b_values[g_key])

                max_mag = float(np.max(mags))
                eq_count = int(len(group))

                lat_diff = (float(group[lat_col].max()) - float(group[lat_col].min())) * 111.0
                lon_diff = (float(group[lon_col].max()) - float(group[lon_col].min())) * 85.0
                radius_km = min(max(max(lat_diff, lon_diff) / 2.0 + 10.0, 20.0), 80.0)

                conservative_b = b_val + sigma_b
                dev = (b_baseline - conservative_b) / b_baseline

                if dev > 0.2:
                    alert_level = "red"
                    user_note = f"YÜKSEK b-DEĞERİ DÜŞÜŞÜ (Deneysel, Grid: {g_key}): Tarihsel dönem b-değeri zemin altında. (b={b_val:.2f}, Zemin: {b_baseline:.2f})"
                elif dev > 0.1:
                    alert_level = "orange"
                    user_note = f"ORTA DÜZEY b-DEĞERİ DÜŞÜŞÜ (Deneysel, Grid: {g_key}): Geçmişte b-değeri zemin altına inmiş. (b={b_val:.2f}, Zemin: {b_baseline:.2f})"
                else:
                    alert_level = "yellow"
                    user_note = f"OLAĞAN SEYİR (Grid: {g_key}): Enerji çıkışı bölge zemininde seyretmiş. (b={b_val:.2f}, Zemin: {b_baseline:.2f})"

                loc_name = str(group.iloc[0][loc_col]) if loc_col else "Tarihsel Küme"

                anomalies.append({
                    "latitude": center_lat,
                    "longitude": center_lon,
                    "radius_km": radius_km,
                    "alert_level": alert_level,
                    "description": f"{b_val:.2f} ±{sigma_b:.2f}",
                    "earthquake_count": eq_count,
                    "max_magnitude": max_mag,
                    "user_note": user_note,
                    "location": loc_name,
                    "baseline_confidence": "measured",
                    "baseline": b_baseline,
                })

        return {
            "count": len(anomalies),
            "total_analyzed": total_eq,
            "total_analyzed_str": total_eq_str,
            "start_date": start_date_str,
            "end_date": end_date_str,
            "anomalies": anomalies,
        }
    except Exception as e:
        print(f"Tarihsel Analiz Hatası: {e}")
        return {"error": f"Analiz Hatası: {str(e)}", "anomalies": []}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
