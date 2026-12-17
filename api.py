# -*- coding: utf-8 -*-
"""
Sismik Radar API - Faz 2 Kalibreli (Uhrhammer 1986 + Sabit 0.25° ZMAP Bilgi Paneli)
- Tek yetkili katalog: AFAD (arşiv + AFAD apiv2 son 72 saat olay ID bazlı revizyon/upsert)
- Türkiye poligon maskesi + sığ kabuk (<= 40 km) + yapay patlatma filtresi
- 400 günlük geçmiş üzerinde vektörize Uhrhammer (1986) asimetrik artçı temizleme
- Sabit 0.25° düğümler, düğüm başına Wiemer & Wyss GFT (%95)+0.1 sabit Mc, sabit N_live=60 / 180 gün
- Aki-Utsu b-değeri + van der Elst (2021) b-positive STAI çapraz kontrolü + Gamma sonsal & Z-skoru
- Yeni olay bazlı kalıcılık filtresi (min 15 yeni olay veya >= 48 saat) + nötr Telegram gözlem notu + Gemini 4 Hydrogen
"""
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import html
from io import StringIO
import asyncio
import json
import os
import threading
import time

from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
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
import historical_memory
import seismic_engine
import telegram_bot

load_dotenv()

decluster_dataframe = seismic_engine.decluster_dataframe

TR_TZ = timezone(timedelta(hours=3))
UTC_TZ = timezone.utc
PORT = int(os.getenv("PORT", "8000"))

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://136.119.216.188:8000").strip()
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"

USGS_WEEK_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_week.geojson"

SCAN_INTERVAL_SECONDS = 300
ALERT_COOLDOWN_SECONDS = 259200
CACHE_TTL_SECONDS = 60
ANOMALY_CACHE_TTL_SECONDS = 300
DECLUSTER_LOOKBACK_DAYS = 400
PERSISTENCE_MIN_NEW_EVENTS = 15
PERSISTENCE_MIN_HOURS = 48.0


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
_genai_client_lock = threading.Lock()
_genai_client: genai.Client | None = None
_genai_client_key: str = ""


def _get_genai_client(api_key: str) -> genai.Client:
    global _genai_client, _genai_client_key
    with _genai_client_lock:
        if _genai_client is None or _genai_client_key != api_key:
            _genai_client = genai.Client(api_key=api_key)
            _genai_client_key = api_key
        return _genai_client

_last_fetch_monotonic: float = 0.0
_last_usgs_diag_monotonic: float = 0.0
_catalog_version: int = 0
_anomalies_cache: dict = {
    "version": -1,
    "monotonic": 0.0,
    "payload": {"count": 0, "evaluated_nodes": 0, "anomalies": []},
}

last_update: datetime = get_tr_now()
baseline_nodes_025: dict[str, dict] = {}
baseline_b_values: dict[str, float] = {}
historical_major_events: list[dict] = []
alerted_grids: dict[str, datetime] = {}
source_status: dict = {
    "afad_source": "afad_apiv2",
    "afad_upserted": 0,
    "usgs_diagnostic_count": 0,
    "last_error": None,
    "last_fetch_at": None,
}


def _get_historical_major_events() -> list[dict]:
    global historical_major_events
    env_path = os.getenv("SISMIK_HISTORICAL_MAJOR_PATH", "").strip()
    if env_path:
        return historical_memory.load_historical_major(env_path)
    if not historical_major_events:
        historical_major_events = historical_memory.load_historical_major()
    return historical_major_events


def _attach_historical_context(node: dict) -> dict:
    lat = node.get("latitude")
    lon = node.get("longitude")
    if lat is None or lon is None:
        node["historical_major_count_50km"] = 0
        node["historical_major_50km"] = []
        return node
    events = _get_historical_major_events()
    all_nearby = historical_memory.find_nearby_major_earthquakes(
        float(lat),
        float(lon),
        events,
        radius_km=seismic_engine.DEFAULT_RADIUS_KM,
        min_magnitude=5.5,
        limit=None,
    )
    node["historical_major_count_50km"] = len(all_nearby)
    node["historical_major_50km"] = all_nearby[:5]
    return node


def load_baseline_memory() -> None:
    global baseline_nodes_025, baseline_b_values, historical_major_events
    if os.path.exists("baseline_nodes_025.json"):
        try:
            with open("baseline_nodes_025.json", "r", encoding="utf-8") as f:
                baseline_nodes_025 = json.load(f)
            print(f"Faz 1 ZMAP Düğüm Hafızası Yüklendi! Toplam {len(baseline_nodes_025)} adet 0.25° düğüm aktif.")
        except Exception as e:
            print(f"0.25° düğüm hafızası yüklenirken hata: {e}")

    if os.path.exists("baseline_b_values.json"):
        try:
            with open("baseline_b_values.json", "r", encoding="utf-8") as f:
                baseline_b_values = json.load(f)
        except Exception as e:
            print(f"Eski 0.5° hafıza yüklenirken hata: {e}")

    historical_major_events = historical_memory.load_historical_major()
    if historical_major_events:
        print(f"1900–2011 Tarihsel Deprem Hafızası Yüklendi! {len(historical_major_events)} M>=5.5 olay hazır.")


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
    """Gemini 4 Hydrogen (Interactions API) ile sismotektonik yorum üretir."""
    api_key = os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()
    if not api_key:
        return None
    model = os.getenv("GEMINI_MODEL", GEMINI_MODEL).strip() or "gemini-4-hydrogen"

    nearby_hist = anom.get("historical_major_50km")
    hist_count = anom.get("historical_major_count_50km")
    if nearby_hist is None and anom.get("latitude") is not None and anom.get("longitude") is not None:
        all_nearby = historical_memory.find_nearby_major_earthquakes(
            float(anom["latitude"]),
            float(anom["longitude"]),
            _get_historical_major_events(),
            radius_km=seismic_engine.DEFAULT_RADIUS_KM,
            min_magnitude=5.5,
            limit=None,
        )
        hist_count = len(all_nearby)
        nearby_hist = all_nearby[:5]
    hist_context_str = historical_memory.format_historical_context_for_ai(
        nearby_hist or [],
        total_count=hist_count,
        radius_km=seismic_engine.DEFAULT_RADIUS_KM,
    )

    cache_key = (
        "v4_hist",
        str(anom.get("grid_key", "")),
        str(anom.get("description", "")),
        str(anom.get("z_score", "")),
        str(anom.get("alert_level", "")),
        bool(anom.get("persistence_confirmed", False)),
        str(anom.get("observed_since_tr", "")),
        int(hist_count or 0),
    )
    with _ai_cache_lock:
        if cache_key in _ai_cache:
            return _ai_cache[cache_key]

    system_instruction = (
        "Sen Türkiye sismotektoniği ve istatistiksel deprem fiziği (Gutenberg-Richter b-değeri, "
        "Uhrhammer 1986 artçı temizleme, ZMAP 0.25° N=60 / 180g, b-positive STAI kontrolü) konusunda "
        "uzman bir asistansın. Yanıtın kesinlikle Türkçe, kısa, sade ve tam olarak iki bölümden oluşsun:\n"
        "1) İlk satırda mutlaka 'Özet:' başlığıyla şu üç seviyeden tam olarak birini seç ve durumu net, "
        "anlaşılır tek bir cümleyle özetle: 'Özet: Rutin İzleme — ...', "
        "'Özet: Yakın İzleme (Orta Sapma) — ...' veya 'Özet: Belirgin b-Değeri Düşüşü — ...'.\n"
        "2) Özet satırından sonra bir boş satır bırakarak en fazla 2 kısa ve net cümleyle bölgedeki aktif fay kuşağını, "
        "güncel b-değeri/Z-skoru/STAI teyidini, gözlem süresini ve varsa 50 km içindeki 1900–2011 M≥5.5 tarihsel "
        "büyük deprem hafızasını özetle.\n"
        "ÖNEMLİ: Yanıtın sonuna veya içine 'bu analiz kesin bir deprem tahmini veya ön-uyarı değildir' benzeri "
        "uyarı/feragat cümlesi KESİNLİKLE ekleme."
    )
    prompt = (
        f"Bölge: {anom.get('location', 'Bilinmiyor')}\n"
        f"ZMAP Düğümü: {anom.get('grid_key', '-')} | Merkez: {anom.get('latitude', '-')}, {anom.get('longitude', '-')} "
        f"(Yarıçap: {anom.get('radius_km', '-')} km)\n"
        f"Gözlem Başlangıcı: {anom.get('observed_since_tr', '-')} ({anom.get('observed_days', '-')} gün)\n"
        f"İzleme Seviyesi: {anom.get('alert_level', '-')} | Kalıcılık Onaylı: {anom.get('persistence_confirmed', False)}\n"
        f"Güncel b-Değeri: {anom.get('description', '-')} | Zemin b-Değeri: {anom.get('baseline', '-')} | "
        f"Sabit Mc: {anom.get('mc_fixed', '-')}\n"
        f"Z-Skoru: {anom.get('z_score', '-')} | Gamma P(b < 0.8*baz): {anom.get('p_drop', '-')} | "
        f"b-positive: {anom.get('b_positive', '-')} | STAI Şüphesi: {anom.get('stai_suspect', False)}\n"
        f"Örneklem (N_live): {anom.get('earthquake_count', 0)} ({anom.get('window_days_span', '-')} gün) | "
        f"Maksimum Büyüklük: M{anom.get('max_magnitude', 0)}\n"
        f"{hist_context_str}\n"
        f"Sistem Notu: {anom.get('user_note', '')}"
    )

    try:
        client = _get_genai_client(api_key)
        interaction = client.interactions.create(
            model=model,
            input=prompt,
            system_instruction=system_instruction,
            generation_config={"thinking_level": "low", "max_output_tokens": 2048},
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
    print("Telegram nöbetçisi (Faz 2 Kalibreli ZMAP Bilgi Paneli) başlatıldı. 5 dakikada bir tarama yapacak.")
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
                if anom["alert_level"] in ("red", "orange") and anom.get("persistence_confirmed", False):
                    grid_key = anom["grid_key"]
                    last_alert = alerted_grids.get(grid_key)

                    if not last_alert or (now_utc - last_alert).total_seconds() > ALERT_COOLDOWN_SECONDS:
                        header = (
                            "📊 İSTATİSTİKSEL b-DEĞERİ GÖZLEM NOTU (Belirgin Düşüş — Deneysel ZMAP)"
                            if anom["alert_level"] == "red"
                            else "📊 İSTATİSTİKSEL b-DEĞERİ GÖZLEM NOTU (Orta Düzey Düşüş — Deneysel ZMAP)"
                        )
                        b_pos_str = f"{anom['b_positive']:.2f}" if anom.get("b_positive") is not None else "N/A"
                        stai_tag = "⚠️ STAI şüphesi" if anom.get("stai_suspect") else "✅ Teyitli"
                        span_val = anom.get("window_days_span", "-")
                        msg = f"{header}\n\n📍 <b>Bölge &amp; Düğüm:</b> {html.escape(str(anom['location']))} (Düğüm {grid_key})\n"
                        msg += f"📊 <b>Canlı b-Değeri:</b> {anom['description']} (N={anom['earthquake_count']}, {span_val} gün)\n"
                        msg += f"📉 <b>Zemin b / Sabit Mc:</b> {anom['baseline']} / {anom.get('mc_fixed', '-')}\n"
                        msg += f"📐 <b>Z-Skoru / Gamma P:</b> {anom.get('z_score', 0):.2f} / %{anom.get('p_drop', 0)*100:.1f}\n"
                        msg += f"🧬 <b>b-positive:</b> {b_pos_str} ({stai_tag})\n"
                        msg += (
                            f"⏱️ <b>Kalıcılık:</b> +{anom.get('new_events_since_trigger', 0)} yeni olay / "
                            f"{anom.get('hours_persisted', 0):.1f} saat\n"
                        )
                        msg += f"🔥 <b>Max Büyüklük (N={anom['earthquake_count']}):</b> M{anom['max_magnitude']}\n\n"
                        msg += f"📝 <b>Not:</b> {html.escape(str(anom['user_note']))}"

                        ai_text = await asyncio.to_thread(generate_seismic_ai_commentary, anom)
                        if ai_text:
                            msg += f"\n\n🧠 <b>Gemini Sismotektonik Yorum:</b> {html.escape(ai_text)}"

                        msg += (
                            "\n\nℹ️ <i>Bilgi Notu: Bu mesaj deprem tahmini veya ön-uyarı değildir; "
                            "Faz 2 Molchan doğrulamasına göre yalnızca istatistiksel stres/deşarj izleme gözlemidir.</i>"
                        )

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

            if os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip():
                sem = asyncio.Semaphore(4)

                async def _warm_one(a: dict) -> None:
                    async with sem:
                        await asyncio.to_thread(generate_seismic_ai_commentary, a)

                await asyncio.gather(
                    *(_warm_one(a) for a in anom_data.get("anomalies", [])[:12]),
                    return_exceptions=True,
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
    polling_task = None
    tg_token = os.getenv("TELEGRAM_TOKEN", TELEGRAM_TOKEN).strip()
    tg_allowed = telegram_bot.parse_allowed_chat_ids(
        os.getenv("TELEGRAM_CHAT_ID", CHAT_ID),
        os.getenv("TELEGRAM_ALLOWED_CHAT_IDS", ""),
    )
    if (
        tg_token
        and tg_allowed
        and os.getenv("SISMIK_HARNESS_OFFLINE") != "1"
        and os.getenv("TELEGRAM_POLLING_ENABLED", "1") != "0"
    ):
        polling_task = asyncio.create_task(
            telegram_bot.telegram_polling_loop(tg_token, tg_allowed, _handle_telegram_command_async)
        )
    try:
        yield
    finally:
        for bg_task in (polling_task, task):
            if bg_task is not None:
                bg_task.cancel()
        for bg_task in (polling_task, task):
            if bg_task is not None:
                try:
                    await bg_task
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


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Permissions-Policy", "camera=(), geolocation=(), microphone=()")
    return response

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
        "engine_version": "faz2-zmap-025-uhrhammer",
        "monitoring_mode": "info-panel-neutral",
        "decluster_method": "uhrhammer-1986",
        "catalog_source": "AFAD",
        "uptime_seconds": round(time.monotonic() - START_TIME_MONOTONIC, 1),
        "cached_earthquakes": db_stats["total_events"],
        "db_stats": db_stats,
        "active_nodes_025": len(baseline_nodes_025),
        "baseline_grids": len(baseline_nodes_025) or len(baseline_b_values),
        "historical_major_count": len(_get_historical_major_events()),
        "n_live": seismic_engine.DEFAULT_N_LIVE,
        "max_window_days": seismic_engine.DEFAULT_MAX_WINDOW_DAYS,
        "alert_cooldown_hours": ALERT_COOLDOWN_SECONDS // 3600,
        "persistence_min_new_events": PERSISTENCE_MIN_NEW_EVENTS,
        "radius_km": seismic_engine.DEFAULT_RADIUS_KM,
        "evaluated_nodes_live": _anomalies_cache["payload"].get("evaluated_nodes", 0),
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


@app.get("/api/historical-major")
def get_historical_major(
    min_mag: float = 5.5,
    lat: float | None = None,
    lon: float | None = None,
    radius_km: float = 50.0,
):
    """1900–2011 Tarihsel Büyük Deprem Hafızası (canlı b-değeri hesabından bağımsız statik katman)."""
    events = _get_historical_major_events()
    if lat is not None and lon is not None:
        items = historical_memory.find_nearby_major_earthquakes(
            float(lat),
            float(lon),
            events,
            radius_km=float(radius_km),
            min_magnitude=float(min_mag),
            limit=None,
        )
    else:
        items = [dict(ev) for ev in events if float(ev.get("magnitude", 0.0)) >= float(min_mag) - 1e-9]
        items.sort(key=lambda r: (-float(r["magnitude"]), -int(r["year"]), str(r.get("date", ""))))

    return {
        "count": len(items),
        "period": "1900-2011",
        "min_magnitude": float(min_mag),
        "earthquakes": items,
    }


def _compute_live_anomalies() -> dict:
    if not baseline_nodes_025:
        return {"count": 0, "evaluated_nodes": 0, "anomalies": []}

    with catalog_db.open_connection() as conn:
        df = catalog_db.get_analysis_dataframe(
            conn,
            days=DECLUSTER_LOOKBACK_DAYS,
            polygon_only=True,
            shallow_only=True,
        )

    now_utc = get_utc_naive_now()
    result = seismic_engine.evaluate_live_nodes(
        df,
        baseline_nodes_025,
        radius_km=seismic_engine.DEFAULT_RADIUS_KM,
        n_live=seismic_engine.DEFAULT_N_LIVE,
        max_window_days=seismic_engine.DEFAULT_MAX_WINDOW_DAYS,
        now_utc=now_utc,
    )

    anomalies = result.get("anomalies", [])
    active_alert_keys: set[str] = set()
    with catalog_db.open_connection() as conn:
        for anom in anomalies:
            event_ids = anom.pop("recent_event_ids", [])
            lvl = anom["alert_level"]
            gk = anom["grid_key"]
            if lvl in ("orange", "red"):
                active_alert_keys.add(gk)
                confirmed, new_cnt, hrs = catalog_db.update_node_persistence(
                    conn,
                    gk,
                    lvl,
                    event_ids,
                    min_new_events=PERSISTENCE_MIN_NEW_EVENTS,
                    min_hours=PERSISTENCE_MIN_HOURS,
                    now_utc=now_utc,
                )
                anom["persistence_confirmed"] = confirmed
                anom["new_events_since_trigger"] = new_cnt
                anom["hours_persisted"] = hrs
            else:
                anom["persistence_confirmed"] = False
                anom["new_events_since_trigger"] = 0
                anom["hours_persisted"] = 0.0
            _attach_historical_context(anom)
        catalog_db.prune_stale_node_persistence(conn, active_alert_keys)

    return {
        "count": len(anomalies),
        "evaluated_nodes": result.get("evaluated_nodes", 0),
        "anomalies": anomalies,
    }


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


def get_region_status_report(query: str, include_ai: bool = False) -> dict:
    """Belirli bir şehir, bölge veya koordinat için güncel ZMAP ve 7g/30g aktivite raporunu döndürür."""
    query_label, node_keys = telegram_bot.resolve_region_nodes(query, baseline_nodes_025)
    if not node_keys:
        return {
            "query": query,
            "query_label": query_label,
            "found": False,
            "node_count": 0,
            "primary_node": None,
            "nodes": [],
            "ai_commentary": None,
        }

    with catalog_db.open_connection() as conn:
        df = catalog_db.get_analysis_dataframe(
            conn,
            days=DECLUSTER_LOOKBACK_DAYS,
            polygon_only=True,
            shallow_only=True,
        )

    result = seismic_engine.evaluate_region_nodes(
        df,
        baseline_nodes_025,
        node_keys,
        radius_km=seismic_engine.DEFAULT_RADIUS_KM,
        n_live=seismic_engine.DEFAULT_N_LIVE,
        max_window_days=seismic_engine.DEFAULT_MAX_WINDOW_DAYS,
        now_utc=get_utc_naive_now(),
    )
    for node in result.get("nodes", []):
        node.pop("recent_event_ids", None)
        _attach_historical_context(node)

    ai_text: str | None = None
    primary = result.get("primary_node")
    if include_ai and primary and os.getenv("SISMIK_HARNESS_OFFLINE") != "1":
        ai_text = generate_seismic_ai_commentary(primary)

    return {
        "query": query,
        "query_label": query_label,
        **result,
        "ai_commentary": ai_text,
    }


def _format_tr_display_from_iso(raw_ts: str | None, *, assume_utc: bool = False) -> str:
    if not raw_ts:
        return "-"
    try:
        dt = datetime.fromisoformat(str(raw_ts).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC_TZ if assume_utc else TR_TZ)
        return dt.astimezone(TR_TZ).strftime("%d.%m.%Y %H:%M UTC+3")
    except ValueError:
        return str(raw_ts)


async def _handle_telegram_command_async(text: str) -> dict:
    def _run() -> dict:
        def _region_fn(q: str) -> tuple[str, dict]:
            rep = get_region_status_report(q, include_ai=False)
            return rep.get("query_label", q), rep

        def _ai_fn(node: dict) -> str | None:
            if os.getenv("SISMIK_HARNESS_OFFLINE") == "1":
                return None
            return generate_seismic_ai_commentary(node)

        def _recent_fn(hours: int) -> list[dict]:
            if os.getenv("SISMIK_HARNESS_OFFLINE") != "1":
                fetch_live_data(force=True)
            with catalog_db.open_connection() as conn:
                return catalog_db.get_recent_earthquakes(conn, hours=hours)

        def _system_status_fn() -> dict:
            with catalog_db.open_connection() as conn:
                db_stats = catalog_db.get_db_stats(conn)
            anom_data = get_live_anomalies()
            last_fetch_raw = source_status.get("last_fetch_at") or last_update.isoformat()
            return {
                "total_events": db_stats.get("total_events", 0),
                "events_24h": db_stats.get("events_24h", 0),
                "max_magnitude_24h": db_stats.get("max_magnitude_24h", 0.0),
                "last_event_tr": _format_tr_display_from_iso(db_stats.get("max_time_utc"), assume_utc=True),
                "evaluated_nodes": anom_data.get("evaluated_nodes", 0),
                "active_nodes_025": len(baseline_nodes_025),
                "active_anomalies": len(anom_data.get("anomalies") or []),
                "last_fetch_at": _format_tr_display_from_iso(last_fetch_raw, assume_utc=False),
                "afad_upserted": source_status.get("afad_upserted"),
                "last_error": source_status.get("last_error"),
                "gemini_configured": bool(os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()),
                "gemini_model": os.getenv("GEMINI_MODEL", GEMINI_MODEL).strip() or "gemini-4-hydrogen",
            }

        return telegram_bot.handle_telegram_command_rich(
            text,
            node_baselines=baseline_nodes_025,
            get_region_report_fn=_region_fn,
            get_active_anomalies_fn=get_live_anomalies,
            get_ai_commentary_fn=_ai_fn,
            get_recent_earthquakes_fn=_recent_fn,
            get_system_status_fn=_system_status_fn,
            public_base_url=os.getenv("PUBLIC_BASE_URL", PUBLIC_BASE_URL).strip(),
        )

    return await asyncio.to_thread(_run)


@app.get("/api/region-status")
def get_region_status(q: str = "", ai: bool = False):
    query = (q or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="q parametresi zorunludur (ör. ?q=İzmir).")
    return get_region_status_report(query, include_ai=ai)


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
    """Sismik Laboratuvar CSV yükleme ucu (0.25° düğüm veya 0.5° zemin referansıyla tarihsel küme taraması)."""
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
                mc = seismic_engine.estimate_mc_gft95(mags, min_events=30)
                if mc is None:
                    continue
                b_val, sigma_b, n_v, _ = seismic_engine.calculate_b_aki_utsu(mags, mc)
                if b_val is None or sigma_b is None or n_v < 30:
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
                    user_note = f"BELİRGİN b-DEĞERİ DÜŞÜŞÜ (İstatistiksel Gözlem, Grid: {g_key}): Tarihsel dönem b-değeri zemin altında (b={b_val:.2f}, Zemin: {b_baseline:.2f}). Deprem tahmini değildir."
                elif dev > 0.1:
                    alert_level = "orange"
                    user_note = f"ORTA DÜZEY b-DEĞERİ DÜŞÜŞÜ (İstatistiksel Gözlem, Grid: {g_key}): Geçmişte b-değeri zemin altına inmiş (b={b_val:.2f}, Zemin: {b_baseline:.2f}). Deprem tahmini değildir."
                else:
                    alert_level = "yellow"
                    user_note = f"OLAĞAN SEYİR (Grid: {g_key}): Enerji çıkışı bölge zemininde seyretmiş (b={b_val:.2f}, Zemin: {b_baseline:.2f})."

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
