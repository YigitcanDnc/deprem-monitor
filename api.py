# -*- coding: utf-8 -*-
"""
Sismik Radar API - Gerçek Zamanlı Deprem Takip, Anomali Tespiti ve Telegram Uyarı Sistemi
- Çok kaynaklı canlı veri çekimi: Kandilli (birincil JSON API + doğrudan KOERI HTML yedek) ve USGS
- Gardner-Knopoff (1974) asimetrik artçı temizleme (forward-only declustering)
- DBSCAN mekânsal kümeleme + Aki-Utsu Maximum Likelihood b-değeri analizi
- Disk üzerinde kalıcı durum (cached_earthquakes + Telegram 12 saatlik soğuma hafızası)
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

load_dotenv()

TR_TZ = timezone(timedelta(hours=3))
DATA_DIR = os.getenv("DATA_DIR", "data")
STATE_FILE = os.path.join(DATA_DIR, "radar_state.json")
PORT = int(os.getenv("PORT", "8000"))

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"

KANDILLI_PRIMARY_URL = "https://api.orhanaydogdu.com.tr/deprem/kandilli/live?limit=500"
KANDILLI_FALLBACK_URL = "http://www.koeri.boun.edu.tr/scripts/lst0.asp"
USGS_WEEK_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_week.geojson"

SCAN_INTERVAL_SECONDS = 300
ALERT_COOLDOWN_SECONDS = 43200
CACHE_TTL_SECONDS = 60


def get_tr_now() -> datetime:
    """Türkiye saatini (UTC+3) timezone-aware döndürür."""
    return datetime.now(TR_TZ)


def get_tr_naive_now() -> datetime:
    """Dahili karşılaştırmalar için Türkiye yerel saatini naive datetime döndürür."""
    return get_tr_now().replace(tzinfo=None)


START_TIME_MONOTONIC = time.monotonic()
_data_lock = threading.Lock()
_state_lock = threading.Lock()
_ai_cache_lock = threading.Lock()
_ai_cache: dict[tuple, str] = {}

cached_earthquakes: list[dict] = []
last_update: datetime = get_tr_now()
baseline_b_values: dict[str, float] = {}
alerted_grids: dict[str, datetime] = {}
source_status: dict = {
    "kandilli_source": None,
    "kandilli_count": 0,
    "usgs_count": 0,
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


def load_state() -> None:
    """Diskteki önceki önbelleği ve Telegram soğuma zamanlarını yükler."""
    global cached_earthquakes, last_update, alerted_grids
    if not os.path.exists(STATE_FILE):
        return
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)

        cutoff = get_tr_naive_now() - timedelta(days=7)
        loaded_eqs = []
        for eq in payload.get("cached_earthquakes", []):
            try:
                ts = datetime.strptime(eq["timestamp"], "%Y-%m-%d %H:%M:%S")
                if ts >= cutoff:
                    loaded_eqs.append(eq)
            except Exception:
                continue
        loaded_eqs.sort(key=lambda x: x["timestamp"], reverse=True)
        cached_earthquakes = loaded_eqs

        loaded_alerts = {}
        now_naive = get_tr_naive_now()
        for gk, iso_str in payload.get("alerted_grids", {}).items():
            try:
                dt = datetime.fromisoformat(iso_str)
                if dt.tzinfo is not None:
                    dt = dt.astimezone(TR_TZ).replace(tzinfo=None)
                if (now_naive - dt).total_seconds() <= ALERT_COOLDOWN_SECONDS:
                    loaded_alerts[gk] = dt
            except Exception:
                continue
        alerted_grids = loaded_alerts

        last_upd_str = payload.get("last_update")
        if last_upd_str:
            parsed_upd = datetime.fromisoformat(last_upd_str)
            if parsed_upd.tzinfo is None:
                parsed_upd = parsed_upd.replace(tzinfo=TR_TZ)
            last_update = parsed_upd

        print(
            f"Kalıcı durum yüklendi: {len(cached_earthquakes)} deprem, "
            f"{len(alerted_grids)} aktif uyarı soğuma kaydı."
        )
    except Exception as e:
        print(f"Kalıcı durum yüklenirken hata oluştu: {e}")


def save_state() -> None:
    """Deprem önbelleğini ve Telegram soğuma zamanlarını diske atomik yazar."""
    with _state_lock:
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            tmp_path = f"{STATE_FILE}.tmp"
            payload = {
                "last_update": last_update.isoformat(),
                "cached_earthquakes": cached_earthquakes,
                "alerted_grids": {k: v.isoformat() for k, v in alerted_grids.items()},
            }
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp_path, STATE_FILE)
        except Exception as e:
            print(f"Durum diske kaydedilirken hata oluştu: {e}")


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
        f"Güncel b-Değeri: {anom.get('description', '-')} | Zemin b-Değeri: {anom.get('baseline', 0.9)} "
        f"({anom.get('baseline_confidence', 'fallback')})\n"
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
    mc = maxc + 0.2

    valid_mags = [m for m in magnitudes if m >= mc]
    n_valid = len(valid_mags)

    if n_valid < 30:
        return None, mc, None

    mean_mag = np.mean(valid_mags)

    try:
        b_val = np.log10(np.e) / (mean_mag - (mc - 0.05))
        sigma_b = b_val / np.sqrt(n_valid)
        return b_val, mc, sigma_b
    except ZeroDivisionError:
        return None, mc, None


def decluster_dataframe(
    df: pd.DataFrame,
    mag_col: str = "magnitude",
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    time_col: str = "ParsedDate",
) -> pd.DataFrame:
    """Artçı depremleri Gardner-Knopoff (1974) algoritmasıyla ASİMETRİK (Forward-Only) temizler.
    Büyük depremlerden ÖNCEKİ sismik fırtınaları (foreshocks) korur, sonrasındaki molozları siler."""
    if df.empty:
        return df

    df = df.copy()
    df = df.sort_values(by=time_col, ascending=True).reset_index(drop=True)
    df["is_mainshock"] = True

    for i in range(len(df)):
        if not df.loc[i, "is_mainshock"]:
            continue

        main_mag = df.loc[i, mag_col]
        main_lat = df.loc[i, lat_col]
        main_lon = df.loc[i, lon_col]
        main_time = df.loc[i, time_col]

        r_window = 10 ** (0.1254 * main_mag + 0.2268)
        if main_mag < 6.5:
            t_days = 10 ** (0.5555 * main_mag - 1.1)
        else:
            t_days = 10 ** (0.032 * main_mag + 2.3)

        time_window = timedelta(days=t_days)

        time_mask = (df[time_col] > main_time) & (df[time_col] <= main_time + time_window)
        candidates_idx = df.index[time_mask & df["is_mainshock"]]

        if len(candidates_idx) > 0:
            lat1, lon1 = np.radians(main_lat), np.radians(main_lon)
            lat2 = np.radians(df.loc[candidates_idx, lat_col].values)
            lon2 = np.radians(df.loc[candidates_idx, lon_col].values)

            dlat = lat2 - lat1
            dlon = lon2 - lon1
            a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
            distances = 6371.0 * 2 * np.arcsin(np.sqrt(a))

            aftershocks = candidates_idx[(distances <= r_window) & (df.loc[candidates_idx, mag_col] < main_mag)]
            df.loc[aftershocks, "is_mainshock"] = False

    return df[df["is_mainshock"]].drop(columns=["is_mainshock"])


def _fetch_kandilli_primary(headers: dict) -> list[dict]:
    items = []
    k_res = requests.get(KANDILLI_PRIMARY_URL, headers=headers, timeout=15).json()
    for eq in k_res.get("result", []):
        dt_obj = None
        ts = eq.get("created_at")
        if ts:
            try:
                dt_utc = datetime.fromtimestamp(int(ts), tz=timezone.utc)
                dt_obj = dt_utc.astimezone(TR_TZ).replace(tzinfo=None)
            except Exception:
                pass
        if not dt_obj:
            date_raw = eq.get("date_time")
            if date_raw:
                date_str = str(date_raw).replace(".", "-")
                try:
                    dt_obj = datetime.strptime(date_str, "%Y-%m-%d %H:%M:%S")
                except Exception:
                    pass
        if not dt_obj:
            continue

        coords = eq.get("geojson", {}).get("coordinates", [0, 0])
        if len(coords) < 2:
            continue

        items.append({
            "source": "Kandilli",
            "latitude": float(coords[1]),
            "longitude": float(coords[0]),
            "magnitude": float(eq.get("mag", 0) or 0),
            "depth": float(eq.get("depth", 0) or 0),
            "location": eq.get("title", "Bilinmeyen Konum"),
            "dt_obj": dt_obj,
        })
    return items


def _fetch_kandilli_koeri_direct(headers: dict) -> list[dict]:
    """Birincil API zaman aşımına uğrarsa doğrudan KOERI lst0.asp metin akışından veri çeker."""
    items = []
    resp = requests.get(KANDILLI_FALLBACK_URL, headers=headers, timeout=20)
    resp.raise_for_status()
    resp.encoding = "iso-8859-9"

    for line in resp.text.splitlines()[6:]:
        line = line.strip()
        if not line or line.startswith("-") or line.startswith("<"):
            continue
        parts = line.split()
        if len(parts) < 9:
            continue
        try:
            dt_obj = datetime.strptime(f"{parts[0]} {parts[1]}", "%Y.%m.%d %H:%M:%S")
            lat = float(parts[2])
            lon = float(parts[3])
            depth = float(parts[4])

            mags = []
            for m_str in parts[5:8]:
                if m_str != "-.-":
                    mags.append(float(m_str))
            if not mags:
                continue

            location = " ".join(parts[8:]).strip()
            items.append({
                "source": "Kandilli",
                "latitude": lat,
                "longitude": lon,
                "magnitude": max(mags),
                "depth": depth,
                "location": location or "Bilinmeyen Konum",
                "dt_obj": dt_obj,
            })
        except (ValueError, IndexError):
            continue
    return items


def _fetch_usgs(headers: dict) -> list[dict]:
    items = []
    u_res = requests.get(USGS_WEEK_URL, headers=headers, timeout=15).json()
    for feature in u_res.get("features", []):
        props = feature["properties"]
        geom = feature["geometry"]["coordinates"]
        lon, lat, depth = float(geom[0]), float(geom[1]), float(geom[2])

        if 25.0 <= lon <= 45.0 and 35.0 <= lat <= 43.0:
            dt_utc = datetime.fromtimestamp(props["time"] / 1000.0, tz=timezone.utc)
            dt_tr = dt_utc.astimezone(TR_TZ).replace(tzinfo=None)
            items.append({
                "source": "USGS",
                "latitude": lat,
                "longitude": lon,
                "magnitude": float(props.get("mag") or 0),
                "depth": depth,
                "location": props.get("place") or "Bilinmeyen Konum",
                "dt_obj": dt_tr,
            })
    return items


def fetch_live_data(force: bool = False) -> None:
    global cached_earthquakes, last_update, source_status

    with _data_lock:
        if not force and cached_earthquakes and (get_tr_now() - last_update).total_seconds() < CACHE_TTL_SECONDS:
            return

        raw_list = []
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
        }
        kandilli_source = None
        kandilli_items: list[dict] = []
        usgs_items: list[dict] = []
        errors: list[str] = []

        try:
            kandilli_items = _fetch_kandilli_primary(headers)
            if kandilli_items:
                kandilli_source = "orhanaydogdu"
        except Exception as e:
            errors.append(f"Kandilli birincil hatası: {e}")
            print(f"Kandilli Hatası: {e}")

        if not kandilli_items:
            try:
                kandilli_items = _fetch_kandilli_koeri_direct(headers)
                if kandilli_items:
                    kandilli_source = "koeri_direct"
            except Exception as e:
                errors.append(f"KOERI yedek hatası: {e}")
                print(f"KOERI Yedek Hatası: {e}")

        raw_list.extend(kandilli_items)

        try:
            usgs_items = _fetch_usgs(headers)
            raw_list.extend(usgs_items)
        except Exception as e:
            errors.append(f"USGS hatası: {e}")
            print(f"USGS Hatası: {e}")

        source_status = {
            "kandilli_source": kandilli_source,
            "kandilli_count": len(kandilli_items),
            "usgs_count": len(usgs_items),
            "last_error": " | ".join(errors) if errors else None,
            "last_fetch_at": get_tr_now().isoformat(),
        }

        raw_list.sort(key=lambda x: x["dt_obj"], reverse=True)

        final_list = []
        for eq in raw_list:
            is_duplicate = False
            for feq in final_list:
                time_diff = abs((eq["dt_obj"] - feq["dt_obj"]).total_seconds())
                if time_diff < 300:
                    lat_diff = abs(eq["latitude"] - feq["latitude"])
                    lon_diff = abs(eq["longitude"] - feq["longitude"])
                    if lat_diff < 0.15 and lon_diff < 0.15:
                        is_duplicate = True
                        break
            if not is_duplicate:
                final_list.append(eq)

        for eq in final_list:
            eq["timestamp"] = eq["dt_obj"].strftime("%Y-%m-%d %H:%M:%S")
            del eq["dt_obj"]

        if final_list:
            existing = {
                (eq["timestamp"], round(eq["latitude"], 2), round(eq["longitude"], 2))
                for eq in cached_earthquakes
            }
            new_entries = [
                eq
                for eq in final_list
                if (eq["timestamp"], round(eq["latitude"], 2), round(eq["longitude"], 2)) not in existing
            ]

            cutoff = get_tr_naive_now() - timedelta(days=7)
            combined_list = cached_earthquakes + new_entries
            cached_earthquakes = [
                eq for eq in combined_list if datetime.strptime(eq["timestamp"], "%Y-%m-%d %H:%M:%S") >= cutoff
            ]
            cached_earthquakes.sort(key=lambda x: x["timestamp"], reverse=True)
            last_update = get_tr_now()
            save_state()


async def background_radar_scan() -> None:
    print("Telegram nöbetçisi kuleye yerleştirildi. Radar 5 dakikada bir tarama yapacak.")
    while True:
        await asyncio.sleep(SCAN_INTERVAL_SECONDS)
        try:
            await asyncio.to_thread(fetch_live_data, True)
            anom_data = await asyncio.to_thread(get_live_anomalies)
            state_dirty = False

            for anom in anom_data.get("anomalies", []):
                if anom["alert_level"] in ("red", "orange"):
                    grid_key = anom["grid_key"]
                    last_alert = alerted_grids.get(grid_key)
                    now_naive = get_tr_naive_now()

                    if not last_alert or (now_naive - last_alert).total_seconds() > ALERT_COOLDOWN_SECONDS:
                        emoji = "🚨 KIRMIZI ALARM" if anom["alert_level"] == "red" else "⚠️ TURUNCU ALARM"
                        msg = f"{emoji}\n\n📍 <b>Bölge:</b> {anom['location']}\n"
                        msg += f"📊 <b>b-Değeri:</b> {anom['description']} (Zemin: {anom['baseline']})\n"
                        msg += (
                            f"🎯 <b>Güven:</b> "
                            f"{'Ölçülmüş Zemin' if anom['baseline_confidence'] == 'measured' else 'Varsayılan Zemin'}\n"
                        )
                        msg += f"📈 <b>Sarsıntı (Artçılar Hariç):</b> {anom['earthquake_count']}\n"
                        msg += f"🔥 <b>Max Büyüklük:</b> M{anom['max_magnitude']}\n\n"
                        msg += f"📝 <b>Not:</b> {anom['user_note']}"

                        ai_text = await asyncio.to_thread(generate_seismic_ai_commentary, anom)
                        if ai_text:
                            msg += f"\n\n🧠 <b>Gemini Sismotektonik Yorum:</b> {html.escape(ai_text)}"

                        if await asyncio.to_thread(send_telegram_alert, msg):
                            alerted_grids[grid_key] = now_naive
                            state_dirty = True

            if state_dirty:
                save_state()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"Arkaplan Tarama Hatası: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_baseline_memory()
    load_state()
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
    return {
        "status": "healthy",
        "service": "sismik-radar",
        "uptime_seconds": round(time.monotonic() - START_TIME_MONOTONIC, 1),
        "cached_earthquakes": len(cached_earthquakes),
        "baseline_grids": len(baseline_b_values),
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
    cutoff_time = get_tr_naive_now() - timedelta(hours=hours)
    filtered_eqs = [
        eq for eq in cached_earthquakes if datetime.strptime(eq["timestamp"], "%Y-%m-%d %H:%M:%S") >= cutoff_time
    ]
    return {"earthquakes": filtered_eqs}


@app.get("/api/anomalies")
def get_live_anomalies():
    if not cached_earthquakes:
        fetch_live_data()

    df = pd.DataFrame(cached_earthquakes)
    if df.empty or len(df) < 30:
        return {"count": 0, "anomalies": []}

    df["ParsedDate"] = pd.to_datetime(df["timestamp"])
    df = decluster_dataframe(df, "magnitude", "latitude", "longitude", "ParsedDate")

    if len(df) < 30:
        return {"count": 0, "anomalies": []}

    coords = np.radians(df[["latitude", "longitude"]].values)
    eps_rad = 35.0 / 6371.0
    db_scan = DBSCAN(eps=eps_rad, min_samples=8, algorithm="ball_tree", metric="haversine").fit(coords)
    df["cluster"] = db_scan.labels_
    clusters = df[df["cluster"] != -1]

    anomalies = []
    for cluster_id, group in clusters.groupby("cluster"):
        mags = group["magnitude"].values
        b_val, mc, sigma_b = calculate_mc_and_b(mags)

        if b_val is None:
            continue

        center_lat = group["latitude"].mean()
        center_lon = group["longitude"].mean()
        max_mag = np.max(mags)
        eq_count = len(group)

        lat_diff = (group["latitude"].max() - group["latitude"].min()) * 111
        lon_diff = (group["longitude"].max() - group["longitude"].min()) * 85
        radius_km = max(lat_diff, lon_diff) / 2 + 10
        radius_km = min(max(radius_km, 20), 80)

        grid_lat = np.floor(center_lat / 0.5) * 0.5
        grid_lon = np.floor(center_lon / 0.5) * 0.5
        grid_key = f"{grid_lat},{grid_lon}"

        baseline_exists = grid_key in baseline_b_values
        baseline = baseline_b_values.get(grid_key, 0.9)

        conservative_b = b_val + sigma_b
        deviation = (baseline - conservative_b) / baseline

        if deviation > 0.2:
            alert_level = "red"
            user_note = (
                f"KİLİTLENME (Grid: {grid_key}): Öncü sismik stres birikimi normalin %{deviation * 100:.1f} "
                f"üzerinde! (Güncel b: {b_val:.2f}, Normal b: {baseline:.2f})"
            )
        elif deviation > 0.1:
            alert_level = "orange"
            user_note = (
                f"ORTA GERİLİM (Grid: {grid_key}): Sismik stres birikimi var "
                f"(%{deviation * 100:.1f} sapma). (Güncel b: {b_val:.2f}, Normal b: {baseline:.2f})"
            )
        else:
            alert_level = "yellow"
            user_note = (
                f"RAHATLAMA (Grid: {grid_key}): Enerji olağan sismik ritminde boşalıyor. "
                f"(Güncel b: {b_val:.2f}, Normal b: {baseline:.2f})"
            )

        anomalies.append({
            "latitude": float(center_lat),
            "longitude": float(center_lon),
            "radius_km": float(radius_km),
            "alert_level": alert_level,
            "description": f"{b_val:.2f} ±{sigma_b:.2f}",
            "earthquake_count": int(eq_count),
            "max_magnitude": float(max_mag),
            "user_note": user_note,
            "location": str(group.iloc[0]["location"]) if "location" in group.columns else "Canlı Küme",
            "grid_key": grid_key,
            "baseline_confidence": "measured" if baseline_exists else "fallback",
            "baseline": float(baseline),
        })

    return {"count": len(anomalies), "anomalies": anomalies}


@app.get("/api/stats")
def get_stats():
    if not cached_earthquakes:
        fetch_live_data()

    df = pd.DataFrame(cached_earthquakes)
    if df.empty:
        return {
            "total_24h": 0,
            "total_24h_str": "0",
            "max_magnitude_24h": 0,
            "active_anomalies": 0,
            "last_update": last_update.isoformat(),
        }

    cutoff = get_tr_naive_now() - timedelta(hours=24)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df_24h = df[df["timestamp"] >= cutoff]

    total_24h = len(df_24h)
    max_mag = df_24h["magnitude"].max() if not df_24h.empty else 0
    anom_data = get_live_anomalies()

    return {
        "total_24h": total_24h,
        "total_24h_str": f"{total_24h:,}".replace(",", "."),
        "max_magnitude_24h": float(max_mag),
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
        mag_col = next((col for col in df.columns if any(x in col.lower().replace("ü", "u") for x in ("mag", "buyukluk", "magnitude"))), "Magnitude")
        loc_col = next((col for col in df.columns if any(x in col.lower() for x in ("loc", "yer", "konum"))), None)

        if date_col:
            df["ParsedDate"] = pd.to_datetime(df[date_col], errors="coerce")
        else:
            df["ParsedDate"] = pd.Timestamp.now()

        df = df.dropna(subset=[lat_col, lon_col, mag_col, "ParsedDate"])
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

        for window_id, window_df in df.groupby("TimeWindow"):
            if len(window_df) < 30:
                continue

            window_df = window_df.copy()
            coords = np.radians(window_df[[lat_col, lon_col]].values)
            db_scan = DBSCAN(eps=eps_rad, min_samples=8, algorithm="ball_tree", metric="haversine").fit(coords)
            window_df["cluster"] = db_scan.labels_
            clusters = window_df[window_df["cluster"] != -1]

            for cluster_id, group in clusters.groupby("cluster"):
                mags = group[mag_col].values
                b_val, mc, sigma_b = calculate_mc_and_b(mags)

                if b_val is None:
                    continue

                center_lat = group[lat_col].mean()
                center_lon = group[lon_col].mean()
                max_mag = np.max(mags)
                eq_count = len(group)

                lat_diff = (group[lat_col].max() - group[lat_col].min()) * 111
                lon_diff = (group[lon_col].max() - group[lon_col].min()) * 85
                radius_km = max(lat_diff, lon_diff) / 2 + 10
                radius_km = min(max(radius_km, 20), 80)

                g_lat = np.floor(center_lat / 0.5) * 0.5
                g_lon = np.floor(center_lon / 0.5) * 0.5
                g_key = f"{g_lat},{g_lon}"

                baseline_exists = g_key in baseline_b_values
                b_baseline = baseline_b_values.get(g_key, 0.9)

                conservative_b = b_val + sigma_b
                dev = (b_baseline - conservative_b) / b_baseline

                if dev > 0.2:
                    alert_level = "red"
                    user_note = f"KİLİTLENME (Grid: {g_key}): Tarihsel analizde yüksek stres birikimi! (b={b_val:.2f}, Baseline: {b_baseline:.2f})"
                elif dev > 0.1:
                    alert_level = "orange"
                    user_note = f"ORTA GERİLİM (Grid: {g_key}): Geçmişte bu dönemde gerilim artmış. (b={b_val:.2f}, Baseline: {b_baseline:.2f})"
                else:
                    alert_level = "yellow"
                    user_note = f"RAHATLAMA (Grid: {g_key}): Enerji çıkışı bölge normalinde seyretmiş. (b={b_val:.2f}, Baseline: {b_baseline:.2f})"

                loc_name = "Tarihsel Küme"
                if loc_col:
                    loc_name = str(group.iloc[0][loc_col])

                anomalies.append({
                    "latitude": float(center_lat),
                    "longitude": float(center_lon),
                    "radius_km": float(radius_km),
                    "alert_level": alert_level,
                    "description": f"{b_val:.2f} ±{sigma_b:.2f}",
                    "earthquake_count": int(eq_count),
                    "max_magnitude": float(max_mag),
                    "user_note": user_note,
                    "location": loc_name,
                    "baseline_confidence": "measured" if baseline_exists else "fallback",
                    "baseline": float(b_baseline),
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
