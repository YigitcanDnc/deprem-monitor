# -*- coding: utf-8 -*-
"""
Sismik Radar - Faz 0 Tek Yetkili AFAD SQLite Katalog Katmanı
- Tek katalog kaynağı: AFAD (arşiv CSV + AFAD apiv2 72 saatlik revizyon upsert)
- Türkiye sismotektonik poligon maskesi + derinlik filtresi (depth <= 40.0 km)
- Yapay sarsıntı / patlatma etiketi ve 12 saatlik uyarı soğuma durumu
"""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
import re
import sqlite3
from typing import Iterable, Iterator, Optional

import numpy as np
import pandas as pd
import requests

TR_TZ = timezone(timedelta(hours=3))
UTC_TZ = timezone.utc

AFAD_API_URL = "https://deprem.afad.gov.tr/apiv2/event/filter"
DEFAULT_DB_PATH = os.path.join(os.getenv("DATA_DIR", "data"), "sismik_radar.db")
MAX_SHALLOW_DEPTH_KM = 40.0

# Anakara Türkiye, Marmara ve yakın kıyı Ege/Akdeniz sismik zonlarını kapsayan poligon;
# Yunanistan anakarası, Girit/derin Helenik Yayı, Kıbrıs, kuzey Suriye/Irak ve Gürcistan/Ermenistan dışlanır.
TURKEY_POLYGON: tuple[tuple[float, float], ...] = (
    (42.08, 26.35),  # Edirne / Kapıkule kuzeyi
    (42.20, 28.00),  # İğneada / Batı Karadeniz
    (41.60, 32.30),  # Bartın / Amasra açıkları
    (42.25, 35.15),  # Sinop açıkları
    (41.55, 41.55),  # Hopa / Artvin kıyısı
    (41.60, 42.85),  # Posof KD ucu
    (41.35, 43.45),  # Çıldır / Ardahan sınırı
    (40.15, 43.75),  # Kars sınırı
    (39.75, 44.82),  # Iğdır / Aralık doğu ucu
    (38.10, 44.45),  # Van / Başkale sınırı
    (37.10, 44.75),  # Hakkari / Şemdinli GD ucu
    (37.15, 42.55),  # Şırnak / Cizre
    (37.05, 41.20),  # Mardin / Nusaybin
    (36.70, 38.95),  # Şanlıurfa / Akçakale
    (36.65, 37.10),  # Kilis sınırı
    (35.80, 36.25),  # Hatay / Yayladağı güney ucu
    (35.85, 35.80),  # Samandağ açıkları
    (36.05, 32.80),  # Anamur / Mersin kıyısı (Kıbrıs <= 35.7°N dışlanır)
    (36.15, 30.30),  # Finike / Kumluca körfezi
    (36.15, 29.55),  # Kaş / Kekova kıyısı
    (36.45, 28.85),  # Fethiye / Marmaris yakın açıkları
    (36.60, 27.25),  # Datça / Bodrum açıkları
    (37.75, 26.75),  # Kuşadası / Sisam kanalı
    (38.55, 26.15),  # Çeşme / Karaburun açıkları
    (40.15, 25.60),  # Gökçeada / Kuzey Ege
    (40.70, 26.05),  # Enez / Meriç ağzı
)

_QUARRY_PATTERNS = re.compile(
    r"(patlatma|quarry|blast|yapay\s+sars|tas\s+ocag|taş\s+ocağ|maden\s+ocag)",
    re.IGNORECASE,
)


def get_db_path(db_path: Optional[str] = None) -> str:
    return db_path or os.getenv("SISMIK_DB_PATH", "").strip() or os.path.join(
        os.getenv("DATA_DIR", "data"), "sismik_radar.db"
    )


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = get_db_path(db_path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    return conn


@contextmanager
def open_connection(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> str:
    path = get_db_path(db_path)
    with open_connection(path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS earthquakes (
                    event_id TEXT PRIMARY KEY,
                    event_time_utc TEXT NOT NULL,
                    event_time_tr TEXT NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    depth REAL NOT NULL,
                    magnitude REAL NOT NULL,
                    mag_type TEXT,
                    rms REAL,
                    location TEXT NOT NULL,
                    country TEXT,
                    source TEXT NOT NULL DEFAULT 'AFAD',
                    in_turkey_polygon INTEGER NOT NULL,
                    is_shallow INTEGER NOT NULL,
                    is_quarry_like INTEGER NOT NULL DEFAULT 0,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_eq_time_utc
                    ON earthquakes (event_time_utc);
                CREATE INDEX IF NOT EXISTS idx_eq_filter
                    ON earthquakes (in_turkey_polygon, is_shallow, is_quarry_like, event_time_utc);
                CREATE INDEX IF NOT EXISTS idx_eq_geo
                    ON earthquakes (latitude, longitude);

                CREATE TABLE IF NOT EXISTS alert_state (
                    grid_key TEXT PRIMARY KEY,
                    last_alert_utc TEXT NOT NULL,
                    last_alert_level TEXT,
                    last_event_count INTEGER
                );

                CREATE TABLE IF NOT EXISTS node_persistence (
                    node_key TEXT PRIMARY KEY,
                    alert_level TEXT NOT NULL,
                    first_triggered_utc TEXT NOT NULL,
                    last_seen_utc TEXT NOT NULL,
                    trigger_event_ids TEXT NOT NULL,
                    new_events_count INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS event_autopsies (
                    event_id TEXT PRIMARY KEY,
                    event_time_utc TEXT NOT NULL,
                    event_time_tr TEXT NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    depth REAL NOT NULL,
                    magnitude REAL NOT NULL,
                    location TEXT NOT NULL,
                    nearest_node_key TEXT,
                    dominant_mechanism TEXT NOT NULL,
                    missed_alert_reason TEXT NOT NULL,
                    pre_alert_level TEXT,
                    b_live_60 REAL,
                    b_live_30 REAL,
                    b_baseline REAL,
                    b_prior REAL,
                    mc_fixed REAL,
                    z_local REAL,
                    z_national REAL,
                    b_positive REAL,
                    etas_log_ratio REAL,
                    sta_lta_30_180 REAL,
                    benioff_ratio_30_180 REAL,
                    iet_quiescence_ratio REAL,
                    iet_cv REAL,
                    mag_q90_excess REAL,
                    depth_shift_km REAL,
                    foreshock_count_24h INTEGER NOT NULL DEFAULT 0,
                    foreshock_count_7d INTEGER NOT NULL DEFAULT 0,
                    max_foreshock_mag_7d REAL NOT NULL DEFAULT 0.0,
                    is_aftershock_cascade INTEGER NOT NULL DEFAULT 0,
                    parent_event_id TEXT,
                    parent_magnitude REAL,
                    composite_precursor_score REAL NOT NULL DEFAULT 0.0,
                    metrics_json TEXT NOT NULL,
                    ai_autopsy_text TEXT,
                    telegram_notified INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_autopsy_time_utc
                    ON event_autopsies (event_time_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_autopsy_mag
                    ON event_autopsies (magnitude DESC);

                CREATE TABLE IF NOT EXISTS learned_signal_weights (
                    signal_key TEXT PRIMARY KEY,
                    label_tr TEXT NOT NULL,
                    threshold_desc TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    total_mainshocks INTEGER NOT NULL DEFAULT 0,
                    hit_rate REAL NOT NULL DEFAULT 0.0,
                    bg_rate REAL NOT NULL DEFAULT 0.0,
                    lift REAL NOT NULL DEFAULT 1.0,
                    molchan_skill REAL NOT NULL DEFAULT 0.0,
                    learned_weight REAL NOT NULL DEFAULT 0.0,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS adaptive_baselines (
                    node_key TEXT PRIMARY KEY,
                    b_static REAL NOT NULL,
                    b_rolling_400d REAL NOT NULL,
                    b_adaptive REAL NOT NULL,
                    mc_rolling REAL,
                    n_400d INTEGER NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bot_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS learned_signal_weights_history (
                    run_id TEXT NOT NULL,
                    signal_key TEXT NOT NULL,
                    learned_weight REAL NOT NULL,
                    lift REAL NOT NULL,
                    hit_count INTEGER NOT NULL,
                    total_mainshocks INTEGER NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    PRIMARY KEY (run_id, signal_key)
                );

                CREATE TABLE IF NOT EXISTS adaptive_baselines_history (
                    run_id TEXT NOT NULL,
                    node_key TEXT NOT NULL,
                    b_static REAL NOT NULL,
                    b_adaptive REAL NOT NULL,
                    n_400d INTEGER NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    PRIMARY KEY (run_id, node_key)
                );
                """
            )
    return path


def point_in_turkey_polygon(lat: float, lon: float) -> bool:
    """Ray-casting algoritmasıyla noktanın Türkiye sismotektonik poligonu içinde olup olmadığını döndürür."""
    inside = False
    n = len(TURKEY_POLYGON)
    j = n - 1
    for i in range(n):
        yi, xi = TURKEY_POLYGON[i]
        yj, xj = TURKEY_POLYGON[j]
        if ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) + 1e-15) + xi
        ):
            inside = not inside
        j = i
    return inside


def is_quarry_event(
    location: str,
    mag_type: Optional[str] = None,
    event_type: Optional[str] = None,
) -> bool:
    mt = (mag_type or "").strip().upper()
    if mt in ("QB", "EX", "EP"):
        return True
    combined = f"{location or ''} {event_type or ''}"
    return bool(_QUARRY_PATTERNS.search(combined))


def _parse_utc_datetime(raw: str) -> Optional[datetime]:
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        iso_str = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is not None:
            dt = dt.astimezone(UTC_TZ).replace(tzinfo=None)
        return dt
    except ValueError:
        pass
    for fmt in ("%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y.%m.%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _normalize_row(
    event_id: str,
    dt_utc: datetime,
    lat: float,
    lon: float,
    depth: float,
    mag: float,
    mag_type: Optional[str],
    rms: Optional[float],
    location: str,
    country: Optional[str],
    updated_at_utc: str,
    event_type: Optional[str] = None,
) -> Optional[tuple]:
    if not event_id or dt_utc is None:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None

    mag_rounded = round(float(mag), 1)
    depth_val = float(depth)
    utc_str = dt_utc.strftime("%Y-%m-%dT%H:%M:%S")
    tr_str = (dt_utc.replace(tzinfo=UTC_TZ).astimezone(TR_TZ)).strftime("%Y-%m-%d %H:%M:%S")
    in_poly = 1 if point_in_turkey_polygon(lat, lon) else 0
    shallow = 1 if depth_val <= MAX_SHALLOW_DEPTH_KM else 0
    quarry = 1 if is_quarry_event(location, mag_type, event_type) else 0

    return (
        str(event_id).strip(),
        utc_str,
        tr_str,
        float(lat),
        float(lon),
        depth_val,
        mag_rounded,
        (mag_type or "").strip() or None,
        float(rms) if rms is not None else None,
        (location or "Bilinmeyen Konum").strip(),
        (country or "").strip() or None,
        "AFAD",
        in_poly,
        shallow,
        quarry,
        updated_at_utc,
    )


_UPSERT_SQL = """
INSERT INTO earthquakes (
    event_id, event_time_utc, event_time_tr, latitude, longitude, depth,
    magnitude, mag_type, rms, location, country, source,
    in_turkey_polygon, is_shallow, is_quarry_like, updated_at_utc
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(event_id) DO UPDATE SET
    event_time_utc = excluded.event_time_utc,
    event_time_tr = excluded.event_time_tr,
    latitude = excluded.latitude,
    longitude = excluded.longitude,
    depth = excluded.depth,
    magnitude = excluded.magnitude,
    mag_type = excluded.mag_type,
    rms = excluded.rms,
    location = excluded.location,
    country = excluded.country,
    source = excluded.source,
    in_turkey_polygon = excluded.in_turkey_polygon,
    is_shallow = excluded.is_shallow,
    is_quarry_like = excluded.is_quarry_like,
    updated_at_utc = excluded.updated_at_utc;
"""


def upsert_events(conn: sqlite3.Connection, events: Iterable[dict | tuple]) -> int:
    """Ham sözlük veya normalize tuple listesini SQLite içine upsert eder."""
    now_utc_str = datetime.now(UTC_TZ).strftime("%Y-%m-%dT%H:%M:%S")
    rows: list[tuple] = []
    for ev in events:
        if isinstance(ev, tuple):
            rows.append(ev)
            continue
        dt_utc = ev.get("dt_utc") or _parse_utc_datetime(str(ev.get("date") or ev.get("event_time_utc") or ""))
        if not dt_utc:
            continue
        try:
            lat = float(ev["latitude"])
            lon = float(ev["longitude"])
            depth = float(ev.get("depth") or 0.0)
            mag = float(ev["magnitude"])
            rms_raw = ev.get("rms")
            rms_val = float(rms_raw) if rms_raw not in (None, "", "-") else None
        except (KeyError, TypeError, ValueError):
            continue

        row = _normalize_row(
            event_id=str(ev.get("eventID") or ev.get("event_id") or "").strip(),
            dt_utc=dt_utc,
            lat=lat,
            lon=lon,
            depth=depth,
            mag=mag,
            mag_type=ev.get("type") or ev.get("mag_type"),
            rms=rms_val,
            location=str(ev.get("location") or "Bilinmeyen Konum"),
            country=ev.get("country"),
            updated_at_utc=now_utc_str,
            event_type=ev.get("eventType"),
        )
        if row:
            rows.append(row)

    if not rows:
        return 0
    with conn:
        conn.executemany(_UPSERT_SQL, rows)
    return len(rows)


def fetch_afad_events(
    start_utc: datetime,
    end_utc: datetime,
    timeout: int = 25,
) -> list[dict]:
    """
    AFAD apiv2/event/filter servisinden olayları çeker.
    Not: AFAD apiv2 sunucu tarafında güncel ~1000 olaylık kayan havuz tuttuğu için
    daha eski sorgular boş döner; aktif pencere içindeki yoğun dönemlerde otomatik bölünür.
    """
    if start_utc.tzinfo is not None:
        start_utc = start_utc.astimezone(UTC_TZ).replace(tzinfo=None)
    if end_utc.tzinfo is not None:
        end_utc = end_utc.astimezone(UTC_TZ).replace(tzinfo=None)

    headers = {"User-Agent": "Mozilla/5.0"}
    by_id: dict[str, dict] = {}

    def _fetch_span(s_dt: datetime, e_dt: datetime, depth: int = 0) -> None:
        params = {
            "start": s_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "end": e_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "minlat": 35.0,
            "maxlat": 43.0,
            "minlon": 25.0,
            "maxlon": 45.0,
            "format": "json",
            "orderby": "timedesc",
            "limit": 1000,
        }
        resp = requests.get(AFAD_API_URL, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict):
            payload = payload.get("data", payload.get("result", []))
        if not isinstance(payload, list):
            return

        span_hours = (e_dt - s_dt).total_seconds() / 3600.0
        if len(payload) >= 950:
            if span_hours > 0.5 and depth < 10:
                mid = s_dt + (e_dt - s_dt) / 2
                _fetch_span(s_dt, mid, depth + 1)
                _fetch_span(mid, e_dt, depth + 1)
                return
            print(
                f"AFAD havuz sınırı: {s_dt.strftime('%Y-%m-%d %H:%M:%S')} - "
                f"{e_dt.strftime('%Y-%m-%d %H:%M:%S')} aralığında olası eksik olay (n={len(payload)})"
            )

        for ev in payload:
            ev_id = str(ev.get("eventID") or ev.get("id") or "").strip()
            if ev_id:
                by_id[ev_id] = ev

    _fetch_span(start_utc, end_utc, 0)
    return list(by_id.values())


def seed_from_afad_csv(
    conn: sqlite3.Connection,
    csv_path: str,
    chunk_size: int = 20000,
) -> int:
    """AFAD katalog CSV dosyasını parça parça okuyup SQLite içine upsert eder."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"AFAD CSV dosyası bulunamadı: {csv_path}")

    encoding = "utf-8-sig"
    for enc in ("utf-8-sig", "utf-8", "iso-8859-9", "cp1254"):
        try:
            with open(csv_path, "r", encoding=enc) as f:
                f.read(4096)
            encoding = enc
            break
        except UnicodeDecodeError:
            continue

    now_utc_str = datetime.now(UTC_TZ).strftime("%Y-%m-%dT%H:%M:%S")
    total_written = 0

    for chunk in pd.read_csv(csv_path, encoding=encoding, chunksize=chunk_size):
        col_map = {c.lower().strip(): c for c in chunk.columns}
        date_col = next((c for k, c in col_map.items() if k in ("date", "tarih", "eventdate") or "date" in k or "tarih" in k), None)
        lat_col = next((c for k, c in col_map.items() if "lat" in k or "enlem" in k), None)
        lon_col = next((c for k, c in col_map.items() if "lon" in k or "boylam" in k), None)
        depth_col = next((c for k, c in col_map.items() if "depth" in k or "derinlik" in k), None)
        mag_col = next((c for k, c in col_map.items() if "mag" in k or "buyukluk" in k or "büyüklük" in k), None)
        id_col = next((c for k, c in col_map.items() if k in ("eventid", "id", "deprem id") or "eventid" in k), None)
        loc_col = next((c for k, c in col_map.items() if "loc" in k or "yer" in k or "konum" in k), None)
        type_col = next((c for k, c in col_map.items() if k in ("type", "tip", "magtype")), None)
        rms_col = next((c for k, c in col_map.items() if k == "rms"), None)

        if not all([date_col, lat_col, lon_col, depth_col, mag_col, id_col]):
            raise ValueError(f"Beklenen AFAD CSV sütunları bulunamadı: {list(chunk.columns)}")

        parsed_dt = pd.to_datetime(chunk[date_col], format="%d/%m/%Y %H:%M:%S", errors="coerce")
        if parsed_dt.isna().mean() > 0.2:
            parsed_dt = pd.to_datetime(chunk[date_col], dayfirst=True, errors="coerce")
        if getattr(parsed_dt.dt, "tz", None) is not None:
            parsed_dt = parsed_dt.dt.tz_convert(UTC_TZ).dt.tz_localize(None)

        lat_s = pd.to_numeric(chunk[lat_col], errors="coerce")
        lon_s = pd.to_numeric(chunk[lon_col], errors="coerce")
        dep_s = pd.to_numeric(chunk[depth_col], errors="coerce")
        mag_s = pd.to_numeric(chunk[mag_col], errors="coerce")
        rms_s = pd.to_numeric(chunk[rms_col], errors="coerce") if rms_col else pd.Series([np.nan] * len(chunk))

        valid_mask = parsed_dt.notna() & lat_s.notna() & lon_s.notna() & dep_s.notna() & mag_s.notna() & chunk[id_col].notna()
        if not valid_mask.any():
            continue

        batch: list[tuple] = []
        idx_list = chunk.index[valid_mask]
        loc_vals = chunk.loc[idx_list, loc_col].fillna("Bilinmeyen Konum").astype(str).tolist() if loc_col else ["Bilinmeyen Konum"] * len(idx_list)
        type_vals = chunk.loc[idx_list, type_col].fillna("").astype(str).tolist() if type_col else [""] * len(idx_list)
        id_vals = chunk.loc[idx_list, id_col].tolist()
        dt_vals = parsed_dt.loc[idx_list].tolist()
        lat_vals = lat_s.loc[idx_list].tolist()
        lon_vals = lon_s.loc[idx_list].tolist()
        dep_vals = dep_s.loc[idx_list].tolist()
        mag_vals = mag_s.loc[idx_list].tolist()
        rms_vals = rms_s.loc[idx_list].tolist()

        for ev_id, dt_val, lat_v, lon_v, dep_v, mag_v, rms_v, loc_v, typ_v in zip(
            id_vals, dt_vals, lat_vals, lon_vals, dep_vals, mag_vals, rms_vals, loc_vals, type_vals
        ):
            ev_id_str = str(int(ev_id)) if isinstance(ev_id, (int, float)) and not pd.isna(ev_id) else str(ev_id).strip()
            rms_clean = None if pd.isna(rms_v) else float(rms_v)
            row = _normalize_row(
                event_id=ev_id_str,
                dt_utc=dt_val.to_pydatetime(),
                lat=float(lat_v),
                lon=float(lon_v),
                depth=float(dep_v),
                mag=float(mag_v),
                mag_type=typ_v or None,
                rms=rms_clean,
                location=loc_v,
                country="Türkiye" if point_in_turkey_polygon(float(lat_v), float(lon_v)) else None,
                updated_at_utc=now_utc_str,
            )
            if row:
                batch.append(row)

        if batch:
            with conn:
                conn.executemany(_UPSERT_SQL, batch)
            total_written += len(batch)

    return total_written


def backfill_afad_recent(conn: sqlite3.Connection, days: int = 10) -> int:
    """Mevcut canlı AFAD apiv2 kayan havuzunu çekip SQLite'a upsert eder."""
    now_utc = datetime.now(UTC_TZ).replace(tzinfo=None)
    end_utc = now_utc + timedelta(minutes=5)
    start_utc = now_utc - timedelta(days=max(days, 1))
    events = fetch_afad_events(start_utc, end_utc)
    return upsert_events(conn, events)


def sync_afad_live(conn: sqlite3.Connection, lookback_hours: int = 72) -> int:
    """Son 72 saatlik AFAD verilerini çekip olay ID bazlı upsert eder (revizyonlar güncellenir)."""
    now_utc = datetime.now(UTC_TZ).replace(tzinfo=None)
    end_utc = now_utc + timedelta(minutes=5)
    start_utc = now_utc - timedelta(hours=max(lookback_hours, 1))
    events = fetch_afad_events(start_utc, end_utc)
    return upsert_events(conn, events)


def get_recent_earthquakes(conn: sqlite3.Connection, hours: int = 48) -> list[dict]:
    cutoff_utc = (datetime.now(UTC_TZ) - timedelta(hours=max(hours, 1))).strftime("%Y-%m-%dT%H:%M:%S")
    cur = conn.execute(
        """
        SELECT event_id, source, latitude, longitude, magnitude, mag_type,
               depth, location, event_time_tr, event_time_utc,
               in_turkey_polygon, is_shallow, is_quarry_like
        FROM earthquakes
        WHERE event_time_utc >= ?
        ORDER BY event_time_utc DESC
        """,
        (cutoff_utc,),
    )
    return [
        {
            "event_id": r["event_id"],
            "source": r["source"],
            "latitude": float(r["latitude"]),
            "longitude": float(r["longitude"]),
            "magnitude": float(r["magnitude"]),
            "mag_type": r["mag_type"],
            "depth": float(r["depth"]),
            "location": r["location"],
            "timestamp": r["event_time_tr"],
            "timestamp_utc": r["event_time_utc"],
            "in_turkey_polygon": bool(r["in_turkey_polygon"]),
            "is_shallow": bool(r["is_shallow"]),
            "is_quarry_like": bool(r["is_quarry_like"]),
        }
        for r in cur.fetchall()
    ]


def get_analysis_dataframe(
    conn: sqlite3.Connection,
    days: int = 400,
    polygon_only: bool = True,
    shallow_only: bool = True,
) -> pd.DataFrame:
    cutoff_utc = (datetime.now(UTC_TZ) - timedelta(days=max(days, 1))).strftime("%Y-%m-%dT%H:%M:%S")
    clauses = ["event_time_utc >= ?", "is_quarry_like = 0"]
    if polygon_only:
        clauses.append("in_turkey_polygon = 1")
    if shallow_only:
        clauses.append("is_shallow = 1")

    sql = f"""
        SELECT event_id, latitude, longitude, depth, magnitude, location,
               event_time_tr AS timestamp, event_time_utc
        FROM earthquakes
        WHERE {' AND '.join(clauses)}
        ORDER BY event_time_utc ASC
    """
    return pd.read_sql_query(sql, conn, params=(cutoff_utc,))


def get_db_stats(conn: sqlite3.Connection) -> dict:
    cutoff_400d = (datetime.now(UTC_TZ) - timedelta(days=400)).strftime("%Y-%m-%dT%H:%M:%S")
    cutoff_24h = (datetime.now(UTC_TZ) - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S")

    row = conn.execute(
        "SELECT COUNT(*) AS cnt, MIN(event_time_utc) AS min_t, MAX(event_time_utc) AS max_t FROM earthquakes"
    ).fetchone()
    row_400 = conn.execute(
        "SELECT COUNT(*) AS total_400, "
        "SUM(CASE WHEN in_turkey_polygon = 1 AND is_shallow = 1 AND is_quarry_like = 0 THEN 1 ELSE 0 END) AS filt_400 "
        "FROM earthquakes WHERE event_time_utc >= ?",
        (cutoff_400d,),
    ).fetchone()
    row_24 = conn.execute(
        "SELECT COUNT(*) AS total_24h, MAX(magnitude) AS max_mag_24h "
        "FROM earthquakes WHERE event_time_utc >= ?",
        (cutoff_24h,),
    ).fetchone()

    return {
        "total_events": int(row["cnt"] or 0),
        "min_time_utc": row["min_t"],
        "max_time_utc": row["max_t"],
        "events_400d": int(row_400["total_400"] or 0),
        "events_filtered_400d": int(row_400["filt_400"] or 0),
        "events_24h": int(row_24["total_24h"] or 0),
        "max_magnitude_24h": float(row_24["max_mag_24h"] or 0.0),
    }


def load_alert_cooldowns(conn: sqlite3.Connection, cooldown_seconds: int) -> dict[str, datetime]:
    cutoff = datetime.now(UTC_TZ).replace(tzinfo=None) - timedelta(seconds=cooldown_seconds)
    out: dict[str, datetime] = {}
    for r in conn.execute("SELECT grid_key, last_alert_utc FROM alert_state").fetchall():
        dt_utc = _parse_utc_datetime(r["last_alert_utc"])
        if dt_utc and dt_utc >= cutoff:
            out[r["grid_key"]] = dt_utc
    return out


def record_alert_sent(
    conn: sqlite3.Connection,
    grid_key: str,
    alert_level: str,
    event_count: int,
    sent_at_utc: Optional[datetime] = None,
) -> None:
    ts = (sent_at_utc or datetime.now(UTC_TZ).replace(tzinfo=None)).strftime("%Y-%m-%dT%H:%M:%S")
    with conn:
        conn.execute(
            """
            INSERT INTO alert_state (grid_key, last_alert_utc, last_alert_level, last_event_count)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(grid_key) DO UPDATE SET
                last_alert_utc = excluded.last_alert_utc,
                last_alert_level = excluded.last_alert_level,
                last_event_count = excluded.last_event_count;
            """,
            (grid_key, ts, alert_level, int(event_count)),
        )


def delete_alert_state(conn: sqlite3.Connection, grid_key: str) -> None:
    """Gönderimi başarısız olan düğümün soğuma kaydını geri alır."""
    with conn:
        conn.execute("DELETE FROM alert_state WHERE grid_key = ?", (grid_key,))


def get_bot_state(conn: sqlite3.Connection, key: str) -> Optional[str]:
    row = conn.execute("SELECT value FROM bot_state WHERE key = ?", (str(key),)).fetchone()
    return str(row["value"]) if row is not None else None


def set_bot_state(conn: sqlite3.Connection, key: str, value: str) -> None:
    ts = datetime.now(UTC_TZ).strftime("%Y-%m-%dT%H:%M:%S")
    with conn:
        conn.execute(
            """
            INSERT INTO bot_state (key, value, updated_at_utc)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at_utc = excluded.updated_at_utc;
            """,
            (str(key), str(value), ts),
        )


def update_node_persistence(
    conn: sqlite3.Connection,
    node_key: str,
    alert_level: str,
    recent_event_ids: list[str],
    min_new_events: int = 25,
    min_hours: float = 48.0,
    now_utc: Optional[datetime] = None,
) -> tuple[bool, int, float]:
    """
    Faz 1 kalıcılık filtresi: aynı düğümdeki alarmın tek pencere tekrarından ayırt edilmesi
    için ilk tetiklemeden sonra en az min_new_events yeni olay veya min_hours saat kalıcılık arar.
    """
    if alert_level not in ("orange", "red"):
        with conn:
            conn.execute("DELETE FROM node_persistence WHERE node_key = ?", (node_key,))
        return False, 0, 0.0

    now_dt = now_utc or datetime.now(UTC_TZ).replace(tzinfo=None)
    now_str = now_dt.strftime("%Y-%m-%dT%H:%M:%S")
    row = conn.execute(
        "SELECT alert_level, first_triggered_utc, trigger_event_ids FROM node_persistence WHERE node_key = ?",
        (node_key,),
    ).fetchone()

    if row is None:
        with conn:
            conn.execute(
                """
                INSERT INTO node_persistence (
                    node_key, alert_level, first_triggered_utc, last_seen_utc, trigger_event_ids, new_events_count
                ) VALUES (?, ?, ?, ?, ?, 0);
                """,
                (node_key, alert_level, now_str, now_str, json.dumps(list(recent_event_ids))),
            )
        return False, 0, 0.0

    first_dt = _parse_utc_datetime(row["first_triggered_utc"]) or now_dt
    try:
        seen_ids = set(json.loads(row["trigger_event_ids"] or "[]"))
    except Exception:
        seen_ids = set()

    new_events = len(set(recent_event_ids) - seen_ids)
    hours_elapsed = max(0.0, (now_dt - first_dt).total_seconds() / 3600.0)
    is_confirmed = (new_events >= min_new_events) or (hours_elapsed >= min_hours)

    with conn:
        conn.execute(
            """
            UPDATE node_persistence
            SET alert_level = ?, last_seen_utc = ?, new_events_count = ?
            WHERE node_key = ?;
            """,
            (alert_level, now_str, int(new_events), node_key),
        )
    return bool(is_confirmed), int(new_events), round(hours_elapsed, 1)


def prune_stale_node_persistence(conn: sqlite3.Connection, active_alert_keys: set[str]) -> None:
    """Artık turuncu/kırmızı olmayan düğümlerin kalıcılık kaydını temizler."""
    rows = conn.execute("SELECT node_key FROM node_persistence").fetchall()
    stale = [(r["node_key"],) for r in rows if r["node_key"] not in active_alert_keys]
    if stale:
        with conn:
            conn.executemany("DELETE FROM node_persistence WHERE node_key = ?", stale)


def get_candidate_events_for_autopsy(
    conn: sqlite3.Connection,
    min_mag: float = 4.5,
    lookback_days: int = 365,
) -> list[dict]:
    """Henüz deprem-öncesi otopsisi çıkarılmamış M>=min_mag sığ olmayan/katalog içi olayları döndürür."""
    cutoff_utc = (datetime.now(UTC_TZ) - timedelta(days=max(int(lookback_days), 1))).strftime(
        "%Y-%m-%dT%H:%M:%S"
    )
    cur = conn.execute(
        """
        SELECT event_id, event_time_utc, event_time_tr, latitude, longitude, depth, magnitude, location
        FROM earthquakes
        WHERE event_time_utc >= ?
          AND magnitude >= ? - 1e-9
          AND in_turkey_polygon = 1
          AND is_shallow = 1
          AND is_quarry_like = 0
          AND event_id NOT IN (SELECT event_id FROM event_autopsies)
        ORDER BY event_time_utc ASC
        """,
        (cutoff_utc, float(min_mag)),
    )
    return [
        {
            "event_id": str(r["event_id"]),
            "event_time_utc": str(r["event_time_utc"]),
            "event_time_tr": str(r["event_time_tr"]),
            "latitude": float(r["latitude"]),
            "longitude": float(r["longitude"]),
            "depth": float(r["depth"]),
            "magnitude": float(r["magnitude"]),
            "location": str(r["location"]),
        }
        for r in cur.fetchall()
    ]


_UPSERT_AUTOPSY_SQL = """
INSERT INTO event_autopsies (
    event_id, event_time_utc, event_time_tr, latitude, longitude, depth, magnitude, location,
    nearest_node_key, dominant_mechanism, missed_alert_reason, pre_alert_level,
    b_live_60, b_live_30, b_baseline, b_prior, mc_fixed, z_local, z_national, b_positive,
    etas_log_ratio, sta_lta_30_180, benioff_ratio_30_180, iet_quiescence_ratio, iet_cv,
    mag_q90_excess, depth_shift_km, foreshock_count_24h, foreshock_count_7d, max_foreshock_mag_7d,
    is_aftershock_cascade, parent_event_id, parent_magnitude, composite_precursor_score,
    metrics_json, ai_autopsy_text, telegram_notified, created_at_utc
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(event_id) DO UPDATE SET
    event_time_utc = excluded.event_time_utc,
    event_time_tr = excluded.event_time_tr,
    latitude = excluded.latitude,
    longitude = excluded.longitude,
    depth = excluded.depth,
    magnitude = excluded.magnitude,
    location = excluded.location,
    nearest_node_key = excluded.nearest_node_key,
    dominant_mechanism = excluded.dominant_mechanism,
    missed_alert_reason = excluded.missed_alert_reason,
    pre_alert_level = excluded.pre_alert_level,
    b_live_60 = excluded.b_live_60,
    b_live_30 = excluded.b_live_30,
    b_baseline = excluded.b_baseline,
    b_prior = excluded.b_prior,
    mc_fixed = excluded.mc_fixed,
    z_local = excluded.z_local,
    z_national = excluded.z_national,
    b_positive = excluded.b_positive,
    etas_log_ratio = excluded.etas_log_ratio,
    sta_lta_30_180 = excluded.sta_lta_30_180,
    benioff_ratio_30_180 = excluded.benioff_ratio_30_180,
    iet_quiescence_ratio = excluded.iet_quiescence_ratio,
    iet_cv = excluded.iet_cv,
    mag_q90_excess = excluded.mag_q90_excess,
    depth_shift_km = excluded.depth_shift_km,
    foreshock_count_24h = excluded.foreshock_count_24h,
    foreshock_count_7d = excluded.foreshock_count_7d,
    max_foreshock_mag_7d = excluded.max_foreshock_mag_7d,
    is_aftershock_cascade = excluded.is_aftershock_cascade,
    parent_event_id = excluded.parent_event_id,
    parent_magnitude = excluded.parent_magnitude,
    composite_precursor_score = excluded.composite_precursor_score,
    metrics_json = excluded.metrics_json,
    ai_autopsy_text = COALESCE(excluded.ai_autopsy_text, event_autopsies.ai_autopsy_text),
    telegram_notified = MAX(event_autopsies.telegram_notified, excluded.telegram_notified);
"""


def upsert_event_autopsy(conn: sqlite3.Connection, record: dict) -> None:
    """Tek bir deprem-öncesi otopsi kaydını SQLite içine upsert eder."""
    metrics_raw = record.get("metrics_json")
    if isinstance(metrics_raw, str):
        metrics_json_str = metrics_raw
    else:
        metrics_json_str = json.dumps(record.get("metrics") or {}, ensure_ascii=False)

    created_utc = str(
        record.get("created_at_utc") or datetime.now(UTC_TZ).strftime("%Y-%m-%dT%H:%M:%S")
    )
    params = (
        str(record["event_id"]),
        str(record["event_time_utc"]),
        str(record["event_time_tr"]),
        float(record["latitude"]),
        float(record["longitude"]),
        float(record["depth"]),
        float(record["magnitude"]),
        str(record["location"]),
        record.get("nearest_node_key"),
        str(record["dominant_mechanism"]),
        str(record["missed_alert_reason"]),
        record.get("pre_alert_level"),
        record.get("b_live_60"),
        record.get("b_live_30"),
        record.get("b_baseline"),
        record.get("b_prior"),
        record.get("mc_fixed"),
        record.get("z_local"),
        record.get("z_national"),
        record.get("b_positive"),
        record.get("etas_log_ratio"),
        record.get("sta_lta_30_180"),
        record.get("benioff_ratio_30_180"),
        record.get("iet_quiescence_ratio"),
        record.get("iet_cv"),
        record.get("mag_q90_excess"),
        record.get("depth_shift_km"),
        int(record.get("foreshock_count_24h") or 0),
        int(record.get("foreshock_count_7d") or 0),
        float(record.get("max_foreshock_mag_7d") or 0.0),
        1 if record.get("is_aftershock_cascade") else 0,
        record.get("parent_event_id"),
        record.get("parent_magnitude"),
        float(record.get("composite_precursor_score") or 0.0),
        metrics_json_str,
        record.get("ai_autopsy_text"),
        1 if record.get("telegram_notified") else 0,
        created_utc,
    )
    with conn:
        conn.execute(_UPSERT_AUTOPSY_SQL, params)


def update_autopsy_ai_and_notified(
    conn: sqlite3.Connection,
    event_id: str,
    ai_text: Optional[str] = None,
    telegram_notified: Optional[bool] = None,
) -> None:
    """Mevcut otopsi kaydının Gemini AI yorumunu ve/veya Telegram bildirim durumunu günceller."""
    clauses: list[str] = []
    params: list[object] = []
    if ai_text is not None:
        clauses.append("ai_autopsy_text = ?")
        params.append(ai_text)
    if telegram_notified is not None:
        clauses.append("telegram_notified = ?")
        params.append(1 if telegram_notified else 0)
    if not clauses:
        return
    params.append(str(event_id))
    with conn:
        conn.execute(f"UPDATE event_autopsies SET {', '.join(clauses)} WHERE event_id = ?", params)


def _row_to_autopsy_dict(r: sqlite3.Row) -> dict:
    try:
        metrics = json.loads(r["metrics_json"] or "{}")
        if not isinstance(metrics, dict):
            metrics = {}
    except Exception:
        metrics = {}
    return {
        "event_id": r["event_id"],
        "event_time_utc": r["event_time_utc"],
        "event_time_tr": r["event_time_tr"],
        "timestamp": r["event_time_tr"],
        "timestamp_utc": r["event_time_utc"],
        "latitude": float(r["latitude"]),
        "longitude": float(r["longitude"]),
        "depth": float(r["depth"]),
        "magnitude": float(r["magnitude"]),
        "location": r["location"],
        "nearest_node_key": r["nearest_node_key"],
        "dominant_mechanism": r["dominant_mechanism"],
        "missed_alert_reason": r["missed_alert_reason"],
        "pre_alert_level": r["pre_alert_level"],
        "b_live_60": r["b_live_60"],
        "b_live_30": r["b_live_30"],
        "b_baseline": r["b_baseline"],
        "b_prior": r["b_prior"],
        "mc_fixed": r["mc_fixed"],
        "z_local": r["z_local"],
        "z_national": r["z_national"],
        "b_positive": r["b_positive"],
        "etas_log_ratio": r["etas_log_ratio"],
        "sta_lta_30_180": r["sta_lta_30_180"],
        "benioff_ratio_30_180": r["benioff_ratio_30_180"],
        "iet_quiescence_ratio": r["iet_quiescence_ratio"],
        "iet_cv": r["iet_cv"],
        "mag_q90_excess": r["mag_q90_excess"],
        "depth_shift_km": r["depth_shift_km"],
        "foreshock_count_24h": int(r["foreshock_count_24h"] or 0),
        "foreshock_count_7d": int(r["foreshock_count_7d"] or 0),
        "max_foreshock_mag_7d": float(r["max_foreshock_mag_7d"] or 0.0),
        "is_aftershock_cascade": bool(r["is_aftershock_cascade"]),
        "parent_event_id": r["parent_event_id"],
        "parent_magnitude": r["parent_magnitude"],
        "composite_precursor_score": float(r["composite_precursor_score"] or 0.0),
        "metrics": metrics,
        "ai_autopsy_text": r["ai_autopsy_text"],
        "telegram_notified": bool(r["telegram_notified"]),
        "created_at_utc": r["created_at_utc"],
    }


def get_event_autopsies(
    conn: sqlite3.Connection,
    limit: int = 20,
    min_mag: float = 4.5,
) -> list[dict]:
    """Kayıtlı deprem-öncesi otopsilerini en yeniden başlayarak döndürür."""
    cur = conn.execute(
        """
        SELECT *
        FROM event_autopsies
        WHERE magnitude >= ? - 1e-9
        ORDER BY event_time_utc DESC
        LIMIT ?
        """,
        (float(min_mag), max(1, int(limit))),
    )
    return [_row_to_autopsy_dict(r) for r in cur.fetchall()]


def save_learned_signal_weights(
    conn: sqlite3.Connection,
    rows: list[dict],
    *,
    run_id: Optional[str] = None,
) -> None:
    """Çevrimiçi öğrenilmiş sinyal ağırlıklarını learned_signal_weights tablosuna upsert eder ve geçmişe yazar."""
    if not rows:
        return
    now_dt = datetime.now(UTC_TZ)
    now_str = now_dt.strftime("%Y-%m-%dT%H:%M:%S")
    eff_run_id = run_id or now_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    params = [
        (
            str(item["signal_key"]),
            str(item["label_tr"]),
            str(item["threshold_desc"]),
            int(item.get("hit_count") or 0),
            int(item.get("total_mainshocks") or 0),
            float(item.get("hit_rate") or 0.0),
            float(item.get("bg_rate") or 0.0),
            float(item.get("lift") or 1.0),
            float(item.get("molchan_skill") or 0.0),
            float(item.get("learned_weight") or 0.0),
            str(item.get("updated_at_utc") or now_str),
        )
        for item in rows
    ]
    hist_params = [
        (
            eff_run_id,
            str(item["signal_key"]),
            float(item.get("learned_weight") or 0.0),
            float(item.get("lift") or 1.0),
            int(item.get("hit_count") or 0),
            int(item.get("total_mainshocks") or 0),
            str(item.get("updated_at_utc") or now_str),
        )
        for item in rows
    ]
    with conn:
        conn.executemany(
            """
            INSERT INTO learned_signal_weights (
                signal_key, label_tr, threshold_desc, hit_count, total_mainshocks,
                hit_rate, bg_rate, lift, molchan_skill, learned_weight, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(signal_key) DO UPDATE SET
                label_tr = excluded.label_tr,
                threshold_desc = excluded.threshold_desc,
                hit_count = excluded.hit_count,
                total_mainshocks = excluded.total_mainshocks,
                hit_rate = excluded.hit_rate,
                bg_rate = excluded.bg_rate,
                lift = excluded.lift,
                molchan_skill = excluded.molchan_skill,
                learned_weight = excluded.learned_weight,
                updated_at_utc = excluded.updated_at_utc;
            """,
            params,
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO learned_signal_weights_history (
                run_id, signal_key, learned_weight, lift, hit_count, total_mainshocks, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            hist_params,
        )
        conn.execute(
            """
            DELETE FROM learned_signal_weights_history
            WHERE run_id NOT IN (
                SELECT DISTINCT run_id FROM learned_signal_weights_history
                ORDER BY run_id DESC LIMIT 30
            );
            """
        )


def get_learned_signal_weights(conn: sqlite3.Connection) -> list[dict]:
    """Öğrenilmiş öncü sinyal ağırlıklarını ağırlık ve lift sırasıyla döndürür."""
    cur = conn.execute(
        """
        SELECT signal_key, label_tr, threshold_desc, hit_count, total_mainshocks,
               hit_rate, bg_rate, lift, molchan_skill, learned_weight, updated_at_utc
        FROM learned_signal_weights
        ORDER BY learned_weight DESC, lift DESC, signal_key ASC
        """
    )
    return [
        {
            "signal_key": r["signal_key"],
            "label_tr": r["label_tr"],
            "threshold_desc": r["threshold_desc"],
            "hit_count": int(r["hit_count"] or 0),
            "total_mainshocks": int(r["total_mainshocks"] or 0),
            "hit_rate": float(r["hit_rate"] or 0.0),
            "bg_rate": float(r["bg_rate"] or 0.0),
            "lift": float(r["lift"] or 1.0),
            "molchan_skill": float(r["molchan_skill"] or 0.0),
            "learned_weight": float(r["learned_weight"] or 0.0),
            "updated_at_utc": r["updated_at_utc"],
        }
        for r in cur.fetchall()
    ]


def save_adaptive_baselines(
    conn: sqlite3.Connection,
    rows: list[dict],
    *,
    run_id: Optional[str] = None,
) -> None:
    """Adaptif zemin b-değerlerini adaptive_baselines tablosuna upsert eder ve geçmişe yazar."""
    if not rows:
        return
    now_dt = datetime.now(UTC_TZ)
    now_str = now_dt.strftime("%Y-%m-%dT%H:%M:%S")
    eff_run_id = run_id or now_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    params = [
        (
            str(item["node_key"]),
            float(item["b_static"]),
            float(item["b_rolling_400d"]),
            float(item["b_adaptive"]),
            float(item["mc_rolling"]) if item.get("mc_rolling") is not None else None,
            int(item.get("n_400d") or 0),
            str(item.get("updated_at_utc") or now_str),
        )
        for item in rows
    ]
    hist_params = [
        (
            eff_run_id,
            str(item["node_key"]),
            float(item["b_static"]),
            float(item["b_adaptive"]),
            int(item.get("n_400d") or 0),
            str(item.get("updated_at_utc") or now_str),
        )
        for item in rows
    ]
    with conn:
        conn.executemany(
            """
            INSERT INTO adaptive_baselines (
                node_key, b_static, b_rolling_400d, b_adaptive, mc_rolling, n_400d, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(node_key) DO UPDATE SET
                b_static = excluded.b_static,
                b_rolling_400d = excluded.b_rolling_400d,
                b_adaptive = excluded.b_adaptive,
                mc_rolling = excluded.mc_rolling,
                n_400d = excluded.n_400d,
                updated_at_utc = excluded.updated_at_utc;
            """,
            params,
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO adaptive_baselines_history (
                run_id, node_key, b_static, b_adaptive, n_400d, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?);
            """,
            hist_params,
        )
        conn.execute(
            """
            DELETE FROM adaptive_baselines_history
            WHERE run_id NOT IN (
                SELECT DISTINCT run_id FROM adaptive_baselines_history
                ORDER BY run_id DESC LIMIT 30
            );
            """
        )


def get_adaptive_baselines(conn: sqlite3.Connection) -> dict[str, dict]:
    """Kayıtlı adaptif zemin b-değerlerini node_key sözlüğü olarak döndürür."""
    cur = conn.execute(
        """
        SELECT node_key, b_static, b_rolling_400d, b_adaptive, mc_rolling, n_400d, updated_at_utc
        FROM adaptive_baselines
        """
    )
    return {
        str(r["node_key"]): {
            "node_key": str(r["node_key"]),
            "b_static": float(r["b_static"]),
            "b_rolling_400d": float(r["b_rolling_400d"]),
            "b_adaptive": float(r["b_adaptive"]),
            "mc_rolling": float(r["mc_rolling"]) if r["mc_rolling"] is not None else None,
            "n_400d": int(r["n_400d"] or 0),
            "updated_at_utc": r["updated_at_utc"],
        }
        for r in cur.fetchall()
    }


def get_autopsy_summary_stats(conn: sqlite3.Connection) -> dict:
    """Otopsi sayısı, mekanizma dağılımı ve adaptif zemin istatistiklerini döndürür."""
    total_row = conn.execute(
        "SELECT COUNT(*) AS cnt, MAX(event_time_utc) AS latest_ev, MAX(created_at_utc) AS latest_run "
        "FROM event_autopsies"
    ).fetchone()
    indep_row = conn.execute(
        "SELECT COUNT(*) AS cnt FROM event_autopsies WHERE is_aftershock_cascade = 0"
    ).fetchone()
    mech_rows = conn.execute(
        "SELECT dominant_mechanism, COUNT(*) AS cnt FROM event_autopsies GROUP BY dominant_mechanism ORDER BY cnt DESC"
    ).fetchall()
    adapt_row = conn.execute(
        "SELECT COUNT(*) AS cnt, MAX(updated_at_utc) AS last_upd FROM adaptive_baselines"
    ).fetchone()
    return {
        "total_autopsies": int(total_row["cnt"] or 0),
        "independent_autopsies": int(indep_row["cnt"] or 0),
        "latest_autopsy_event_utc": total_row["latest_ev"],
        "latest_autopsy_created_utc": total_row["latest_run"],
        "mechanism_counts": {str(r["dominant_mechanism"]): int(r["cnt"] or 0) for r in mech_rows},
        "adaptive_baseline_count": int(adapt_row["cnt"] or 0),
        "adaptive_last_updated_utc": adapt_row["last_upd"],
    }
