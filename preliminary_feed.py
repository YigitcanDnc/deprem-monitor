# -*- coding: utf-8 -*-
"""In-memory preliminary earthquake feed (KOERI + EMSC) to bridge AFAD publication lag.

Note: Events parsed here are NEVER persisted into SQLite and NEVER fed into ZMAP/Uhrhammer
statistical calculations. They are strictly used as a temporary display & AI context bridge
until the authoritative AFAD apiv2 solution is published.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import re
from typing import Any

import requests

import catalog_db

# KOERI lst0.asp yalnızca HTTP sunar (salt gösterim amaçlıdır, SQLite'a yazılmaz ve regex/sınır kontrollüdür).
KOERI_LST0_URL = "http://www.koeri.boun.edu.tr/scripts/lst0.asp"
EMSC_FDSN_URL = "https://www.seismicportal.eu/fdsnws/event/1/query"

TR_TZ = timezone(timedelta(hours=3))
UTC_TZ = timezone.utc
EARTH_RADIUS_KM = 6371.0

MIN_LAT = 35.0
MAX_LAT = 43.0
MIN_LON = 25.0
MAX_LON = 45.0

DEDUP_TIME_SECONDS = 90.0
DEDUP_DIST_KM = 50.0
DEDUP_MAG_DIFF = 1.5

_RE_KOERI_LINE = re.compile(r"^\s*\d{4}\.\d{2}\.\d{2}\s+\d{2}:\d{2}:\d{2}\s+")
_RE_KOERI_STATUS_SUFFIX = re.compile(
    r"(?:\s+(?:[İIÝiı]lksel|REV[İI]ZE\d*.*))$",
    re.IGNORECASE,
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (lat1, lon1, lat2, lon2))
    dlat = la2 - la1
    dlon = lo2 - lo1
    a = math.sin(dlat * 0.5) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlon * 0.5) ** 2
    return EARTH_RADIUS_KM * 2.0 * math.asin(min(1.0, math.sqrt(a)))


def _to_utc_naive(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(UTC_TZ).replace(tzinfo=None)
    if dt.tzinfo is not None:
        return dt.astimezone(UTC_TZ).replace(tzinfo=None)
    return dt


def _parse_float(raw: Any) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip().replace(",", ".")
    if not s or s in ("-", "-.-", "nan", "NaN", "None"):
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def _clean_koeri_location(raw_rest: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(raw_rest or "")).strip()
    while True:
        updated = _RE_KOERI_STATUS_SUFFIX.sub("", cleaned).strip()
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = cleaned.rstrip("-").strip()
    return cleaned or "Türkiye"


def parse_koeri_lst0_text(
    text: str,
    *,
    now_utc: datetime | None = None,
    lookback_hours: float = 2.0,
) -> list[dict]:
    """Parse KOERI lst0.asp table lines into normalized UTC+3/UTC preliminary event dicts."""
    if not text:
        return []

    now_ref = _to_utc_naive(now_utc)
    start_bound = now_ref - timedelta(hours=max(float(lookback_hours), 0.0))
    end_bound = now_ref + timedelta(minutes=10)

    out: list[dict] = []
    seen_ids: set[str] = set()

    for line in str(text).splitlines():
        if not _RE_KOERI_LINE.match(line):
            continue
        parts = line.strip().split()
        if len(parts) < 9:
            continue

        date_s, time_s, lat_s, lon_s, depth_s, md_s, ml_s, mw_s, *loc_parts = parts
        try:
            dt_tr = datetime.strptime(f"{date_s} {time_s}", "%Y.%m.%d %H:%M:%S")
        except ValueError:
            continue

        dt_utc = dt_tr.replace(tzinfo=TR_TZ).astimezone(UTC_TZ).replace(tzinfo=None)
        if not (start_bound <= dt_utc <= end_bound):
            continue

        lat = _parse_float(lat_s)
        lon = _parse_float(lon_s)
        depth = _parse_float(depth_s)
        if lat is None or lon is None or depth is None:
            continue
        if not (MIN_LAT <= lat <= MAX_LAT and MIN_LON <= lon <= MAX_LON):
            continue

        mag_val: float | None = None
        mag_type: str | None = None
        for tok, mtype in ((mw_s, "MW"), (ml_s, "ML"), (md_s, "MD")):
            parsed_m = _parse_float(tok)
            if parsed_m is not None:
                mag_val = parsed_m
                mag_type = mtype
                break
        if mag_val is None:
            continue

        loc_clean = _clean_koeri_location(" ".join(loc_parts))
        ev_id = f"koeri-{dt_utc.strftime('%Y%m%d%H%M%S')}-{lat:.2f}-{lon:.2f}"
        if ev_id in seen_ids:
            continue
        seen_ids.add(ev_id)

        depth_rounded = round(max(0.0, depth), 1)
        out.append(
            {
                "event_id": ev_id,
                "source": "KOERI",
                "latitude": lat,
                "longitude": lon,
                "magnitude": round(mag_val, 1),
                "mag_type": mag_type,
                "depth": depth_rounded,
                "location": loc_clean,
                "timestamp": dt_tr.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%S"),
                "in_turkey_polygon": bool(catalog_db.point_in_turkey_polygon(lat, lon)),
                "is_shallow": bool(depth_rounded <= catalog_db.MAX_SHALLOW_DEPTH_KM),
                "is_quarry_like": bool(catalog_db.is_quarry_event(loc_clean, mag_type)),
                "is_preliminary": True,
            }
        )

    out.sort(key=lambda ev: str(ev.get("timestamp_utc") or ""), reverse=True)
    return out


def _resolve_emsc_location(
    lat: float,
    lon: float,
    raw_region: str,
    node_baselines: dict[str, dict] | None,
) -> str:
    if node_baselines:
        best_dist = float("inf")
        best_hint = ""
        for meta in node_baselines.values():
            if not isinstance(meta, dict):
                continue
            n_lat = _parse_float(meta.get("lat"))
            n_lon = _parse_float(meta.get("lon"))
            if n_lat is None or n_lon is None:
                continue
            dist = _haversine_km(lat, lon, n_lat, n_lon)
            if dist < best_dist:
                hint = str(meta.get("location_hint") or meta.get("location") or "").strip()
                if hint:
                    best_dist = dist
                    best_hint = hint
        if best_hint and best_dist <= 60.0:
            return f"{best_hint} civarı"
    return raw_region or "Türkiye Çevresi"


def parse_emsc_geojson(
    payload: dict,
    *,
    now_utc: datetime | None = None,
    lookback_hours: float = 2.0,
    node_baselines: dict[str, dict] | None = None,
) -> list[dict]:
    """Parse EMSC FDSN GeoJSON features into normalized preliminary event dicts."""
    if not isinstance(payload, dict):
        return []

    now_ref = _to_utc_naive(now_utc)
    start_bound = now_ref - timedelta(hours=max(float(lookback_hours), 0.0))
    end_bound = now_ref + timedelta(minutes=10)

    out: list[dict] = []
    seen_ids: set[str] = set()

    for feat in payload.get("features") or []:
        if not isinstance(feat, dict):
            continue
        props = feat.get("properties") or {}
        coords = (feat.get("geometry") or {}).get("coordinates") or []

        dt_utc = catalog_db._parse_utc_datetime(str(props.get("time") or ""))
        if dt_utc is None or not (start_bound <= dt_utc <= end_bound):
            continue

        lat = _parse_float(props.get("lat"))
        lon = _parse_float(props.get("lon"))
        if lat is None and len(coords) >= 2:
            lat = _parse_float(coords[1])
        if lon is None and len(coords) >= 2:
            lon = _parse_float(coords[0])
        if lat is None or lon is None:
            continue
        if not (MIN_LAT <= lat <= MAX_LAT and MIN_LON <= lon <= MAX_LON):
            continue

        mag = _parse_float(props.get("mag"))
        if mag is None:
            continue

        depth = _parse_float(props.get("depth"))
        if depth is None and len(coords) >= 3:
            c_depth = _parse_float(coords[2])
            depth = abs(c_depth) if c_depth is not None else 0.0
        if depth is None:
            depth = 0.0

        unid = str(
            props.get("unid")
            or feat.get("id")
            or f"{dt_utc.strftime('%Y%m%d%H%M%S')}-{lat:.2f}-{lon:.2f}"
        ).strip()
        ev_id = f"emsc-{unid}"
        if ev_id in seen_ids:
            continue
        seen_ids.add(ev_id)

        raw_region = str(props.get("flynn_region") or "").strip()
        loc_str = _resolve_emsc_location(lat, lon, raw_region, node_baselines)
        mag_type = str(props.get("magtype") or "").strip().upper() or None
        dt_tr = dt_utc.replace(tzinfo=UTC_TZ).astimezone(TR_TZ)
        depth_rounded = round(max(0.0, depth), 1)

        out.append(
            {
                "event_id": ev_id,
                "source": "EMSC",
                "latitude": lat,
                "longitude": lon,
                "magnitude": round(mag, 1),
                "mag_type": mag_type,
                "depth": depth_rounded,
                "location": loc_str,
                "timestamp": dt_tr.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%S"),
                "in_turkey_polygon": bool(catalog_db.point_in_turkey_polygon(lat, lon)),
                "is_shallow": bool(depth_rounded <= catalog_db.MAX_SHALLOW_DEPTH_KM),
                "is_quarry_like": bool(catalog_db.is_quarry_event(loc_str, mag_type)),
                "is_preliminary": True,
            }
        )

    out.sort(key=lambda ev: str(ev.get("timestamp_utc") or ""), reverse=True)
    return out


def fetch_koeri_preliminary(lookback_hours: float = 2.0, timeout: float = 4.0) -> list[dict]:
    """Fetch recent KOERI lst0.asp events safely; return [] on any network/parse error."""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; SismikRadar/2.0)"}
    try:
        resp = requests.get(KOERI_LST0_URL, headers=headers, timeout=timeout)
        resp.raise_for_status()
        ctype = str(resp.headers.get("content-type") or "").lower()
        encoding = "utf-8" if "utf-8" in ctype else "cp1254"
        text = resp.content.decode(encoding, errors="replace")
        return parse_koeri_lst0_text(text, lookback_hours=lookback_hours)
    except Exception:
        return []


def fetch_emsc_preliminary(
    lookback_hours: float = 2.0,
    timeout: float = 4.0,
    node_baselines: dict[str, dict] | None = None,
) -> list[dict]:
    """Fetch recent EMSC GeoJSON events for Turkey bbox safely; return [] on error."""
    now_ref = _to_utc_naive(None)
    start_utc = now_ref - timedelta(hours=max(float(lookback_hours), 0.25))
    params = {
        "format": "json",
        "limit": 40,
        "minlat": MIN_LAT,
        "maxlat": MAX_LAT,
        "minlon": MIN_LON,
        "maxlon": MAX_LON,
        "start": start_utc.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    headers = {"User-Agent": "Mozilla/5.0 (compatible; SismikRadar/2.0)"}
    try:
        resp = requests.get(EMSC_FDSN_URL, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        return parse_emsc_geojson(
            payload,
            now_utc=now_ref,
            lookback_hours=lookback_hours,
            node_baselines=node_baselines,
        )
    except Exception:
        return []


def _parse_event_utc(ev: dict) -> datetime | None:
    dt_u = catalog_db._parse_utc_datetime(str(ev.get("timestamp_utc") or ""))
    if dt_u is not None:
        return dt_u
    raw_tr = str(ev.get("timestamp") or "").strip()
    dt_tr = catalog_db._parse_utc_datetime(raw_tr)
    if dt_tr is not None:
        return dt_tr.replace(tzinfo=TR_TZ).astimezone(UTC_TZ).replace(tzinfo=None)
    return None


def _events_match(
    ev_a: dict,
    ev_b: dict,
    *,
    time_tol_sec: float,
    dist_tol_km: float,
    mag_tol: float,
) -> bool:
    dt_a = _parse_event_utc(ev_a)
    dt_b = _parse_event_utc(ev_b)
    if dt_a is None or dt_b is None:
        return False
    if abs((dt_a - dt_b).total_seconds()) > time_tol_sec:
        return False

    lat_a = _parse_float(ev_a.get("latitude"))
    lon_a = _parse_float(ev_a.get("longitude"))
    lat_b = _parse_float(ev_b.get("latitude"))
    lon_b = _parse_float(ev_b.get("longitude"))
    if lat_a is None or lon_a is None or lat_b is None or lon_b is None:
        return False
    if _haversine_km(lat_a, lon_a, lat_b, lon_b) > dist_tol_km:
        return False

    mag_a = _parse_float(ev_a.get("magnitude"))
    mag_b = _parse_float(ev_b.get("magnitude"))
    if mag_a is None or mag_b is None:
        return False
    return abs(mag_a - mag_b) <= mag_tol


def merge_with_afad_events(
    afad_events: list[dict],
    prelim_events: list[dict],
    *,
    time_tol_sec: float = DEDUP_TIME_SECONDS,
    dist_tol_km: float = DEDUP_DIST_KM,
    mag_tol: float = DEDUP_MAG_DIFF,
) -> list[dict]:
    """Keep all authoritative AFAD events and append unmatched preliminary events."""
    merged: list[dict] = list(afad_events or [])
    for cand in prelim_events or []:
        if any(
            _events_match(
                existing,
                cand,
                time_tol_sec=time_tol_sec,
                dist_tol_km=dist_tol_km,
                mag_tol=mag_tol,
            )
            for existing in merged
        ):
            continue
        merged.append(cand)

    merged.sort(
        key=lambda ev: str(ev.get("timestamp_utc") or ev.get("timestamp") or ""),
        reverse=True,
    )
    return merged


def fetch_recent_preliminary_events(
    lookback_hours: float = 2.0,
    timeout: float = 4.0,
    node_baselines: dict[str, dict] | None = None,
) -> list[dict]:
    """Fetch KOERI first, then EMSC, and return deduplicated preliminary events."""
    koeri_events = fetch_koeri_preliminary(lookback_hours=lookback_hours, timeout=timeout)
    emsc_events = fetch_emsc_preliminary(
        lookback_hours=lookback_hours,
        timeout=timeout,
        node_baselines=node_baselines,
    )
    return merge_with_afad_events(koeri_events, emsc_events)
