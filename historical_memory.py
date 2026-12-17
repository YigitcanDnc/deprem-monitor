# -*- coding: utf-8 -*-
"""
Sismik Radar - 1900–2011 Tarihsel Büyük Deprem Hafızası (M >= 5.5)

Canlı b-değeri / ZMAP hesaplarından tamamen izole statik referans katmanıdır.
Haritada isteğe bağlı görsel katman, ZMAP düğüm kartlarında 50 km içi geçmiş
büyük deprem özeti ve Gemini sismotektonik yorum bağlamı sağlar.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import seismic_engine

DEFAULT_HISTORICAL_PATH = "historical_major_earthquakes.json"


def load_historical_major(path: Optional[str] = None) -> list[dict]:
    """Statik 1900-2011 M>=5.5 büyük deprem referans kataloğunu yükler."""
    target = (path or os.getenv("SISMIK_HISTORICAL_MAJOR_PATH", "").strip() or DEFAULT_HISTORICAL_PATH)
    if not os.path.exists(target):
        return []
    try:
        with open(target, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return []
        cleaned: list[dict] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            try:
                lat = float(item["latitude"])
                lon = float(item["longitude"])
                mag = float(item["magnitude"])
                year = int(item["year"])
            except (KeyError, TypeError, ValueError):
                continue
            cleaned.append({
                "id": str(item.get("id") or f"hist-{year}-{lat:.2f}-{lon:.2f}"),
                "date": str(item.get("date") or f"{year}-01-01"),
                "year": year,
                "latitude": lat,
                "longitude": lon,
                "depth_km": float(item.get("depth_km", 15.0)),
                "magnitude": mag,
                "location": str(item.get("location") or "Türkiye"),
                "source": str(item.get("source") or "AFAD/KOERI-Tarihsel"),
            })
        return cleaned
    except Exception:
        return []


def find_nearby_major_earthquakes(
    lat: float,
    lon: float,
    events: list[dict],
    radius_km: float = 50.0,
    min_magnitude: float = 5.5,
    limit: Optional[int] = 5,
) -> list[dict]:
    """Verilen koordinata radius_km içindeki M >= min_magnitude tarihsel depremleri döndürür."""
    if not events:
        return []

    matches: list[dict] = []
    for ev in events:
        mag = float(ev.get("magnitude", 0.0))
        if mag < min_magnitude - 1e-9:
            continue
        dist_km = seismic_engine._haversine_km(lat, lon, float(ev["latitude"]), float(ev["longitude"]))
        if dist_km <= radius_km + 1e-9:
            rec = dict(ev)
            rec["distance_km"] = round(dist_km, 1)
            matches.append(rec)

    matches.sort(key=lambda r: (-float(r["magnitude"]), -int(r["year"]), float(r["distance_km"])))
    if limit is not None and limit >= 0:
        return matches[:limit]
    return matches


def format_historical_context_for_ai(
    nearby_events: list[dict],
    total_count: Optional[int] = None,
    radius_km: float = 50.0,
) -> str:
    """Gemini sismotektonik yorum istemi için tek satırlık tarihsel hafıza özeti üretir."""
    count = int(total_count) if total_count is not None else len(nearby_events)
    if not nearby_events or count <= 0:
        return f"1900–2011 Tarihsel Deprem Hafızası ({radius_km:.0f} km, M≥5.5): Kayıtlı büyük deprem yok."

    parts: list[str] = []
    for ev in nearby_events[:4]:
        yr = ev.get("year") or str(ev.get("date", ""))[:4]
        mag = float(ev.get("magnitude", 0.0))
        loc = str(ev.get("location", "Bilinmiyor"))
        dist = ev.get("distance_km")
        if dist is not None:
            parts.append(f"{yr} M{mag:.1f} {loc} ({float(dist):.1f} km)")
        else:
            parts.append(f"{yr} M{mag:.1f} {loc}")

    extra = f" (+{count - len(parts)} diğer)" if count > len(parts) else ""
    return (
        f"1900–2011 Tarihsel Deprem Hafızası ({radius_km:.0f} km, M≥5.5): "
        f"{count} olay — {'; '.join(parts)}{extra}"
    )
