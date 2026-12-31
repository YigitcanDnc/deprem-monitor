# -*- coding: utf-8 -*-
"""On-demand Telegram regional status command resolver, formatter, and polling loop."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import html
import json
import math
import os
import re
import time
from typing import Any, Awaitable, Callable
from urllib.parse import urlencode

import requests

TR_TZ = timezone(timedelta(hours=3))
UTC_TZ = timezone.utc
EARTH_RADIUS_KM = 6371.0

BOT_COMMANDS: tuple[tuple[str, str], ...] = (
    ("son", "Anlık son depremler (varsayılan: 10 olay / 24 saat)"),
    ("enbuyuk", "Son 24 saat / 7 gün en büyük depremler"),
    ("durum", "Bölge/il/koordinat 0.25° ZMAP b-değeri durumu"),
    ("yorum", "Bölge durumu + Gemini 4 Hydrogen sismotektonik yorum"),
    ("otopsi", "M≥4.5 depremlerin deprem-öncesi adli sismik röntgeni"),
    ("ogrenme", "Canlı öz-öğrenme ağırlıkları ve adaptif zemin durumu"),
    ("ozet", "Tüm aktif ZMAP gözlem düğümleri özeti"),
    ("sistem", "AFAD katalog, senkronizasyon ve radar sistem durumu"),
    ("yardim", "Komut listesi ve kullanım örnekleri"),
)

_TR_FOLD_MAP = str.maketrans({
    "İ": "i",
    "I": "i",
    "ı": "i",
    "Ş": "s",
    "ş": "s",
    "Ğ": "g",
    "ğ": "g",
    "Ü": "u",
    "ü": "u",
    "Ö": "o",
    "ö": "o",
    "Ç": "c",
    "ç": "c",
    "Â": "a",
    "â": "a",
    "Î": "i",
    "î": "i",
    "Û": "u",
    "û": "u",
})

PROVINCE_CENTERS: dict[str, tuple[str, float, float]] = {
    "adana": ("Adana", 37.00, 35.32),
    "adiyaman": ("Adıyaman", 37.76, 38.28),
    "afyonkarahisar": ("Afyonkarahisar", 38.75, 30.54),
    "afyon": ("Afyonkarahisar", 38.75, 30.54),
    "agri": ("Ağrı", 39.72, 43.05),
    "aksaray": ("Aksaray", 38.37, 34.03),
    "amasya": ("Amasya", 40.65, 35.83),
    "ankara": ("Ankara", 39.93, 32.85),
    "antalya": ("Antalya", 36.89, 30.71),
    "ardahan": ("Ardahan", 41.11, 42.70),
    "artvin": ("Artvin", 41.18, 41.82),
    "aydin": ("Aydın", 37.85, 27.84),
    "balikesir": ("Balıkesir", 39.65, 27.88),
    "bartin": ("Bartın", 41.63, 32.34),
    "batman": ("Batman", 37.89, 41.13),
    "bayburt": ("Bayburt", 40.26, 40.23),
    "bilecik": ("Bilecik", 40.14, 29.98),
    "bingol": ("Bingöl", 38.88, 40.50),
    "bitlis": ("Bitlis", 38.40, 42.11),
    "bolu": ("Bolu", 40.73, 31.61),
    "burdur": ("Burdur", 37.72, 30.29),
    "bursa": ("Bursa", 40.19, 29.06),
    "canakkale": ("Çanakkale", 40.15, 26.41),
    "cankiri": ("Çankırı", 40.60, 33.62),
    "corum": ("Çorum", 40.55, 34.95),
    "denizli": ("Denizli", 37.78, 29.09),
    "diyarbakir": ("Diyarbakır", 37.91, 40.24),
    "duzce": ("Düzce", 40.84, 31.16),
    "edirne": ("Edirne", 41.68, 26.56),
    "elazig": ("Elazığ", 38.67, 39.22),
    "erzincan": ("Erzincan", 39.75, 39.49),
    "erzurum": ("Erzurum", 39.90, 41.27),
    "eskisehir": ("Eskişehir", 39.78, 30.52),
    "gaziantep": ("Gaziantep", 37.07, 37.38),
    "antep": ("Gaziantep", 37.07, 37.38),
    "giresun": ("Giresun", 40.91, 38.39),
    "gumushane": ("Gümüşhane", 40.46, 39.48),
    "hakkari": ("Hakkari", 37.57, 43.74),
    "hatay": ("Hatay", 36.20, 36.16),
    "antakya": ("Hatay (Antakya)", 36.20, 36.16),
    "iskenderun": ("Hatay (İskenderun)", 36.59, 36.17),
    "igdir": ("Iğdır", 39.92, 44.04),
    "isparta": ("Isparta", 37.76, 30.55),
    "istanbul": ("İstanbul", 41.01, 28.97),
    "izmir": ("İzmir", 38.42, 27.14),
    "kahramanmaras": ("Kahramanmaraş", 37.58, 36.93),
    "maras": ("Kahramanmaraş", 37.58, 36.93),
    "karabuk": ("Karabük", 41.20, 32.62),
    "karaman": ("Karaman", 37.18, 33.22),
    "kars": ("Kars", 40.60, 43.10),
    "kastamonu": ("Kastamonu", 41.39, 33.78),
    "kayseri": ("Kayseri", 38.73, 35.48),
    "kilis": ("Kilis", 36.72, 37.12),
    "kirikkale": ("Kırıkkale", 39.85, 33.51),
    "kirklareli": ("Kırklareli", 41.73, 27.22),
    "kirsehir": ("Kırşehir", 39.15, 34.16),
    "kocaeli": ("Kocaeli", 40.77, 29.92),
    "izmit": ("Kocaeli", 40.77, 29.92),
    "konya": ("Konya", 37.87, 32.49),
    "kutahya": ("Kütahya", 39.42, 29.98),
    "malatya": ("Malatya", 38.35, 38.31),
    "manisa": ("Manisa", 38.61, 27.43),
    "mardin": ("Mardin", 37.31, 40.73),
    "mersin": ("Mersin", 36.80, 34.64),
    "mugla": ("Muğla", 37.21, 28.36),
    "mus": ("Muş", 38.73, 41.49),
    "nevsehir": ("Nevşehir", 38.62, 34.71),
    "nigde": ("Niğde", 37.97, 34.68),
    "ordu": ("Ordu", 40.98, 37.88),
    "osmaniye": ("Osmaniye", 37.07, 36.25),
    "rize": ("Rize", 41.02, 40.52),
    "sakarya": ("Sakarya", 40.76, 30.40),
    "adapazari": ("Sakarya", 40.76, 30.40),
    "samsun": ("Samsun", 41.29, 36.33),
    "sanliurfa": ("Şanlıurfa", 37.16, 38.79),
    "urfa": ("Şanlıurfa", 37.16, 38.79),
    "siirt": ("Siirt", 37.93, 41.94),
    "sinop": ("Sinop", 42.03, 35.15),
    "sirnak": ("Şırnak", 37.52, 42.46),
    "sivas": ("Sivas", 39.75, 37.01),
    "tekirdag": ("Tekirdağ", 40.98, 27.51),
    "tokat": ("Tokat", 40.31, 36.55),
    "trabzon": ("Trabzon", 41.00, 39.72),
    "tunceli": ("Tunceli", 39.11, 39.55),
    "usak": ("Uşak", 38.67, 29.41),
    "van": ("Van", 38.49, 43.38),
    "yalova": ("Yalova", 40.65, 29.27),
    "yozgat": ("Yozgat", 39.82, 34.81),
    "zonguldak": ("Zonguldak", 41.45, 31.79),
}

MACRO_REGIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "marmara": (
        "Marmara Bölgesi",
        ("istanbul", "kocaeli", "sakarya", "bursa", "balikesir", "canakkale", "tekirdag", "edirne", "kirklareli", "yalova", "bilecik", "marmara"),
    ),
    "ege": (
        "Ege Bölgesi",
        ("izmir", "manisa", "aydin", "denizli", "mugla", "usak", "kutahya", "afyon", "afyonkarahisar", "ege"),
    ),
    "akdeniz": (
        "Akdeniz Bölgesi",
        ("antalya", "isparta", "burdur", "mersin", "adana", "hatay", "osmaniye", "kahramanmaras", "akdeniz"),
    ),
    "ic anadolu": (
        "İç Anadolu Bölgesi",
        ("ankara", "konya", "kayseri", "eskisehir", "sivas", "yozgat", "aksaray", "nigde", "nevsehir", "kirsehir", "kirikkale", "karaman", "cankiri"),
    ),
    "karadeniz": (
        "Karadeniz Bölgesi",
        ("bolu", "duzce", "zonguldak", "karabuk", "bartin", "kastamonu", "corum", "sinop", "samsun", "amasya", "tokat", "ordu", "giresun", "trabzon", "gumushane", "bayburt", "rize", "artvin", "karadeniz"),
    ),
    "dogu anadolu": (
        "Doğu Anadolu Bölgesi",
        ("elazig", "malatya", "erzincan", "erzurum", "tunceli", "bingol", "mus", "bitlis", "van", "agri", "kars", "igdir", "ardahan", "hakkari"),
    ),
    "guneydogu": (
        "Güneydoğu Anadolu Bölgesi",
        ("gaziantep", "adiyaman", "sanliurfa", "diyarbakir", "mardin", "batman", "siirt", "sirnak", "kilis"),
    ),
    "guneydogu anadolu": (
        "Güneydoğu Anadolu Bölgesi",
        ("gaziantep", "adiyaman", "sanliurfa", "diyarbakir", "mardin", "batman", "siirt", "sirnak", "kilis"),
    ),
}

_COORD_PAIR_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)\s*$")


def normalize_tr(text: str) -> str:
    """Fold Turkish characters into ASCII lowercase and collapse punctuation."""
    folded = str(text or "").translate(_TR_FOLD_MAP).lower()
    cleaned = re.sub(r"[^a-z0-9.,\s-]", " ", folded)
    return re.sub(r"\s+", " ", cleaned).strip()


KNOWN_PROVINCE_NORMS: frozenset[str] = frozenset(
    norm
    for norm in (normalize_tr(v[0].split("(", 1)[0]) for v in PROVINCE_CENTERS.values())
    if norm
)


def _tokenize_norm(text_norm: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text_norm)


def _matches_query_phrase(text_norm: str, query_norm: str) -> bool:
    words = _tokenize_norm(text_norm)
    q_words = _tokenize_norm(query_norm)
    if not words or not q_words:
        return False
    if len(q_words) == 1:
        return q_words[0] in words
    q_len = len(q_words)
    return any(words[i : i + q_len] == q_words for i in range(len(words) - q_len + 1))


def _extract_paren_provinces_norm(raw_location: str) -> set[str]:
    found: set[str] = set()
    for group in re.findall(r"\(([^()]+)\)", str(raw_location or "")):
        inner = normalize_tr(group)
        if not inner:
            continue
        if inner in KNOWN_PROVINCE_NORMS:
            found.add(inner)
        for tok in _tokenize_norm(inner):
            if tok in KNOWN_PROVINCE_NORMS:
                found.add(tok)
    return found


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (lat1, lon1, lat2, lon2))
    dlat = la2 - la1
    dlon = lo2 - lo1
    a = math.sin(dlat * 0.5) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlon * 0.5) ** 2
    return EARTH_RADIUS_KM * 2.0 * math.asin(min(1.0, math.sqrt(a)))


def _nearest_nodes(
    lat: float,
    lon: float,
    node_baselines: dict[str, dict],
    radius_km: float,
    fallback_radius_km: float,
    limit: int,
) -> list[str]:
    dists: list[tuple[float, str]] = []
    for key, meta in node_baselines.items():
        d = _haversine_km(lat, lon, float(meta["lat"]), float(meta["lon"]))
        dists.append((d, key))
    dists.sort(key=lambda item: (item[0], item[1]))

    within = [key for d, key in dists if d <= radius_km]
    if not within:
        within = [key for d, key in dists if d <= fallback_radius_km]
    return within[:limit]


def resolve_region_nodes(
    query: str,
    node_baselines: dict[str, dict],
    max_nodes: int = 32,
) -> tuple[str, list[str]]:
    """Resolve user region query (city, district, macro-region, or lat/lon) into ZMAP node keys."""
    raw = str(query or "").strip()
    if not raw or not node_baselines:
        return raw, []

    # 1. Explicit coordinate pair (lat, lon)
    coord_match = _COORD_PAIR_RE.match(raw)
    if coord_match:
        lat = float(coord_match.group(1))
        lon = float(coord_match.group(2))
        if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
            exact_key = f"{lat:.2f},{lon:.2f}"
            coord_limit = min(max_nodes, 8)
            keys = _nearest_nodes(
                lat, lon, node_baselines, radius_km=75.0, fallback_radius_km=120.0, limit=coord_limit
            )
            if exact_key in node_baselines and exact_key not in keys:
                keys = [exact_key] + keys[: max(0, coord_limit - 1)]
            elif exact_key in node_baselines and keys[0] != exact_key:
                keys.remove(exact_key)
                keys.insert(0, exact_key)
            return f"{lat:.2f}, {lon:.2f}", keys

    norm_q = normalize_tr(raw)
    if not norm_q:
        return raw, []

    # 2. Macro-region lookup
    if norm_q in MACRO_REGIONS:
        label, province_tokens = MACRO_REGIONS[norm_q]
        token_set = set(province_tokens)
        matched: list[str] = []
        for key, meta in sorted(node_baselines.items()):
            hint_norm = normalize_tr(meta.get("location_hint", ""))
            if set(_tokenize_norm(hint_norm)) & token_set:
                matched.append(key)
        macro_cap = max(max_nodes, 32)
        return label, matched[:macro_cap]

    # 3. Direct token/phrase match & 4. Province center lookup
    prov_entry = PROVINCE_CENTERS.get(norm_q)
    prov_canonical_norm = normalize_tr(prov_entry[0].split("(", 1)[0]) if prov_entry else ""

    paren_prov_matches: list[str] = []
    direct_matches: list[str] = []
    for key, meta in sorted(node_baselines.items()):
        raw_hint = meta.get("location_hint", "")
        hint_norm = normalize_tr(raw_hint)
        if prov_canonical_norm and prov_canonical_norm in _extract_paren_provinces_norm(raw_hint):
            paren_prov_matches.append(key)
        if _matches_query_phrase(hint_norm, norm_q) or (
            prov_canonical_norm and _matches_query_phrase(hint_norm, prov_canonical_norm)
        ):
            direct_matches.append(key)

    if prov_entry is None and not direct_matches:
        q_words = _tokenize_norm(norm_q)
        if len(q_words) == 1 and len(q_words[0]) >= 5:
            for key, meta in sorted(node_baselines.items()):
                hint_norm = normalize_tr(meta.get("location_hint", ""))
                if any(w.startswith(q_words[0]) for w in _tokenize_norm(hint_norm)):
                    direct_matches.append(key)

    if prov_entry is not None:
        prov_label, plat, plon = prov_entry

        def _dist_key(k: str) -> tuple[float, str]:
            meta = node_baselines[k]
            return (_haversine_km(plat, plon, float(meta["lat"]), float(meta["lon"])), k)

        paren_prov_matches.sort(key=_dist_key)
        direct_only = [k for k in direct_matches if k not in paren_prov_matches]
        direct_only.sort(key=_dist_key)

        merged: list[str] = []
        for k in paren_prov_matches + direct_only:
            if k not in merged:
                merged.append(k)

        if len(merged) < 3:
            nearby = _nearest_nodes(
                plat, plon, node_baselines, radius_km=75.0, fallback_radius_km=110.0, limit=max_nodes
            )
            for k in nearby:
                if k in merged:
                    continue
                hint_provs = _extract_paren_provinces_norm(node_baselines[k].get("location_hint", ""))
                if hint_provs and prov_canonical_norm not in hint_provs:
                    continue
                merged.append(k)
            if not merged:
                merged = list(nearby)

        return prov_label, merged[:max_nodes]

    if direct_matches:
        return raw, direct_matches[:max_nodes]

    return raw, []


def parse_allowed_chat_ids(primary_chat_id: str, extra_csv: str = "") -> set[str]:
    """Build normalized allow-list of authorized Telegram chat IDs."""
    ids: set[str] = set()
    for raw_part in [primary_chat_id] + str(extra_csv or "").split(","):
        cleaned = str(raw_part or "").strip()
        if cleaned:
            ids.add(cleaned)
    return ids


def is_chat_authorized(chat_id: str | int, allowed_ids: set[str]) -> bool:
    """Return True if chat_id is explicitly listed in non-empty allowed_ids."""
    if not allowed_ids:
        return False
    return str(chat_id).strip() in allowed_ids


def register_bot_commands(token: str) -> bool:
    """Register slash command menu on Telegram (setMyCommands) for chat autocomplete."""
    clean_token = str(token or "").strip()
    if not clean_token:
        return False
    url = f"https://api.telegram.org/bot{clean_token}/setMyCommands"
    payload = {
        "commands": [{"command": cmd, "description": desc} for cmd, desc in BOT_COMMANDS]
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()
        body = resp.json()
        return bool(body.get("ok", True))
    except Exception as e:
        print(f"Telegram Komut Menüsü Kayıt Hatası ({type(e).__name__})")
        return False


def format_help_message() -> str:
    """Return neutral Telegram bot command help text."""
    return (
        "📡 <b>Sismik Radar — Komut Rehberi</b>\n\n"
        "<b>Deprem Listeleri (Anlık AFAD):</b>\n"
        "• <code>/son</code> — Son 24 saatteki son 10 deprem (+ harita butonu)\n"
        "  <i>Filtreler:</i> <code>/son 5</code>, <code>/son 48s</code>, <code>/son 3g</code>, "
        "<code>/son M3.5</code>, <code>/son İzmir</code>\n"
        "• <code>/enbuyuk</code> — En büyük depremler (ör. <code>/enbuyuk 7g M3.0</code>)\n\n"
        "<b>0.25° ZMAP İstatistiksel Bölge İzleme:</b>\n"
        "• <code>/durum İzmir</code> veya doğrudan <code>İzmir</code> — Şehir/bölge raporu\n"
        "• <code>/durum 38.42, 27.14</code> — Koordinata en yakın ZMAP düğümü\n"
        "• <code>/yorum Hatay</code> veya <code>/durum Hatay ai</code> — Gemini 4 Hydrogen yorumlu\n"
        "• <code>/otopsi</code> veya <code>/otopsi Van</code> — M≥4.5 deprem-öncesi adli röntgen\n"
        "• <code>/ogrenme</code> — Canlı öz-öğrenme sinyal ağırlıkları ve adaptif zemin\n"
        "• <code>/ozet</code> — Aktif tüm ZMAP gözlem düğümleri\n"
        "• <code>/sistem</code> — Katalog, son AFAD senkronizasyonu ve düğüm durumu\n"
        "• <code>/yardim</code> — Bu komut listesi\n\n"
        "ℹ️ <i>Not: Deprem tahmini veya erken uyarı değil; Faz 2 kalibreli istatistiksel izleme özetidir.</i>"
    )


def _level_badge(level: str) -> str:
    return {
        "red": "🔴 Belirgin b-Değeri Düşüşü",
        "orange": "🟠 Orta Düzey b-Değeri Düşüşü",
        "yellow": "🟡 Yakın İzleme (Hafif Sapma)",
        "normal": "🟢 Rutin İzleme (Normal)",
        "insufficient": "⚪ Yetersiz Güncel Örneklem",
    }.get(level, "⚪ İstatistiksel Gözlem")


def format_active_summary_message(anom_data: dict) -> str:
    """Format /ozet summary of currently active ZMAP observation nodes."""
    anoms = list(anom_data.get("anomalies") or [])
    evaluated = int(anom_data.get("evaluated_nodes") or 0)
    now_tr = datetime.now(TR_TZ).strftime("%d.%m.%Y %H:%M UTC+3")

    if not anoms:
        return (
            "📊 <b>Sismik Radar — Aktif ZMAP Özeti</b>\n\n"
            f"✅ Değerlendirilen <b>{evaluated}</b> düğüm arasında eşik altı anomali gözlemi bulunmamaktadır.\n"
            f"🕒 <i>{now_tr}</i>"
        )

    lines = [
        f"📊 <b>Aktif ZMAP Gözlem Özeti ({len(anoms)} Düğüm | {evaluated} Değerlendirilen)</b>",
        "",
    ]
    emoji_map = {"red": "🔴", "orange": "🟠", "yellow": "🟡"}
    for idx, anom in enumerate(anoms[:10], start=1):
        icon = emoji_map.get(anom.get("alert_level", ""), "🟡")
        loc = html.escape(str(anom.get("location") or anom.get("grid_key") or "-"))
        desc = html.escape(str(anom.get("description") or "-"))
        z_val = anom.get("z_score")
        z_txt = f"{float(z_val):.2f}" if z_val is not None else "-"
        obs_tr = html.escape(str(anom.get("observed_since_tr") or "-"))
        lines.append(f"{idx}. {icon} <b>{loc}</b> — b={desc}, Z={z_txt} (Başlangıç: {obs_tr})")

    if len(anoms) > 10:
        lines.append(f"\n<i>...ve {len(anoms) - 10} ek gözlem düğümü.</i>")

    lines.append("\n💬 Bölge detayı için <code>/durum ŞehirAdı</code> yazabilirsiniz.")
    lines.append(f"🕒 <i>{now_tr}</i>")
    return "\n".join(lines)


def format_region_status_message(
    query_label: str,
    report: dict,
    ai_commentary: str | None = None,
) -> str:
    """Format neutral statistical regional report for Telegram HTML parse_mode."""
    safe_label = html.escape(str(query_label or "Bölge"))
    if not report or not report.get("found") or not report.get("primary_node"):
        return (
            f"❓ <b>Bölge Eşleşmedi:</b> {safe_label}\n\n"
            "İl, ilçe, coğrafi bölge (ör. <code>İzmir</code>, <code>Marmara</code>, <code>Aladağ</code>) "
            "veya koordinat (<code>38.42, 27.14</code>) yazarak tekrar deneyin."
        )

    p = report["primary_node"]
    lvl = str(p.get("alert_level") or "insufficient")
    badge = _level_badge(lvl)
    loc = html.escape(str(p.get("location") or p.get("grid_key") or "-"))
    gk = html.escape(str(p.get("grid_key") or "-"))
    b_baz = p.get("baseline")
    mc_val = p.get("mc_fixed")

    lines = [
        f"📡 <b>Bölge Durumu: {safe_label}</b>",
        f"🏷️ <b>Durum:</b> {badge}",
        f"📍 <b>Odak Düğüm:</b> {loc} (<code>{gk}</code> · {int(report.get('node_count') or 1)} eşleşen düğüm)",
    ]

    if lvl == "insufficient":
        cnt = int(p.get("sample_count_mc") or 0)
        lines.append(
            f"📉 <b>Zemin b / Sabit Mc:</b> {b_baz if b_baz is not None else '-'} / {mc_val if mc_val is not None else '-'}"
        )
        lines.append(f"📊 <b>Örneklem (180g):</b> Mc üzeri {cnt}/60 bağımsız olay (b-değeri için yetersiz)")
    else:
        desc = html.escape(str(p.get("description") or "-"))
        n_v = int(p.get("earthquake_count") or 0)
        span_d = p.get("window_days_span", "-")
        z_txt = f"{float(p['z_score']):.2f}" if p.get("z_score") is not None else "-"
        p_txt = f"%{float(p['p_drop']) * 100:.1f}" if p.get("p_drop") is not None else "-"
        b_pos = p.get("b_positive")
        b_pos_str = f"{float(b_pos):.2f}" if b_pos is not None else "N/A"
        stai_txt = "⚠️ STAI şüphesi" if p.get("stai_suspect") else ("✅ Teyitli" if b_pos is not None else "Yetersiz fark")

        lines.append(f"📊 <b>Canlı b-Değeri:</b> {desc} (N={n_v}, {span_d} gün)")
        lines.append(f"📉 <b>Zemin b / Sabit Mc:</b> {b_baz} / {mc_val}")
        lines.append(f"📐 <b>Z-Skoru / Gamma P:</b> {z_txt} / {p_txt}")
        lines.append(f"🧬 <b>b-positive:</b> {b_pos_str} ({stai_txt})")

        if p.get("observed_since_tr"):
            obs_days = p.get("observed_days")
            days_txt = f"{obs_days} gün" if obs_days is not None else ""
            lines.append(f"🕒 <b>Gözlem Başlangıcı:</b> {html.escape(str(p['observed_since_tr']))} ({days_txt})")

    e7 = int(p.get("events_7d") or 0)
    m7 = float(p.get("max_mag_7d") or 0.0)
    e30 = int(p.get("events_30d") or 0)
    m30 = float(p.get("max_mag_30d") or 0.0)
    lines.append(f"🌐 <b>Son 7 Gün:</b> {e7} olay (Max M{m7:.1f}) | <b>30 Gün:</b> {e30} olay (Max M{m30:.1f})")

    other_nodes = [n for n in (report.get("nodes") or [])[1:4]]
    if other_nodes:
        sub_parts = []
        for n in other_nodes:
            n_loc = html.escape(str(n.get("location") or n.get("grid_key")))
            n_z = f"Z={float(n['z_score']):.2f}" if n.get("z_score") is not None else f"N={n.get('sample_count_mc', 0)}/60"
            sub_parts.append(f"{n_loc} ({n_z})")
        lines.append("🧭 <b>Yakın Düğümler:</b> " + " · ".join(sub_parts))

    if "recent_earthquakes" in report:
        recent_eqs = list(report.get("recent_earthquakes") or [])
        c72 = int(report.get("recent_72h_count") if report.get("recent_72h_count") is not None else len(recent_eqs))
        c24 = int(report.get("recent_24h_count") or 0)
        mmax72 = float(report.get("recent_max_mag_72h") or 0.0)
        if recent_eqs:
            lines.append(
                f"\n🌋 <b>Bölgede Son Depremler (72s: {c72} olay · 24s: {c24} · Max M{mmax72:.1f}):</b>"
            )
            for ev in recent_eqs[:5]:
                mag = float(ev.get("magnitude") or 0.0)
                depth = float(ev.get("depth") or 0.0)
                ev_loc = html.escape(str(ev.get("location") or "Bilinmeyen Konum"))
                t_str = _format_event_time_tr(ev, hours=72)
                icon = _mag_emoji(mag)
                prelim_tag = ""
                if ev.get("is_preliminary"):
                    src = html.escape(str(ev.get("source") or "KOERI"))
                    prelim_tag = f" <i>[⏳ Ön Bildirim: {src} — AFAD bekleniyor]</i>"
                lines.append(f"• {icon} <b>M{mag:.1f}</b> · {ev_loc} — {t_str} ({depth:.1f} km){prelim_tag}")
        elif c72 == 0:
            lines.append("\n🌋 <b>Bölgede Son Depremler (72s):</b> Kayıtlı AFAD depremi yok")

    if ai_commentary:
        safe_ai = html.escape(str(ai_commentary).strip())
        if len(safe_ai) > 1200:
            safe_ai = safe_ai[:1197] + "..."
        lines.append(f"\n🧠 <b>Gemini Sismotektonik Yorum:</b>\n{safe_ai}")

    eval_time = html.escape(str(report.get("evaluated_at_tr") or datetime.now(TR_TZ).isoformat(timespec="seconds")))
    lines.append(
        "\nℹ️ <i>İstatistiksel b-değeri izleme özetidir; deprem tahmini veya erken uyarı değildir.</i>"
        f"\n⏱️ <i>{eval_time}</i>"
    )
    return "\n".join(lines)


_RE_INT_TOKEN = re.compile(r"^\d+$")
_RE_HOURS_TOKEN = re.compile(r"^(\d+)(?:s|h|saat)$", re.IGNORECASE)
_RE_DAYS_TOKEN = re.compile(r"^(\d+)(?:g|gun|gün|d)$", re.IGNORECASE)
_RE_MAG_PREFIX_TOKEN = re.compile(r"^m(\d+(?:[.,]\d+)?)$", re.IGNORECASE)
_RE_MAG_PLUS_TOKEN = re.compile(r"^(\d+(?:[.,]\d+)?)\+$")


def parse_recent_args(
    tokens: list[str],
    *,
    default_limit: int = 10,
    default_hours: int = 24,
) -> dict[str, Any]:
    """Parse flexible tokens for /son and /enbuyuk (limit, hours/days, min_mag, region)."""
    limit = max(1, min(25, int(default_limit)))
    hours = max(1, min(168, int(default_hours)))
    min_mag = 0.0
    region_parts: list[str] = []

    for raw_tok in tokens:
        tok = str(raw_tok or "").strip()
        if not tok:
            continue
        if _RE_INT_TOKEN.match(tok):
            limit = max(1, min(25, int(tok)))
            continue
        m_hours = _RE_HOURS_TOKEN.match(tok)
        if m_hours:
            hours = max(1, min(168, int(m_hours.group(1))))
            continue
        m_days = _RE_DAYS_TOKEN.match(tok)
        if m_days:
            hours = max(1, min(168, int(m_days.group(1)) * 24))
            continue
        m_mag = _RE_MAG_PREFIX_TOKEN.match(tok) or _RE_MAG_PLUS_TOKEN.match(tok)
        if m_mag:
            val = float(m_mag.group(1).replace(",", "."))
            min_mag = max(0.0, min(9.0, val))
            continue
        region_parts.append(tok)

    return {
        "limit": limit,
        "hours": hours,
        "min_mag": min_mag,
        "region_query": " ".join(region_parts).strip(),
    }


def filter_earthquakes_by_region(events: list[dict], region_query: str) -> list[dict]:
    """Filter earthquake dicts by macro-region, token/phrase location, or 75 km province radius."""
    raw_q = str(region_query or "").strip()
    if not raw_q:
        return list(events)

    norm_q = normalize_tr(raw_q)
    if not norm_q:
        return list(events)

    if norm_q in MACRO_REGIONS:
        _, province_tokens = MACRO_REGIONS[norm_q]
        token_set = set(province_tokens)
        out: list[dict] = []
        for ev in events:
            loc_norm = normalize_tr(ev.get("location", ""))
            if set(_tokenize_norm(loc_norm)) & token_set:
                out.append(ev)
        return out

    prov_entry = PROVINCE_CENTERS.get(norm_q)
    prov_norm = normalize_tr(prov_entry[0].split("(", 1)[0]) if prov_entry else ""
    out = []
    for ev in events:
        raw_loc = str(ev.get("location") or "")
        loc_norm = normalize_tr(raw_loc)
        if _matches_query_phrase(loc_norm, norm_q) or (
            prov_norm and _matches_query_phrase(loc_norm, prov_norm)
        ):
            out.append(ev)
            continue
        if prov_entry is not None:
            paren_provs = _extract_paren_provinces_norm(raw_loc)
            if paren_provs and prov_norm not in paren_provs:
                continue
            try:
                lat = float(ev.get("latitude"))
                lon = float(ev.get("longitude"))
                if _haversine_km(prov_entry[1], prov_entry[2], lat, lon) <= 75.0:
                    out.append(ev)
            except (TypeError, ValueError):
                continue

    if not out and prov_entry is None:
        q_words = _tokenize_norm(norm_q)
        if len(q_words) == 1 and len(q_words[0]) >= 5:
            for ev in events:
                loc_norm = normalize_tr(ev.get("location", ""))
                if any(w.startswith(q_words[0]) for w in _tokenize_norm(loc_norm)):
                    out.append(ev)

    return out


def build_recent_map_reply_markup(
    base_url: str,
    *,
    limit: int,
    hours: int,
    min_mag: float = 0.0,
    region_query: str = "",
    sort_mode: str = "time",
    button_label: str = "🗺️ İnteraktif Haritada Gör",
) -> dict[str, Any] | None:
    """Build Telegram inline keyboard markup opening the interactive map in recent focus mode."""
    clean_base = str(base_url or "").strip().rstrip("/")
    if not (clean_base.startswith("http://") or clean_base.startswith("https://")):
        return None

    params: list[tuple[str, str]] = [
        ("recent", str(int(limit))),
        ("hours", str(int(hours))),
    ]
    if min_mag > 0.0:
        params.append(("min_mag", f"{float(min_mag):g}"))
    clean_q = str(region_query or "").strip()
    if clean_q:
        params.append(("q", clean_q))
    if sort_mode == "mag":
        params.append(("sort", "mag"))

    map_url = f"{clean_base}/?{urlencode(params)}"
    if clean_base.startswith("https://"):
        btn: dict[str, Any] = {"text": button_label, "web_app": {"url": map_url}}
    else:
        btn = {"text": button_label, "url": map_url}
    return {"inline_keyboard": [[btn]]}


def _format_event_time_tr(ev: dict, *, hours: int) -> str:
    fmt = "%H:%M" if hours <= 24 else "%d.%m %H:%M"
    raw_tr = str(ev.get("timestamp") or "").strip()
    if raw_tr:
        try:
            iso_s = raw_tr.replace("Z", "+00:00")
            dt = datetime.fromisoformat(iso_s)
            dt_tr = dt.astimezone(TR_TZ) if dt.tzinfo is not None else dt.replace(tzinfo=TR_TZ)
            return dt_tr.strftime(fmt)
        except ValueError:
            pass
    raw_utc = str(ev.get("timestamp_utc") or "").strip()
    if raw_utc:
        try:
            iso_u = raw_utc.replace("Z", "+00:00")
            dt = datetime.fromisoformat(iso_u)
            dt_tr = dt.astimezone(TR_TZ) if dt.tzinfo is not None else dt.replace(tzinfo=UTC_TZ).astimezone(TR_TZ)
            return dt_tr.strftime(fmt)
        except ValueError:
            pass
    return "-"


def _mag_emoji(mag: float) -> str:
    if mag >= 5.0:
        return "🔴"
    if mag >= 4.0:
        return "🟠"
    if mag >= 3.0:
        return "🟡"
    return "⚪"


def format_recent_earthquakes_message(
    events: list[dict],
    *,
    limit: int,
    hours: int,
    min_mag: float = 0.0,
    region_query: str = "",
    total_matched: int | None = None,
    synced_at_tr: str | None = None,
    title_override: str | None = None,
) -> str:
    """Format recent or largest AFAD earthquakes list for Telegram HTML parse_mode."""
    filter_parts = [f"Son {int(hours)} saat"]
    if min_mag > 0.0:
        filter_parts.append(f"M≥{float(min_mag):.1f}")
    clean_region = str(region_query or "").strip()
    if clean_region:
        filter_parts.append(html.escape(clean_region))
    scope_desc = " · ".join(filter_parts)

    heading = html.escape(title_override) if title_override else f"Son {int(limit)} Deprem"
    sync_label = html.escape(synced_at_tr or datetime.now(TR_TZ).strftime("%d.%m.%Y %H:%M UTC+3"))

    if not events:
        return (
            f"🌋 <b>Sismik Radar — {heading}</b>\n"
            f"🔎 <i>Filtre: {scope_desc}</i>\n\n"
            "Bu filtrelerle eşleşen güncel AFAD depremi bulunamadı.\n"
            f"🕒 <i>Güncel senkronizasyon: {sync_label}</i>"
        )

    lines = [
        f"🌋 <b>Sismik Radar — {heading}</b>",
        f"🔎 <i>Filtre: {scope_desc} (Gösterilen: {len(events)}"
        + (f" / Toplam: {int(total_matched)}" if total_matched is not None else "")
        + ")</i>",
        "",
    ]

    for idx, ev in enumerate(events, start=1):
        mag = float(ev.get("magnitude") or 0.0)
        depth = float(ev.get("depth") or 0.0)
        loc = html.escape(str(ev.get("location") or "Bilinmeyen Konum"))
        t_str = _format_event_time_tr(ev, hours=hours)
        icon = _mag_emoji(mag)

        map_link = ""
        try:
            lat = float(ev["latitude"])
            lon = float(ev["longitude"])
            map_link = f' · <a href="https://maps.google.com/?q={lat:.4f},{lon:.4f}">Harita</a>'
        except (KeyError, TypeError, ValueError):
            pass

        prelim_tag = ""
        if ev.get("is_preliminary"):
            src = html.escape(str(ev.get("source") or "KOERI"))
            prelim_tag = f" · <i>⏳ Ön Bildirim ({src})</i>"

        lines.append(
            f"{idx}. {icon} <b>M{mag:.1f}</b> · {loc}{prelim_tag}\n"
            f"    🕒 {t_str} | 📏 {depth:.1f} km{map_link}"
        )

    lines.append(
        "\nℹ️ <i>AFAD anlık kataloğundan derlenmiştir.</i>"
        f"\n⏱️ <i>{sync_label}</i>"
    )
    return "\n".join(lines)


def format_system_status_message(status: dict[str, Any]) -> str:
    """Format /sistem health, catalog, and ZMAP node status summary."""
    total_events = int(status.get("total_events") or 0)
    events_24h = int(status.get("events_24h") or 0)
    max_mag_24h = float(status.get("max_magnitude_24h") or 0.0)
    last_ev_tr = html.escape(str(status.get("last_event_tr") or "-"))
    eval_nodes = int(status.get("evaluated_nodes") or 0)
    total_nodes = int(status.get("active_nodes_025") or 0)
    active_anoms = int(status.get("active_anomalies") or 0)
    last_sync = html.escape(str(status.get("last_fetch_at") or "-"))
    afad_upserted = status.get("afad_upserted")
    upserted_txt = f" (+{int(afad_upserted)} güncel)" if afad_upserted is not None else ""
    last_err = status.get("last_error")
    gemini_ok = bool(status.get("gemini_configured"))
    gemini_model = html.escape(str(status.get("gemini_model") or "gemini-4-hydrogen"))

    lines = [
        "🩺 <b>Sismik Radar — Sistem &amp; Katalog Durumu</b>",
        "",
        f"🗄️ <b>AFAD Kataloğu:</b> {total_events:,} olay",
        f"🌋 <b>Son 24 Saat:</b> {events_24h} olay (Max M{max_mag_24h:.1f})",
        f"🕒 <b>Son Olay Zamanı:</b> {last_ev_tr}",
        f"📡 <b>ZMAP Düğümleri:</b> {eval_nodes} / {total_nodes} değerlendirilen | {active_anoms} gözlem",
        f"🔄 <b>Son Senkronizasyon:</b> {last_sync}{upserted_txt}",
        f"🧠 <b>AI Yorum:</b> {'✅ Aktif' if gemini_ok else '⚪ Anahtar tanımlı değil'} (<code>{gemini_model}</code>)",
    ]
    if last_err:
        lines.append(f"⚠️ <b>Kaynak Notu:</b> {html.escape(str(last_err))}")
    lines.append(
        "\nℹ️ <i>İstatistiksel b-değeri izleme ve katalog sağlığı özetidir.</i>"
    )
    return "\n".join(lines)


MECHANISM_LABELS_TR: dict[str, str] = {
    "chronic_low_b_masked": "🟠 Kronik Düşük b-Zemin Maskelemesi",
    "foreshock_etas_cascade": "🟠 Öncü Küme / ETAS İvmelenmesi",
    "seismic_quiescence": "🟣 Sismik Sessizlik / Kilitlenme",
    "b_drop_confirmed": "🔴 Yerel b-Değeri Düşüşü",
    "benioff_strain_surge": "🟡 Benioff Gerinim Hızlanması",
    "aftershock_cascade": "🔵 Artçı / Kaskad Tetiklenme",
    "silent_or_abrupt_rupture": "⚪ Ani / Katalog-Sessiz Kırılma",
}


def _fmt_opt(val: Any, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "-"
    try:
        return f"{float(val):{fmt}}{suffix}"
    except (TypeError, ValueError):
        return "-"


def format_autopsy_message(
    autopsies: list[dict] | dict,
    *,
    region_query: str = "",
    ai_commentary: str | None = None,
) -> str:
    """Format /otopsi pre-event forensic autopsy summary for Telegram HTML parse_mode."""
    items = [autopsies] if isinstance(autopsies, dict) else list(autopsies or [])
    clean_q = str(region_query or "").strip()

    if not items:
        scope_txt = f" (<i>{html.escape(clean_q)}</i>)" if clean_q else ""
        return (
            f"🔬 <b>Sismik Otopsi{scope_txt}</b>\n\n"
            "Eşleşen M≥4.5 deprem-öncesi otopsi kaydı henüz bulunamadı."
        )

    ev = items[0]
    mag = float(ev.get("magnitude") or 0.0)
    depth = float(ev.get("depth") or 0.0)
    loc = html.escape(str(ev.get("location") or "-"))
    t_str = _format_event_time_tr(ev, hours=168)
    node_key = html.escape(str(ev.get("nearest_node_key") or "-"))
    mech_code = str(ev.get("dominant_mechanism") or "silent_or_abrupt_rupture")
    mech_badge = MECHANISM_LABELS_TR.get(mech_code, mech_code)
    reason = html.escape(str(ev.get("missed_alert_reason") or "-"))

    b60 = _fmt_opt(ev.get("b_live_60"))
    b30 = _fmt_opt(ev.get("b_live_30"))
    b_baz = _fmt_opt(ev.get("b_baseline"))
    b_prior = _fmt_opt(ev.get("b_prior"))
    z_loc = _fmt_opt(ev.get("z_local"))
    z_nat = _fmt_opt(ev.get("z_national"))
    b_pos = _fmt_opt(ev.get("b_positive"))

    fore7d = int(ev.get("foreshock_count_7d") or 0)
    fore24h = int(ev.get("foreshock_count_24h") or 0)
    max_fore7 = float(ev.get("max_foreshock_mag_7d") or 0.0)
    etas_val = _fmt_opt(ev.get("etas_log_ratio"))
    sta_lta = _fmt_opt(ev.get("sta_lta_30_180"))
    benioff = _fmt_opt(ev.get("benioff_ratio_30_180"))
    quies = _fmt_opt(ev.get("iet_quiescence_ratio"), ".1f", "x")
    dshift = float(ev.get("depth_shift_km") or 0.0)
    comp_score = float(ev.get("composite_precursor_score") or 0.0)

    header_scope = f" · {html.escape(clean_q)}" if clean_q else ""
    lines = [
        f"🔬 <b>Sismik Otopsi (Deprem-Öncesi Adli Röntgen{header_scope})</b>",
        f"🌋 <b>Olay:</b> <b>M{mag:.1f}</b> · {loc} ({t_str} | {depth:.1f} km)",
        f"🧪 <b>Ön-Mekanizma:</b> {mech_badge}",
        f"💡 <b>Analiz:</b> {reason}",
        "",
        f"📉 <b>Deprem Öncesi b-Analizi (<code>{node_key}</code>):</b>",
        f"• Canlı b(60/30): <b>{b60} / {b30}</b> | b-pos: {b_pos}",
        f"• Yerel Zemin: {b_baz} (Z={z_loc}) | Ulusal Baz: {b_prior} (Z={z_nat})",
        f"⚡ <b>Faz 3 Sinyaller (Skor: {comp_score:.2f}):</b>",
        (
            f"• Öncü (7g/24s): {fore7d}/{fore24h} olay (Max M{max_fore7:.1f}) | "
            f"ETAS: {etas_val} | STA/LTA: {sta_lta}"
        ),
        f"• Benioff: {benioff} | Sessizlik: {quies} | Derinlik Kayması: {dshift:+.1f} km",
    ]

    metrics = ev.get("metrics") or {}
    traj = list(metrics.get("trajectory") or [])
    if traj:
        traj_parts = []
        for pt in traj:
            b_pt = _fmt_opt(pt.get("b_val"))
            traj_parts.append(
                f"{html.escape(str(pt.get('label', '-')))}: {int(pt.get('count_30d') or 0)} olay (b={b_pt})"
            )
        lines.append("📈 <b>Seyir:</b> " + " → ".join(traj_parts))

    eff_ai = ai_commentary if ai_commentary is not None else ev.get("ai_autopsy_text")
    if eff_ai:
        safe_ai = html.escape(str(eff_ai).strip())
        if len(safe_ai) > 950:
            safe_ai = safe_ai[:947] + "..."
        lines.append(f"\n🧠 <b>Gemini Sismik Otopsi Yorumu:</b>\n{safe_ai}")

    if len(items) > 1:
        lines.append("\n🗂️ <b>Diğer Son Otopsiler:</b>")
        for extra in items[1:4]:
            emag = float(extra.get("magnitude") or 0.0)
            eloc = html.escape(str(extra.get("location") or "-"))
            et = _format_event_time_tr(extra, hours=168)
            emech = MECHANISM_LABELS_TR.get(str(extra.get("dominant_mechanism") or ""), "-")
            lines.append(f"• <b>M{emag:.1f}</b> · {eloc} ({et}) — {emech}")

    lines.append(
        "\nℹ️ <i>Katı nedensellik (t &lt; t_olay) ile hesaplanan istatistiksel deprem-öncesi "
        "otopsi kaydıdır; deterministik tahmin iddiası taşımaz.</i>"
    )
    return "\n".join(lines)


def format_learning_status_message(status: dict[str, Any]) -> str:
    """Format /ogrenme self-learning weights, mechanism counts, and adaptive baseline status."""
    total = int(status.get("total_autopsies") or 0)
    indep = int(status.get("independent_autopsies") or 0)
    mech_counts = dict(status.get("mechanism_counts") or {})
    weights = list(status.get("weights") or [])
    adapt_cnt = int(status.get("adaptive_baseline_count") or 0)
    adapt_ts = html.escape(str(status.get("adaptive_last_updated_tr") or "-"))

    lines = [
        "🧬 <b>Sismik Radar — Canlı Öz-Öğrenme &amp; Adaptif Zemin</b>",
        "",
        f"🔬 <b>Otopsi Havuzu:</b> {total} olay (Bağımsız ana şok: {indep})",
        f"🧭 <b>Adaptif 0.25° Zemin:</b> {adapt_cnt} düğüm güncel (Son: {adapt_ts})",
    ]

    if mech_counts:
        lines.append("\n📊 <b>Ön-Mekanizma Dağılımı:</b>")
        for code, cnt in list(mech_counts.items())[:6]:
            badge = MECHANISM_LABELS_TR.get(str(code), html.escape(str(code)))
            lines.append(f"• {badge}: <b>{int(cnt)}</b>")

    if weights:
        lines.append("\n⚖️ <b>Öğrenilmiş Fiziksel Sinyal Ağırlıkları (Molchan Lift):</b>")
        for idx, w in enumerate(weights[:7], start=1):
            lbl = html.escape(str(w.get("label_tr") or w.get("signal_key") or "-"))
            hit_pct = float(w.get("hit_rate") or 0.0) * 100.0
            bg_pct = float(w.get("bg_rate") or 0.0) * 100.0
            lift = float(w.get("lift") or 1.0)
            wt_pct = float(w.get("learned_weight") or 0.0) * 100.0
            lines.append(
                f"{idx}. <b>{lbl}</b> — Ağırlık %{wt_pct:.0f} "
                f"(İsabet %{hit_pct:.0f} / Baz %{bg_pct:.0f}, Lift {lift:.2f}x)"
            )
    else:
        lines.append("\n<i>Henüz ağırlık kalibrasyonu için yeterli otopsi birikmedi.</i>")

    lines.append(
        "\nℹ️ <i>Her yeni M≥4.5 depremde Bayesci Lift ağırlıkları, 24 saatte bir adaptif "
        "0.25° b-zeminleri otomatik güncellenir.</i>"
    )
    return "\n".join(lines)


def _strip_bot_mention(cmd_token: str) -> str:
    return cmd_token.split("@", 1)[0].lower()


def handle_telegram_command_rich(
    text: str,
    *,
    node_baselines: dict[str, dict],
    get_region_report_fn: Callable[[str], tuple[str, dict]],
    get_active_anomalies_fn: Callable[[], dict],
    get_ai_commentary_fn: Callable[[dict], str | None] | None = None,
    get_recent_earthquakes_fn: Callable[[int], list[dict]] | None = None,
    get_system_status_fn: Callable[[], dict[str, Any]] | None = None,
    get_autopsies_fn: Callable[[str], list[dict]] | None = None,
    get_autopsy_ai_fn: Callable[[dict], str | None] | None = None,
    get_learning_status_fn: Callable[[], dict[str, Any]] | None = None,
    public_base_url: str = "",
) -> dict[str, Any]:
    """Rich command router returning {'text': str, 'reply_markup': dict | None}."""
    raw = str(text or "").strip()
    if not raw:
        return {"text": format_help_message(), "reply_markup": None}

    parts = raw.split()
    head = _strip_bot_mention(parts[0]) if parts[0].startswith("/") else ""

    if head in ("/start", "/help", "/yardim"):
        return {"text": format_help_message(), "reply_markup": None}

    if head in ("/ozet", "/aktif"):
        return {"text": format_active_summary_message(get_active_anomalies_fn()), "reply_markup": None}

    if head in ("/sistem", "/saglik", "/status"):
        if get_system_status_fn is None:
            return {
                "text": "⚠️ Sistem durumu şu anda kullanılamıyor.",
                "reply_markup": None,
            }
        return {"text": format_system_status_message(get_system_status_fn()), "reply_markup": None}

    if head in ("/otopsi", "/rontgen"):
        if get_autopsies_fn is None:
            return {
                "text": "⚠️ Sismik otopsi modülü şu anda yapılandırılmamış.",
                "reply_markup": None,
            }
        region_q = " ".join(parts[1:]).strip()
        items = list(get_autopsies_fn(region_q) or [])
        ai_txt: str | None = None
        if items and get_autopsy_ai_fn is not None:
            ai_txt = items[0].get("ai_autopsy_text")
            if not ai_txt:
                try:
                    ai_txt = get_autopsy_ai_fn(items[0])
                except Exception:
                    ai_txt = None
        return {
            "text": format_autopsy_message(items, region_query=region_q, ai_commentary=ai_txt),
            "reply_markup": None,
        }

    if head in ("/ogrenme", "/model", "/learning"):
        if get_learning_status_fn is None:
            return {
                "text": "⚠️ Öz-öğrenme durumu şu anda yapılandırılmamış.",
                "reply_markup": None,
            }
        return {"text": format_learning_status_message(get_learning_status_fn()), "reply_markup": None}

    if head in ("/son", "/sondepremler", "/depremler", "/enbuyuk", "/pik", "/buyuk"):
        is_largest = head in ("/enbuyuk", "/pik", "/buyuk")
        parsed = parse_recent_args(
            parts[1:],
            default_limit=5 if is_largest else 10,
            default_hours=24,
        )
        limit = parsed["limit"]
        hours = parsed["hours"]
        min_mag = parsed["min_mag"]
        region_query = parsed["region_query"]

        if get_recent_earthquakes_fn is None:
            return {
                "text": "⚠️ Anlık deprem sorgusu şu anda yapılandırılmamış.",
                "reply_markup": None,
            }

        events = list(get_recent_earthquakes_fn(hours) or [])
        if min_mag > 0.0:
            events = [ev for ev in events if float(ev.get("magnitude") or 0.0) >= min_mag - 1e-9]
        if region_query:
            events = filter_earthquakes_by_region(events, region_query)

        if is_largest:
            events.sort(
                key=lambda ev: (
                    -float(ev.get("magnitude") or 0.0),
                    str(ev.get("timestamp_utc") or ev.get("timestamp") or ""),
                )
            )
            title = f"En Büyük {limit} Deprem"
            sort_mode = "mag"
            btn_label = f"🗺️ En Büyük {len(events[:limit])} Depremi Haritada Gör"
        else:
            events.sort(
                key=lambda ev: str(ev.get("timestamp_utc") or ev.get("timestamp") or ""),
                reverse=True,
            )
            title = f"Son {limit} Deprem"
            sort_mode = "time"
            btn_label = f"🗺️ Son {len(events[:limit])} Depremi Haritada Gör"

        total_matched = len(events)
        selected = events[:limit]
        msg_text = format_recent_earthquakes_message(
            selected,
            limit=limit,
            hours=hours,
            min_mag=min_mag,
            region_query=region_query,
            total_matched=total_matched,
            title_override=title,
        )
        reply_markup = (
            build_recent_map_reply_markup(
                public_base_url,
                limit=limit,
                hours=hours,
                min_mag=min_mag,
                region_query=region_query,
                sort_mode=sort_mode,
                button_label=btn_label if selected else "🗺️ İnteraktif Haritada Gör",
            )
            if selected
            else None
        )
        return {"text": msg_text, "reply_markup": reply_markup}

    force_ai = False
    if head in ("/durum", "/bolge", "/risk", "/yorum"):
        if head == "/yorum":
            force_ai = True
        query_tokens = parts[1:]
    else:
        query_tokens = parts

    if query_tokens and query_tokens[-1].lower() in ("ai", "gemini", "yorum"):
        force_ai = True
        query_tokens = query_tokens[:-1]

    query_str = " ".join(query_tokens).strip()
    if not query_str:
        return {"text": format_help_message(), "reply_markup": None}

    query_label, report = get_region_report_fn(query_str)
    ai_text: str | None = None
    primary = report.get("primary_node") if isinstance(report, dict) else None
    if primary and get_ai_commentary_fn is not None:
        if force_ai or primary.get("alert_level") in ("yellow", "orange", "red"):
            try:
                ai_text = get_ai_commentary_fn(primary)
            except Exception:
                ai_text = None

    return {
        "text": format_region_status_message(query_label, report, ai_commentary=ai_text),
        "reply_markup": None,
    }


def handle_telegram_command(
    text: str,
    *,
    node_baselines: dict[str, dict],
    get_region_report_fn: Callable[[str], tuple[str, dict]],
    get_active_anomalies_fn: Callable[[], dict],
    get_ai_commentary_fn: Callable[[dict], str | None] | None = None,
    get_recent_earthquakes_fn: Callable[[int], list[dict]] | None = None,
    get_system_status_fn: Callable[[], dict[str, Any]] | None = None,
    get_autopsies_fn: Callable[[str], list[dict]] | None = None,
    get_autopsy_ai_fn: Callable[[dict], str | None] | None = None,
    get_learning_status_fn: Callable[[], dict[str, Any]] | None = None,
    public_base_url: str = "",
) -> str:
    """Pure command router for incoming Telegram messages (text-only wrapper)."""
    result = handle_telegram_command_rich(
        text,
        node_baselines=node_baselines,
        get_region_report_fn=get_region_report_fn,
        get_active_anomalies_fn=get_active_anomalies_fn,
        get_ai_commentary_fn=get_ai_commentary_fn,
        get_recent_earthquakes_fn=get_recent_earthquakes_fn,
        get_system_status_fn=get_system_status_fn,
        get_autopsies_fn=get_autopsies_fn,
        get_autopsy_ai_fn=get_autopsy_ai_fn,
        get_learning_status_fn=get_learning_status_fn,
        public_base_url=public_base_url,
    )
    return str(result.get("text") or "")


def classify_command_cost(text: str) -> str:
    """Classify Telegram command cost tier for per-chat cooldown: 'ai', 'live', or 'light'."""
    raw = str(text or "").strip()
    if not raw:
        return "light"
    parts = raw.split()
    head = _strip_bot_mention(parts[0]) if parts[0].startswith("/") else ""
    if head in ("/start", "/help", "/yardim", "/ozet", "/aktif", "/sistem", "/saglik", "/status", "/ogrenme", "/model", "/learning"):
        return "light"
    if head in ("/yorum", "/otopsi", "/rontgen"):
        return "ai"
    tail = parts[-1].lower() if parts else ""
    if tail in ("ai", "gemini", "yorum") and len(parts) > 1:
        return "ai"
    if head in ("/son", "/sondepremler", "/depremler", "/enbuyuk", "/pik", "/buyuk", "/durum", "/bolge", "/risk"):
        return "live"
    if not parts[0].startswith("/"):
        return "live"
    return "light"


class CommandCooldown:
    """Per-(chat_id, cost_tier) monotonic cooldown limiter."""

    def __init__(
        self,
        ai_seconds: float | None = None,
        live_seconds: float | None = None,
    ) -> None:
        self.ai_seconds = (
            float(ai_seconds)
            if ai_seconds is not None
            else float(os.getenv("TELEGRAM_AI_COOLDOWN_SECONDS", "20"))
        )
        self.live_seconds = (
            float(live_seconds)
            if live_seconds is not None
            else float(os.getenv("TELEGRAM_LIVE_COOLDOWN_SECONDS", "5"))
        )
        self._last: dict[tuple[str, str], float] = {}

    def check(self, chat_id: str | int, cost: str, now: float | None = None) -> tuple[bool, int]:
        window = self.ai_seconds if cost == "ai" else (self.live_seconds if cost == "live" else 0.0)
        if window <= 0.0:
            return True, 0
        ts = time.monotonic() if now is None else float(now)
        key = (str(chat_id), str(cost))
        prev = self._last.get(key)
        if prev is not None:
            elapsed = ts - prev
            if elapsed < window:
                return False, max(1, int(math.ceil(window - elapsed)))
        if len(self._last) > 2000:
            self._last.clear()
        self._last[key] = ts
        return True, 0


def prepare_telegram_text(message: str, limit: int = 4000) -> str:
    """Truncate outgoing Telegram message cleanly within safe character bounds."""
    text = str(message or "")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def send_telegram_message(
    token: str,
    chat_id: str | int,
    message: str,
    reply_markup: dict[str, Any] | None = None,
) -> bool:
    """Send an HTML-formatted message (with plain-text fallback on 400) to a Telegram chat."""
    if not token or not str(chat_id).strip():
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    prepared = prepare_telegram_text(message, limit=4000)
    payload: dict[str, Any] = {
        "chat_id": str(chat_id),
        "text": prepared,
        "parse_mode": "HTML",
        "disable_web_page_preview": "true",
    }
    if reply_markup is not None:
        payload["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False)
    try:
        resp = requests.post(url, data=payload, timeout=10)
        if getattr(resp, "status_code", None) == 400:
            plain_payload: dict[str, Any] = {
                "chat_id": str(chat_id),
                "text": prepare_telegram_text(
                    html.unescape(re.sub(r"<[^>]+>", "", prepared)),
                    limit=4000,
                ),
                "disable_web_page_preview": "true",
            }
            if reply_markup is not None:
                plain_payload["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False)
            resp = requests.post(url, data=plain_payload, timeout=10)
        resp.raise_for_status()
        return True
    except Exception as e:
        print(f"Telegram Yanıt Hatası ({type(e).__name__})")
        return False


def _poll_updates_sync(token: str, offset: int | None) -> list[dict[str, Any]]:
    url = f"https://api.telegram.org/bot{token}/getUpdates"
    params: dict[str, Any] = {
        "timeout": 25,
        "allowed_updates": '["message"]',
    }
    if offset is not None:
        params["offset"] = offset
    resp = requests.get(url, params=params, timeout=32)
    resp.raise_for_status()
    body = resp.json()
    if not body.get("ok"):
        return []
    return list(body.get("result") or [])


async def telegram_polling_loop(
    token: str,
    allowed_chat_ids: set[str],
    command_handler_async: Callable[[str], Awaitable[str | dict[str, Any]]],
    load_offset_fn: Callable[[], int | None] | None = None,
    save_offset_fn: Callable[[int], None] | None = None,
) -> None:
    """Long-polling loop reading authorized user commands and sending replies."""
    if not token:
        return

    await asyncio.to_thread(register_bot_commands, token)
    print(
        "Telegram komut dinleyicisi başlatıldı "
        "(/son, /enbuyuk, /durum, /yorum, /otopsi, /ogrenme, /ozet, /sistem, /yardim)."
    )
    offset: int | None = None
    if load_offset_fn is not None:
        try:
            loaded = await asyncio.to_thread(load_offset_fn)
            if loaded is not None:
                offset = int(loaded)
        except Exception as e:
            print(f"Telegram offset okuma hatası ({type(e).__name__})")

    cooldown = CommandCooldown()

    while True:
        try:
            updates = await asyncio.to_thread(_poll_updates_sync, token, offset)
            for upd in updates:
                upd_id = int(upd.get("update_id", 0))
                offset = upd_id + 1
                if save_offset_fn is not None:
                    try:
                        await asyncio.to_thread(save_offset_fn, offset)
                    except Exception as e:
                        print(f"Telegram offset kaydetme hatası ({type(e).__name__})")

                msg = upd.get("message") or {}
                text = (msg.get("text") or "").strip()
                chat = msg.get("chat") or {}
                chat_id = chat.get("id")
                if not text or chat_id is None:
                    continue

                if not is_chat_authorized(chat_id, allowed_chat_ids):
                    print(f"Telegram yetkisiz sohbet yoksayıldı (chat_id={chat_id}).")
                    continue

                cost = classify_command_cost(text)
                allowed, retry_after = cooldown.check(chat_id, cost)
                if not allowed:
                    await asyncio.to_thread(
                        send_telegram_message,
                        token,
                        chat_id,
                        f"⏳ Lütfen {retry_after} sn sonra tekrar deneyin.",
                    )
                    continue

                reply = await command_handler_async(text)
                if isinstance(reply, dict):
                    reply_text = str(reply.get("text") or "").strip()
                    reply_markup = reply.get("reply_markup")
                else:
                    reply_text = str(reply or "").strip()
                    reply_markup = None
                if reply_text:
                    await asyncio.to_thread(send_telegram_message, token, chat_id, reply_text, reply_markup)
        except asyncio.CancelledError:
            raise
        except requests.HTTPError as e:
            status_code = getattr(e.response, "status_code", None)
            if status_code == 409:
                print("Telegram getUpdates çakışması (409): başka bir oturum aktif olabilir.")
                await asyncio.sleep(15)
            else:
                print(f"Telegram Polling Hatası ({type(e).__name__})")
                await asyncio.sleep(5)
        except Exception as e:
            print(f"Telegram Polling Hatası ({type(e).__name__})")
            await asyncio.sleep(5)
