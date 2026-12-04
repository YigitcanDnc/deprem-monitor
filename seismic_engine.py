# -*- coding: utf-8 -*-
"""
Sismik Radar - Faz 2 Kalibreli İstatistiksel Deprem Fiziği Motoru (Sabit ZMAP Düğüm Mimarisi)
- Tek boru hattı: poligon + derinlik (<= 40 km) + vektörize Uhrhammer (1986) asimetrik temizleme
- Sabit 0.25° Türkiye düğümleri ve düğüm başına Wiemer & Wyss (2000) GFT (%95) sabit Mc + 0.1 güvenlik payı
- Sabit N_live = 60 olay / 180 gün penceresi (yetersiz olayda veya b_baseline yoksa analiz dışı)
- Aki-Utsu b-değeri + van der Elst (2021) b-positive STAI çapraz kontrolü
- Örneklem ve doğal varyans hatalı Z-skoru + Gamma(n, sum_excess) sonsal olasılık testi + 50 km pik tekilleştirme
"""
from collections import Counter
from datetime import datetime, timedelta
import math
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist
from sklearn.neighbors import BallTree

import catalog_db

EARTH_RADIUS_KM = 6371.0
DEFAULT_RADIUS_KM = 50.0
DEFAULT_N_LIVE = 60
DEFAULT_MAX_WINDOW_DAYS = 180
DEFAULT_MIN_LONG_EVENTS = 150
DEFAULT_SHRINKAGE_N0 = 50


def decluster_dataframe(
    df: pd.DataFrame,
    mag_col: str = "magnitude",
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    time_col: str = "ParsedDate",
) -> pd.DataFrame:
    """Artçı depremleri Uhrhammer (1986) pencere algoritmasıyla ASİMETRİK (Forward-Only) temizler."""
    if df.empty:
        return df

    df = df.sort_values(by=time_col, ascending=True).reset_index(drop=True)
    n = len(df)
    if n <= 1:
        return df

    parsed_dt = pd.to_datetime(df[time_col])
    if getattr(parsed_dt.dt, "tz", None) is not None:
        parsed_dt = parsed_dt.dt.tz_convert(catalog_db.UTC_TZ).dt.tz_localize(None)
    ts_sec = (parsed_dt - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.float64)

    mags = df[mag_col].to_numpy(dtype=np.float64)
    lats_rad = np.radians(df[lat_col].to_numpy(dtype=np.float64))
    lons_rad = np.radians(df[lon_col].to_numpy(dtype=np.float64))

    is_main = np.ones(n, dtype=bool)
    r_windows = np.exp(-1.024 + 0.804 * mags)
    t_days_arr = np.exp(-2.87 + 1.235 * mags)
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
        distances = EARTH_RADIUS_KM * 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))

        aftershocks = cand_idx[distances <= r_windows[i]]
        if len(aftershocks) > 0:
            is_main[aftershocks] = False

    return df.iloc[np.flatnonzero(is_main)].copy()


def calculate_b_aki_utsu(
    magnitudes: np.ndarray | list[float],
    mc: float,
) -> tuple[Optional[float], Optional[float], int, float]:
    """Aki-Utsu Maksimum Olabilirlik b-değeri ve sum_excess döndürür."""
    mags_r = np.round(np.asarray(magnitudes, dtype=np.float64), 1)
    valid = mags_r[mags_r >= mc - 1e-9]
    n_valid = int(len(valid))
    if n_valid == 0:
        return None, None, 0, 0.0

    excess = valid - (mc - 0.05)
    sum_excess = float(np.sum(excess))
    if sum_excess <= 0.0:
        return None, None, n_valid, 0.0

    mean_excess = sum_excess / n_valid
    b_val = float(np.log10(np.e)) / mean_excess
    sigma_b = b_val / math.sqrt(n_valid)
    return float(b_val), float(sigma_b), n_valid, sum_excess


def estimate_mc_gft95(magnitudes: np.ndarray | list[float], min_events: int = 30) -> Optional[float]:
    """
    Wiemer & Wyss (2000) Goodness-of-Fit Testi ile tamlık eşiğini (%95 uyum, yedek %90 veya MAXC+0.2)
    belirler ve +0.1 güvenlik payı ekler.
    """
    mags_r = np.round(np.asarray(magnitudes, dtype=np.float64), 1)
    if len(mags_r) < min_events:
        return None

    counts = Counter(float(m) for m in mags_r)
    if not counts:
        return None

    maxc = max(counts.keys(), key=lambda k: (counts[k], -k))
    candidates = [round(maxc + 0.1 * step, 1) for step in range(-3, 11)]

    best_90: Optional[float] = None
    for cand in candidates:
        b_fit, _, n_c, _ = calculate_b_aki_utsu(mags_r, cand)
        if b_fit is None or n_c < min_events or b_fit <= 0.1 or b_fit > 3.5:
            continue

        bins = sorted(b for b in counts if b >= cand - 1e-9)
        if len(bins) < 3:
            continue

        bins_arr = np.asarray(bins, dtype=np.float64)
        n_obs = np.array([np.sum(mags_r >= b - 1e-9) for b in bins_arr], dtype=np.float64)
        total_obs = float(np.sum(n_obs))
        if total_obs <= 0.0:
            continue

        a_fit = math.log10(n_c) + b_fit * cand
        n_pred = 10.0 ** (a_fit - b_fit * bins_arr)
        residual_pct = 100.0 * float(np.sum(np.abs(n_obs - n_pred))) / total_obs

        if residual_pct <= 5.0:
            return round(cand + 0.1, 1)
        if residual_pct <= 10.0 and best_90 is None:
            best_90 = cand

    if best_90 is not None:
        return round(best_90 + 0.1, 1)
    return round(maxc + 0.2 + 0.1, 1)


def calculate_b_positive(
    mags_time_ordered: np.ndarray | list[float],
    dm_min: float = 0.2,
    min_diffs: int = 25,
) -> tuple[Optional[float], Optional[float], int]:
    """
    van der Elst (2021) b-positive kestiricisi: ardışık pozitif büyüklük farklarını (dM >= dm_min)
    kullanarak büyük deprem sonrası STAI tamlık kaymalarına karşı dayanıklı b-değeri üretir.
    """
    mags_r = np.round(np.asarray(mags_time_ordered, dtype=np.float64), 1)
    if len(mags_r) < min_diffs + 1:
        return None, None, 0

    diffs = np.diff(mags_r)
    pos_diffs = diffs[diffs >= dm_min - 1e-9]
    n_pos = int(len(pos_diffs))
    if n_pos < min_diffs:
        return None, None, n_pos

    denom = float(np.mean(pos_diffs)) - (dm_min - 0.05)
    if denom <= 0.0:
        return None, None, n_pos

    b_pos = float(np.log10(np.e)) / denom
    sigma_b_pos = b_pos / math.sqrt(n_pos)
    return float(b_pos), float(sigma_b_pos), n_pos


def generate_turkey_nodes_025() -> list[tuple[float, float, str]]:
    """Türkiye poligonu içindeki sabit 0.25° düğüm listesini döndürür."""
    nodes: list[tuple[float, float, str]] = []
    lat = 35.75
    while lat <= 42.25 + 1e-9:
        lon = 25.50
        while lon <= 44.75 + 1e-9:
            la = round(lat, 2)
            lo = round(lon, 2)
            if catalog_db.point_in_turkey_polygon(la, lo):
                nodes.append((la, lo, f"{la:.2f},{lo:.2f}"))
            lon += 0.25
        lat += 0.25
    return nodes


def build_node_baselines_from_df(
    df_filtered_2021plus: pd.DataFrame,
    radius_km: float = DEFAULT_RADIUS_KM,
    n_live: int = DEFAULT_N_LIVE,
    min_long_events: int = DEFAULT_MIN_LONG_EVENTS,
    shrinkage_n0: int = DEFAULT_SHRINKAGE_N0,
) -> dict[str, dict]:
    """
    Decluster edilmiş 2021+ filtrelenmiş AFAD kataloğundan sabit 0.25° ZMAP düğümlerinin
    uzun dönem Mc, b-baseline, doğal MAD varyansı ve b-positive referanslarını hesaplar.
    """
    if df_filtered_2021plus.empty:
        return {}

    df = df_filtered_2021plus.copy()
    if "ParsedDate" not in df.columns:
        time_col = "event_time_utc" if "event_time_utc" in df.columns else "timestamp"
        df["ParsedDate"] = pd.to_datetime(df[time_col])

    df = decluster_dataframe(df, "magnitude", "latitude", "longitude", "ParsedDate")
    df = df.sort_values("ParsedDate", ascending=True).reset_index(drop=True)
    if len(df) < min_long_events:
        return {}

    coords_rad = np.radians(df[["latitude", "longitude"]].to_numpy(dtype=np.float64))
    mags_all = df["magnitude"].to_numpy(dtype=np.float64)
    locs_all = df["location"].astype(str).tolist() if "location" in df.columns else ["Türkiye"] * len(df)

    nodes = generate_turkey_nodes_025()
    if not nodes:
        return {}

    node_coords_rad = np.radians(np.array([(n[0], n[1]) for n in nodes], dtype=np.float64))
    tree = BallTree(coords_rad, metric="haversine")
    neighborhoods, dists = tree.query_radius(
        node_coords_rad, r=radius_km / EARTH_RADIUS_KM, return_distance=True, sort_results=False
    )

    prelim: dict[str, dict] = {}
    self_b_values: list[float] = []

    for i, (lat, lon, node_key) in enumerate(nodes):
        raw_idx = neighborhoods[i]
        if len(raw_idx) < min_long_events:
            continue

        order_time = np.argsort(raw_idx)
        idx = raw_idx[order_time]
        node_mags_chron = mags_all[idx]

        mc_node = estimate_mc_gft95(node_mags_chron, min_events=30)
        if mc_node is None:
            continue

        valid_mask = np.round(node_mags_chron, 1) >= mc_node - 1e-9
        valid_mags = node_mags_chron[valid_mask]
        n_long = int(len(valid_mags))
        if n_long < min_long_events:
            continue

        b_self, sigma_baz, _, _ = calculate_b_aki_utsu(valid_mags, mc_node)
        if b_self is None or sigma_baz is None:
            continue

        b_pos_baz, _, _ = calculate_b_positive(node_mags_chron, dm_min=0.2, min_diffs=25)

        step = 25 if n_long >= 225 else 10
        rolling_b: list[float] = []
        if n_long >= n_live:
            for end in range(n_live, n_long + 1, step):
                b_win, _, _, _ = calculate_b_aki_utsu(valid_mags[end - n_live : end], mc_node)
                if b_win is not None and 0.2 <= b_win <= 2.5:
                    rolling_b.append(b_win)

        if len(rolling_b) >= 4:
            rb_arr = np.asarray(rolling_b, dtype=np.float64)
            med_b = float(np.median(rb_arr))
            sigma_nat = max(0.03, float(1.4826 * np.median(np.abs(rb_arr - med_b))))
        else:
            sigma_nat = 0.06

        nearest_pos = int(np.argmin(dists[i]))
        location_hint = locs_all[int(raw_idx[nearest_pos])]

        self_b_values.append(b_self)
        prelim[node_key] = {
            "node_key": node_key,
            "lat": lat,
            "lon": lon,
            "mc": round(float(mc_node), 1),
            "b_self": round(float(b_self), 4),
            "sigma_baseline": round(float(sigma_baz), 4),
            "sigma_natural": round(float(sigma_nat), 4),
            "b_pos_baseline": round(float(b_pos_baz), 4) if b_pos_baz is not None else None,
            "n_long": n_long,
            "location_hint": location_hint,
        }

    if not prelim:
        return {}

    b_prior = float(np.median(self_b_values))
    final_nodes: dict[str, dict] = {}
    for node_key, item in sorted(prelim.items()):
        n_l = item["n_long"]
        b_shrunk = (shrinkage_n0 * b_prior + n_l * item["b_self"]) / (shrinkage_n0 + n_l)
        item["b_baseline"] = round(float(b_shrunk), 4)
        item["b_prior"] = round(b_prior, 4)
        final_nodes[node_key] = item

    return final_nodes


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (lat1, lon1, lat2, lon2))
    dlat = la2 - la1
    dlon = lo2 - lo1
    a = math.sin(dlat * 0.5) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlon * 0.5) ** 2
    return EARTH_RADIUS_KM * 2.0 * math.asin(min(1.0, math.sqrt(a)))


def evaluate_live_nodes(
    df_400d_filtered: pd.DataFrame,
    node_baselines: dict[str, dict],
    radius_km: float = DEFAULT_RADIUS_KM,
    n_live: int = DEFAULT_N_LIVE,
    max_window_days: int = DEFAULT_MAX_WINDOW_DAYS,
    now_utc: Optional[datetime] = None,
) -> dict:
    """
    Faz 2 kalibreli canlı ZMAP değerlendirmesi:
    1) 400 günlük geçmiş üzerinde tek seferlik Uhrhammer (1986) asimetrik declustering
    2) Son max_window_days (180 gün) içinde sabit N_live=60 olay şartı
    3) Sabit düğüm Mc, hata yayılımlı Z-skoru, Gamma sonsal olasılığı ve b-positive STAI kontrolü
    4) 50 km içi çakışan düğümlerde pik tekilleştirme
    """
    if df_400d_filtered.empty or not node_baselines:
        return {"count": 0, "anomalies": [], "evaluated_nodes": 0}

    df = df_400d_filtered.copy()
    if "ParsedDate" not in df.columns:
        time_col = "event_time_utc" if "event_time_utc" in df.columns else "timestamp"
        df["ParsedDate"] = pd.to_datetime(df[time_col])

    df = decluster_dataframe(df, "magnitude", "latitude", "longitude", "ParsedDate")
    df_sorted = df.sort_values("ParsedDate", ascending=True).reset_index(drop=True)

    ref_utc = now_utc or datetime.now(catalog_db.UTC_TZ).replace(tzinfo=None)
    eval_cutoff = ref_utc - timedelta(days=max_window_days)
    eval_df = df_sorted[df_sorted["ParsedDate"] >= eval_cutoff].reset_index(drop=True)

    if len(eval_df) < n_live:
        return {"count": 0, "anomalies": [], "evaluated_nodes": 0}

    coords_rad = np.radians(eval_df[["latitude", "longitude"]].to_numpy(dtype=np.float64))
    mags_all = eval_df["magnitude"].to_numpy(dtype=np.float64)
    mags_r_all = np.round(mags_all, 1)
    id_col = "event_id" if "event_id" in eval_df.columns else None
    ids_all = eval_df[id_col].astype(str).tolist() if id_col else [str(k) for k in range(len(eval_df))]
    locs_all = eval_df["location"].astype(str).tolist() if "location" in eval_df.columns else ["Türkiye"] * len(eval_df)

    node_items = list(node_baselines.items())
    node_coords_rad = np.radians(np.array([(float(m["lat"]), float(m["lon"])) for _, m in node_items], dtype=np.float64))
    tree = BallTree(coords_rad, metric="haversine")
    neighborhoods, dists = tree.query_radius(
        node_coords_rad, r=radius_km / EARTH_RADIUS_KM, return_distance=True, sort_results=False
    )

    candidates: list[dict] = []
    evaluated_nodes = 0

    for i, (node_key, meta) in enumerate(node_items):
        raw_idx = neighborhoods[i]
        if len(raw_idx) < n_live:
            continue

        order_time = np.argsort(raw_idx)
        idx_chron = raw_idx[order_time]
        mc_fixed = float(meta["mc"])

        idx_mc = idx_chron[mags_r_all[idx_chron] >= mc_fixed - 1e-9]
        if len(idx_mc) < n_live:
            continue

        evaluated_nodes += 1
        sub_idx = idx_mc[-n_live:]
        sub_mags = mags_all[sub_idx]

        b_live, sigma_live, n_v, sum_excess = calculate_b_aki_utsu(sub_mags, mc_fixed)
        if b_live is None or sigma_live is None or sum_excess <= 0.0:
            continue

        # b-positive tüm komşuluk zaman serisi üzerinde hesaplanır (daha geniş eşik hassasiyeti)
        b_pos, sigma_b_pos, _ = calculate_b_positive(mags_all[idx_chron[-max(n_live, 100):]], dm_min=0.2, min_diffs=25)
        window_days_span = round(
            (eval_df.iloc[int(sub_idx[-1])]["ParsedDate"] - eval_df.iloc[int(sub_idx[0])]["ParsedDate"]).total_seconds()
            / 86400.0,
            1,
        )

        b_baz = float(meta["b_baseline"])
        sigma_baz = float(meta["sigma_baseline"])
        sigma_nat = float(meta["sigma_natural"])

        z_denom = math.sqrt(sigma_live ** 2 + sigma_baz ** 2 + sigma_nat ** 2)
        z_score = (b_live - b_baz) / max(z_denom, 1e-6)

        beta_thresh = 0.8 * b_baz * math.log(10.0)
        p_drop = float(gamma_dist.cdf(beta_thresh, a=n_v, scale=1.0 / sum_excess))

        b_pos_baz = meta.get("b_pos_baseline")
        stai_suspect = bool(
            b_pos is not None
            and b_pos_baz is not None
            and (b_pos >= float(b_pos_baz) * 0.95)
            and (z_score <= -2.0 or p_drop >= 0.90)
        )

        if (z_score <= -3.0 or p_drop >= 0.97) and not stai_suspect:
            alert_level = "red"
        elif z_score <= -2.0 or p_drop >= 0.90:
            alert_level = "orange"
        else:
            alert_level = "yellow"

        # Haritada sadece anlamlı izlenen düğümleri (turuncu/kırmızı veya z <= -0.5) tut
        if alert_level == "yellow" and z_score > -0.5:
            continue

        stai_note = " [STAI uyarısı: b-positive düşüşü teyit etmiyor]" if stai_suspect else ""
        if alert_level == "red":
            user_note = (
                f"BELİRGİN b-DEĞERİ DÜŞÜŞÜ (İstatistiksel Gözlem — Düğüm: {node_key}): "
                f"Z={z_score:.2f}, Gamma P={p_drop*100:.1f}% "
                f"(Canlı b={b_live:.2f} ±{sigma_live:.2f}, Zemin b={b_baz:.2f}, Mc={mc_fixed:.1f}, "
                f"N={n_v} / {window_days_span:.0f}g){stai_note}. Deprem tahmini değildir."
            )
        elif alert_level == "orange":
            user_note = (
                f"ORTA DÜZEY b-DEĞERİ DÜŞÜŞÜ (İstatistiksel Gözlem — Düğüm: {node_key}): "
                f"Z={z_score:.2f}, Gamma P={p_drop*100:.1f}% "
                f"(Canlı b={b_live:.2f} ±{sigma_live:.2f}, Zemin b={b_baz:.2f}, Mc={mc_fixed:.1f}, "
                f"N={n_v} / {window_days_span:.0f}g){stai_note}. Deprem tahmini değildir."
            )
        else:
            user_note = (
                f"YAKIN İZLEME (İstatistiksel Gözlem — Düğüm: {node_key}): Hafif negatif Z-skoru "
                f"(Z={z_score:.2f}, b={b_live:.2f}, Zemin={b_baz:.2f}, Mc={mc_fixed:.1f}, N={n_v} / {window_days_span:.0f}g)."
            )

        nearest_pos = int(np.argmin(dists[i]))
        loc_name = str(meta.get("location_hint") or locs_all[int(raw_idx[nearest_pos])])

        candidates.append({
            "latitude": float(meta["lat"]),
            "longitude": float(meta["lon"]),
            "radius_km": float(radius_km),
            "alert_level": alert_level,
            "description": f"{b_live:.2f} ±{sigma_live:.2f}",
            "earthquake_count": int(n_v),
            "window_days_span": window_days_span,
            "max_magnitude": float(np.max(sub_mags)),
            "user_note": user_note,
            "location": loc_name,
            "grid_key": node_key,
            "baseline_confidence": "measured",
            "baseline": round(b_baz, 3),
            "mc_fixed": mc_fixed,
            "z_score": round(z_score, 2),
            "p_drop": round(p_drop, 4),
            "b_positive": round(b_pos, 3) if b_pos is not None else None,
            "stai_suspect": stai_suspect,
            "recent_event_ids": [ids_all[k] for k in sub_idx],
        })

    # 50 km içi pik tekilleştirme (şiddet derecesi -> en düşük Z-skoru öncelikli)
    severity_rank = {"red": 0, "orange": 1, "yellow": 2}
    candidates.sort(key=lambda c: (severity_rank[c["alert_level"]], c["z_score"]))

    selected: list[dict] = []
    for cand in candidates:
        if any(_haversine_km(cand["latitude"], cand["longitude"], s["latitude"], s["longitude"]) <= radius_km for s in selected):
            continue
        selected.append(cand)

    if selected:
        all_coords_rad = np.radians(df_sorted[["latitude", "longitude"]].to_numpy(dtype=np.float64))
        all_mags = df_sorted["magnitude"].to_numpy(dtype=np.float64)
        all_mags_r = np.round(all_mags, 1)
        all_dates = [
            pd.Timestamp(ts).tz_convert(catalog_db.UTC_TZ).tz_localize(None).to_pydatetime()
            if pd.Timestamp(ts).tzinfo is not None
            else pd.Timestamp(ts).to_pydatetime()
            for ts in df_sorted["ParsedDate"]
        ]
        all_tree = BallTree(all_coords_rad, metric="haversine")
        sel_coords_rad = np.radians(
            np.array([(float(c["latitude"]), float(c["longitude"])) for c in selected], dtype=np.float64)
        )
        sel_nbrs = all_tree.query_radius(sel_coords_rad, r=radius_km / EARTH_RADIUS_KM, sort_results=False)

        for idx_sel, cand in enumerate(selected):
            meta = node_baselines[cand["grid_key"]]
            mc_fixed = float(meta["mc"])
            b_baz = float(meta["b_baseline"])
            sigma_baz = float(meta["sigma_baseline"])
            sigma_nat = float(meta["sigma_natural"])
            beta_thresh = 0.8 * b_baz * math.log(10.0)

            idx_400 = np.sort(sel_nbrs[idx_sel])
            idx_mc_400 = idx_400[all_mags_r[idx_400] >= mc_fixed - 1e-9]

            onset_utc = ref_utc
            if len(idx_mc_400) >= n_live:
                onset_utc = all_dates[int(idx_mc_400[-1])]
                for end_pos in range(len(idx_mc_400), n_live - 1, -1):
                    sub = idx_mc_400[end_pos - n_live : end_pos]
                    t_start = all_dates[int(sub[0])]
                    t_end = all_dates[int(sub[-1])]
                    span_days = (t_end - t_start).total_seconds() / 86400.0
                    if span_days > max_window_days:
                        break
                    b_w, sig_w, nv_w, sum_exc_w = calculate_b_aki_utsu(all_mags[sub], mc_fixed)
                    if b_w is None or sig_w is None or sum_exc_w <= 0.0:
                        break
                    z_w = (b_w - b_baz) / max(math.sqrt(sig_w ** 2 + sigma_baz ** 2 + sigma_nat ** 2), 1e-6)
                    p_w = float(gamma_dist.cdf(beta_thresh, a=nv_w, scale=1.0 / sum_exc_w))
                    if z_w <= -0.5 or p_w >= 0.90:
                        onset_utc = t_end
                    else:
                        break

            onset_tr = onset_utc.replace(tzinfo=catalog_db.UTC_TZ).astimezone(catalog_db.TR_TZ)
            cand["observed_since_utc"] = onset_utc.strftime("%Y-%m-%dT%H:%M:%S")
            cand["observed_since_tr"] = onset_tr.strftime("%d.%m.%Y %H:%M")
            cand["observed_days"] = round(max(0.0, (ref_utc - onset_utc).total_seconds() / 86400.0), 1)

    return {
        "count": len(selected),
        "evaluated_nodes": evaluated_nodes,
        "anomalies": selected,
    }
