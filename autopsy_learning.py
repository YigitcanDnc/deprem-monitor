# -*- coding: utf-8 -*-
"""
Sismik Radar - Nedensel Deprem-Öncesi Otopsi & Canlı Öz-Öğrenme Motoru

- Her M >= 4.5 Türkiye sığ depremi için katı nedensellik (t < t_event) ilkesiyle
  deprem öncesi fiziksel sinyalleri ve ZMAP b-değeri davranışını analiz eder.
- Çevrimiçi Bayesci Lift (Molchan tabanlı) ile 7 fiziksel sinyalin ağırlıklarını
  yeni depremler geldikçe kendi kendine günceller.
- Son 400 günlük decluster edilmiş katalogla 0.25° zemin b-değerlerini
  Empirical Bayes shrinkage kullanarak adaptif olarak tazeler.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import math
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist
from sklearn.neighbors import BallTree

import catalog_db
import faz3_features
import seismic_engine

EARTH_RADIUS_KM = seismic_engine.EARTH_RADIUS_KM
DEFAULT_AUTOPSY_MIN_MAG = 4.5
DEFAULT_AUTOPSY_LOOKBACK_DAYS = 365
NATIONAL_B_PRIOR_FALLBACK = 0.8701

PRECURSOR_SIGNALS: tuple[tuple[str, str, str], ...] = (
    ("local_b_drop", "Yerel b-Değeri Düşüşü", "Z_yerel ≤ -1.5"),
    ("chronic_low_b", "Kronik Düşük b / Kilitli Fay", "Z_ulusal ≤ -1.5"),
    ("etas_foreshock", "Öncü Küme / ETAS Tetiklenmesi", "ETAS ≥ 1.2 veya 7g M≥3.5"),
    ("benioff_surge", "Benioff Gerinim Hızlanması", "Benioff oranı ≥ 1.0"),
    ("rate_acceleration", "Kısa Dönem Aktivite Hızlanması", "STA/LTA ≥ 1.8"),
    ("seismic_quiescence", "Sismik Sessizlik / Kilitlenme", "Sessizlik ≥ 3.0 veya STA/LTA ≤ 0.45"),
    ("mag_q90_shift", "Büyük Mikro-Deprem Kayması", "Q90 - Mc ≥ 1.1"),
)


def _haversine_km_vec(lat0: float, lon0: float, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    la0 = math.radians(lat0)
    lo0 = math.radians(lon0)
    la_r = np.radians(lats)
    lo_r = np.radians(lons)
    dlat = la_r - la0
    dlon = lo_r - lo0
    a = np.sin(dlat * 0.5) ** 2 + math.cos(la0) * np.cos(la_r) * (np.sin(dlon * 0.5) ** 2)
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def _prepare_catalog_df(df_catalog: pd.DataFrame) -> pd.DataFrame:
    if df_catalog.empty:
        out = df_catalog.copy()
        out["ParsedDate"] = pd.Series(dtype="datetime64[ns]")
        return out
    df = df_catalog.copy()
    df["ParsedDate"] = seismic_engine._ensure_naive_utc_series(df)
    for col in ("latitude", "longitude", "magnitude"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    if "depth" in df.columns:
        df["depth"] = pd.to_numeric(df["depth"], errors="coerce").fillna(0.0)
    else:
        df["depth"] = 0.0
    df = (
        df.dropna(subset=["ParsedDate", "latitude", "longitude", "magnitude"])
        .sort_values("ParsedDate", ascending=True)
        .reset_index(drop=True)
    )
    return df


def _find_nearest_baseline_node(
    lat: float,
    lon: float,
    node_baselines: dict[str, dict],
) -> tuple[Optional[str], dict]:
    if not node_baselines:
        return None, {
            "mc": 1.6,
            "b_baseline": NATIONAL_B_PRIOR_FALLBACK,
            "b_static": NATIONAL_B_PRIOR_FALLBACK,
            "b_prior": NATIONAL_B_PRIOR_FALLBACK,
            "sigma_baseline": 0.05,
            "sigma_natural": 0.10,
            "b_pos_baseline": None,
        }

    best_key: Optional[str] = None
    best_dist = float("inf")
    for key, meta in node_baselines.items():
        d = seismic_engine._haversine_km(lat, lon, float(meta["lat"]), float(meta["lon"]))
        if d < best_dist:
            best_dist = d
            best_key = key

    assert best_key is not None
    return best_key, node_baselines[best_key]


def evaluate_signal_flags(metrics: dict[str, Any]) -> dict[str, bool]:
    """Öncü fiziksel metriklerden 7 ikili sinyal bayrağını değerlendirir."""
    z_local = metrics.get("z_local")
    z_national = metrics.get("z_national")
    etas_log_ratio = float(metrics.get("etas_log_ratio") or 0.0)
    max_fore_7d = float(metrics.get("max_foreshock_mag_7d") or 0.0)
    benioff_ratio = float(metrics.get("benioff_ratio_30_180") or 0.0)
    sta_lta = float(metrics.get("sta_lta_30_180") or 0.0)
    quiescence = float(metrics.get("iet_quiescence_ratio") or 1.0)
    n_180d_mc = int(metrics.get("n_180d_mc") or 0)
    mag_q90_excess = float(metrics.get("mag_q90_excess") or 0.0)

    return {
        "local_b_drop": z_local is not None and float(z_local) <= -1.5,
        "chronic_low_b": z_national is not None and float(z_national) <= -1.5,
        "etas_foreshock": etas_log_ratio >= 1.2 or max_fore_7d >= 3.5,
        "benioff_surge": benioff_ratio >= 1.0,
        "rate_acceleration": sta_lta >= 1.8,
        "seismic_quiescence": quiescence >= 3.0 or (n_180d_mc >= 15 and sta_lta <= 0.45),
        "mag_q90_shift": mag_q90_excess >= 1.1,
    }


def _compute_composite_score(
    active_flags: dict[str, bool],
    learned_weights: Optional[dict[str, float]] = None,
) -> float:
    if not active_flags:
        return 0.0
    if learned_weights:
        total_w = sum(max(0.0, float(learned_weights.get(k, 0.0))) for k, _, _ in PRECURSOR_SIGNALS)
        if total_w > 0.0:
            score = sum(
                max(0.0, float(learned_weights.get(k, 0.0)))
                for k, is_on in active_flags.items()
                if is_on
            ) / total_w
            return round(min(1.0, max(0.0, score)), 4)
    n_total = len(PRECURSOR_SIGNALS)
    n_active = sum(1 for k, _, _ in PRECURSOR_SIGNALS if active_flags.get(k, False))
    return round(n_active / max(1, n_total), 4)


def _extract_cylinder_signals(
    cyl_400: pd.DataFrame,
    dt_eval: datetime,
    meta: dict,
    *,
    include_trajectory: bool = True,
) -> dict[str, Any]:
    """50 km silindir içindeki strictly causal (t < dt_eval) geçmiş veriden tüm ZMAP + Faz 3 sinyallerini üretir."""
    mc_fixed = float(meta.get("mc") or 1.6)
    b_baseline = float(meta.get("b_static", meta.get("b_baseline", NATIONAL_B_PRIOR_FALLBACK)))
    b_prior = float(meta.get("b_prior") or NATIONAL_B_PRIOR_FALLBACK)
    sigma_baz = float(meta.get("sigma_baseline") or 0.05)
    sigma_nat = float(meta.get("sigma_natural") or 0.08)
    b_pos_baz = meta.get("b_pos_baseline")

    t_eval_ts = pd.Timestamp(dt_eval)
    t_eval_sec = (t_eval_ts - pd.Timestamp("1970-01-01")).total_seconds()

    if cyl_400.empty:
        metrics: dict[str, Any] = {
            "b_live_60": None,
            "b_live_30": None,
            "b_baseline": round(b_baseline, 4),
            "b_prior": round(b_prior, 4),
            "mc_fixed": mc_fixed,
            "z_local": None,
            "z_national": None,
            "p_drop": None,
            "b_positive": None,
            "stai_suspect": False,
            "pre_alert_level": "insufficient",
            "etas_lambda": 0.0,
            "etas_log_ratio": 0.0,
            "sta_lta_30_180": 0.0,
            "benioff_ratio_30_180": 0.0,
            "iet_quiescence_ratio": 1.0,
            "iet_cv": 1.0,
            "mag_q90_excess": 0.0,
            "depth_shift_km": 0.0,
            "foreshock_count_24h": 0,
            "foreshock_count_7d": 0,
            "max_foreshock_mag_7d": 0.0,
            "n_180d_mc": 0,
            "n_declustered_180d_mc": 0,
            "recent_foreshocks_7d": [],
            "trajectory": [],
        }
        metrics["active_signals"] = evaluate_signal_flags(metrics)
        return metrics

    cutoff_24h = t_eval_ts - pd.Timedelta(hours=24)
    cutoff_7d = t_eval_ts - pd.Timedelta(days=7)
    cutoff_30d = t_eval_ts - pd.Timedelta(days=30)
    cutoff_180d = t_eval_ts - pd.Timedelta(days=180)

    fore_24h = int((cyl_400["ParsedDate"] >= cutoff_24h).sum())
    cyl_7d = cyl_400[cyl_400["ParsedDate"] >= cutoff_7d]
    fore_7d = int(len(cyl_7d))
    max_fore_7d = round(float(cyl_7d["magnitude"].max()), 1) if not cyl_7d.empty else 0.0

    recent_foreshocks: list[dict] = []
    if not cyl_7d.empty:
        top_7d = cyl_7d.sort_values(by=["magnitude", "ParsedDate"], ascending=[False, False]).head(3)
        for _, row in top_7d.iterrows():
            dt_r = pd.Timestamp(row["ParsedDate"]).to_pydatetime()
            tr_r = dt_r.replace(tzinfo=catalog_db.UTC_TZ).astimezone(catalog_db.TR_TZ)
            recent_foreshocks.append(
                {
                    "event_id": str(row.get("event_id") or ""),
                    "magnitude": round(float(row["magnitude"]), 1),
                    "depth": round(float(row.get("depth") or 0.0), 1),
                    "location": str(row.get("location") or "-"),
                    "event_time_utc": dt_r.strftime("%Y-%m-%dT%H:%M:%S"),
                    "timestamp": tr_r.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )

    cyl_30d = cyl_400[cyl_400["ParsedDate"] >= cutoff_30d]
    cyl_30_180 = cyl_400[(cyl_400["ParsedDate"] >= cutoff_180d) & (cyl_400["ParsedDate"] < cutoff_30d)]
    if len(cyl_30d) >= 3 and len(cyl_30_180) >= 3:
        depth_shift_km = round(float(cyl_30d["depth"].mean() - cyl_30_180["depth"].mean()), 2)
    else:
        depth_shift_km = 0.0

    cyl_times_sec = ((cyl_400["ParsedDate"] - pd.Timestamp("1970-01-01")).dt.total_seconds()).to_numpy(
        dtype=np.float64
    )
    cyl_mags = cyl_400["magnitude"].to_numpy(dtype=np.float64)
    cyl_mags_r = np.round(cyl_mags, 1)

    lanl = faz3_features.compute_lanl_window_features(
        cyl_times_sec,
        cyl_mags,
        t_eval_sec,
        mc=mc_fixed,
        assume_sorted=True,
    )
    n_180d_mc = int(
        np.sum((cyl_times_sec >= t_eval_sec - 180.0 * faz3_features.SECONDS_PER_DAY) & (cyl_mags_r >= mc_fixed - 1e-9))
    )
    n_400d_mc = int(np.sum(cyl_mags_r >= mc_fixed - 1e-9))
    bg_rate = faz3_features.compute_etas_bg_rate(n_400d_mc, 400.0)

    etas = faz3_features.compute_etas_triggering_intensity(
        cyl_times_sec,
        cyl_mags,
        t_eval_sec,
        mc=mc_fixed,
        bg_rate_per_day=bg_rate,
        assume_sorted=True,
    )

    decl_400 = seismic_engine.decluster_dataframe(
        cyl_400, "magnitude", "latitude", "longitude", "ParsedDate"
    )
    decl_180 = decl_400[decl_400["ParsedDate"] >= cutoff_180d]
    mags_180_all = decl_180["magnitude"].to_numpy(dtype=np.float64)
    valid_180 = mags_180_all[np.round(mags_180_all, 1) >= mc_fixed - 1e-9]
    n_decl_180_mc = int(len(valid_180))

    b_live_60: Optional[float] = None
    sig_60: Optional[float] = None
    n_v60 = 0
    sum_exc60 = 0.0
    if n_decl_180_mc >= 60:
        b_live_60, sig_60, n_v60, sum_exc60 = seismic_engine.calculate_b_aki_utsu(valid_180[-60:], mc_fixed)

    b_live_30: Optional[float] = None
    sig_30: Optional[float] = None
    if n_decl_180_mc >= 30:
        b_live_30, sig_30, _, _ = seismic_engine.calculate_b_aki_utsu(valid_180[-30:], mc_fixed)

    b_pos, _, _ = seismic_engine.calculate_b_positive(
        mags_180_all[-max(60, len(mags_180_all)) :], dm_min=0.2, min_diffs=25
    )

    b_eval, sig_eval = (b_live_60, sig_60) if b_live_60 is not None else (b_live_30, sig_30)
    z_local: Optional[float] = None
    z_national: Optional[float] = None
    if b_eval is not None and sig_eval is not None:
        z_local = round(
            (float(b_eval) - b_baseline) / max(math.sqrt(sig_eval**2 + sigma_baz**2 + sigma_nat**2), 1e-6),
            2,
        )
        z_national = round(
            (float(b_eval) - b_prior) / max(math.sqrt(sig_eval**2 + 0.03**2 + sigma_nat**2), 1e-6),
            2,
        )

    p_drop: Optional[float] = None
    if b_live_60 is not None and n_v60 > 0 and sum_exc60 > 0.0:
        beta_thresh = 0.8 * b_baseline * math.log(10.0)
        p_drop = round(float(gamma_dist.cdf(beta_thresh, a=n_v60, scale=1.0 / sum_exc60)), 4)

    stai_suspect = bool(
        b_pos is not None
        and b_pos_baz is not None
        and (b_pos >= float(b_pos_baz) * 0.95)
        and ((z_local is not None and z_local <= -2.0) or (p_drop is not None and p_drop >= 0.90))
    )

    if b_live_60 is None or z_local is None:
        pre_alert_level = "insufficient"
    elif ((z_local <= -3.0) or (p_drop is not None and p_drop >= 0.97)) and not stai_suspect:
        pre_alert_level = "red"
    elif (z_local <= -2.0) or (p_drop is not None and p_drop >= 0.90):
        pre_alert_level = "orange"
    elif z_local <= -0.5:
        pre_alert_level = "yellow"
    else:
        pre_alert_level = "normal"

    trajectory: list[dict] = []
    if include_trajectory:
        decl_times_sec = ((decl_400["ParsedDate"] - pd.Timestamp("1970-01-01")).dt.total_seconds()).to_numpy(
            dtype=np.float64
        )
        decl_mags = decl_400["magnitude"].to_numpy(dtype=np.float64)
        decl_mags_r = np.round(decl_mags, 1)
        sec_day = faz3_features.SECONDS_PER_DAY
        for off_days, lbl in ((30.0, "T-30g"), (7.0, "T-7g"), (1.0, "T-24s"), (0.0, "T-0")):
            t_snap = t_eval_sec - off_days * sec_day
            cnt_30 = int(np.sum((cyl_times_sec >= t_snap - 30.0 * sec_day) & (cyl_times_sec < t_snap)))
            mask_decl = (
                (decl_times_sec >= t_snap - 180.0 * sec_day)
                & (decl_times_sec < t_snap)
                & (decl_mags_r >= mc_fixed - 1e-9)
            )
            snap_valid = decl_mags[mask_decl]
            b_snap_val: Optional[float] = None
            if len(snap_valid) >= 20:
                b_s, _, _, _ = seismic_engine.calculate_b_aki_utsu(snap_valid[-60:], mc_fixed)
                if b_s is not None:
                    b_snap_val = round(float(b_s), 2)
            etas_snap = faz3_features.compute_etas_triggering_intensity(
                cyl_times_sec,
                cyl_mags,
                t_snap,
                mc=mc_fixed,
                bg_rate_per_day=bg_rate,
                assume_sorted=True,
            )
            trajectory.append(
                {
                    "label": lbl,
                    "count_30d": cnt_30,
                    "b_val": b_snap_val,
                    "etas_log_ratio": round(float(etas_snap["etas_log_ratio"]), 2),
                }
            )

    metrics = {
        "b_live_60": round(float(b_live_60), 3) if b_live_60 is not None else None,
        "b_live_30": round(float(b_live_30), 3) if b_live_30 is not None else None,
        "b_baseline": round(b_baseline, 4),
        "b_prior": round(b_prior, 4),
        "mc_fixed": mc_fixed,
        "z_local": z_local,
        "z_national": z_national,
        "p_drop": p_drop,
        "b_positive": round(float(b_pos), 3) if b_pos is not None else None,
        "stai_suspect": stai_suspect,
        "pre_alert_level": pre_alert_level,
        "etas_lambda": round(float(etas["etas_lambda"]), 3),
        "etas_log_ratio": round(float(etas["etas_log_ratio"]), 3),
        "sta_lta_30_180": round(float(lanl["sta_lta_30_180"]), 3),
        "benioff_ratio_30_180": round(float(lanl["benioff_ratio_30_180"]), 3),
        "iet_quiescence_ratio": round(float(lanl["iet_quiescence_ratio"]), 3),
        "iet_cv": round(float(lanl["iet_cv"]), 3),
        "mag_q90_excess": round(float(lanl["mag_q90_excess"]), 3),
        "depth_shift_km": depth_shift_km,
        "foreshock_count_24h": fore_24h,
        "foreshock_count_7d": fore_7d,
        "max_foreshock_mag_7d": max_fore_7d,
        "n_180d_mc": n_180d_mc,
        "n_declustered_180d_mc": n_decl_180_mc,
        "recent_foreshocks_7d": recent_foreshocks,
        "trajectory": trajectory,
    }
    metrics["active_signals"] = evaluate_signal_flags(metrics)
    return metrics


def _diagnose_mechanism(
    metrics: dict[str, Any],
    *,
    is_aftershock_cascade: bool,
    parent_magnitude: Optional[float],
) -> tuple[str, str]:
    if is_aftershock_cascade:
        pm = f"M{float(parent_magnitude):.1f}" if parent_magnitude is not None else "büyük"
        return (
            "aftershock_cascade",
            f"Daha önceki {pm} ana şokunun Uhrhammer artçı/kaskad penceresi içinde tetiklendi.",
        )

    pre_lvl = str(metrics.get("pre_alert_level") or "insufficient")
    if pre_lvl in ("red", "orange"):
        return (
            "b_drop_confirmed",
            "Deprem anında yerel ZMAP b-düşüşü eşiği aşılmıştı "
            "(48s/15 olay kalıcılık veya 72s soğuma penceresi nedeniyle bildirim gönderilmemiş olabilir).",
        )

    b_baz = metrics.get("b_baseline")
    b_prior = float(metrics.get("b_prior") or NATIONAL_B_PRIOR_FALLBACK)
    z_nat = metrics.get("z_national")
    z_loc = metrics.get("z_local")
    if b_baz is not None and float(b_baz) <= 0.76 and z_nat is not None and float(z_nat) <= -1.5:
        z_loc_str = f"{float(z_loc):.2f}" if z_loc is not None else "-"
        return (
            "chronic_low_b_masked",
            f"Kronik düşük b-zemin maskelemesi: Fayın yerel zemini zaten çok düşük "
            f"(b_baz={float(b_baz):.2f} vs TR={b_prior:.2f}); ulusal Z={float(z_nat):.2f} stres gösterirken "
            f"yerel Z={z_loc_str} eşik altında kaldı.",
        )

    etas_val = float(metrics.get("etas_log_ratio") or 0.0)
    fore_7d = int(metrics.get("foreshock_count_7d") or 0)
    max_fore = float(metrics.get("max_foreshock_mag_7d") or 0.0)
    if etas_val >= 1.2 or max_fore >= 3.5:
        return (
            "foreshock_etas_cascade",
            f"Kısa süreli öncü deprem / ETAS ivmelenmesi (7g: {fore_7d} olay, Max M{max_fore:.1f}, "
            f"ETAS={etas_val:.2f}); N=60 uzun pencere b-değeri düşmeden kırılma gelişti.",
        )

    q_ratio = float(metrics.get("iet_quiescence_ratio") or 1.0)
    sta_lta = float(metrics.get("sta_lta_30_180") or 0.0)
    n_180d_mc = int(metrics.get("n_180d_mc") or 0)
    if q_ratio >= 3.0 or (n_180d_mc >= 15 and sta_lta <= 0.45):
        return (
            "seismic_quiescence",
            f"Sismik sessizlik / kilitlenme (Sessizlik oranı={q_ratio:.1f}x, STA/LTA={sta_lta:.2f}); "
            "fay kırılma öncesi mikro-deprem üretimini yavaşlattı.",
        )

    ben_ratio = float(metrics.get("benioff_ratio_30_180") or 0.0)
    q90_exc = float(metrics.get("mag_q90_excess") or 0.0)
    if ben_ratio >= 1.0 or sta_lta >= 1.8 or q90_exc >= 1.1:
        return (
            "benioff_strain_surge",
            f"Son 30 günde Benioff gerinim / aktivite hızlanması (Benioff={ben_ratio:.2f}, "
            f"STA/LTA={sta_lta:.2f}, Q90-Mc={q90_exc:.2f}); Z-skoru -2.0 eşiğine inmedi.",
        )

    return (
        "silent_or_abrupt_rupture",
        "Katalog çözünürlüğünde belirgin öncü küme veya b-değeri düşüşü olmadan ani kırılma gerçekleşti.",
    )


def compute_event_autopsy(
    target_event: dict,
    df_catalog: pd.DataFrame,
    node_baselines: dict[str, dict],
    learned_weights: Optional[dict[str, float]] = None,
    *,
    catalog_prepared: bool = False,
) -> dict:
    """
    Tek bir M>=4.5 deprem için strictly causal (t < t_event) adli sismik otopsi üretir.
    Ana şokun kendisi ve ana şoktan sonraki hiçbir artçı hesaba dahil edilmez.
    """
    df_sorted = df_catalog if catalog_prepared else _prepare_catalog_df(df_catalog)

    raw_utc = str(target_event.get("event_time_utc") or target_event.get("timestamp_utc") or "").strip()
    dt_event = catalog_db._parse_utc_datetime(raw_utc)
    if dt_event is None and target_event.get("ParsedDate") is not None:
        dt_event = pd.Timestamp(target_event["ParsedDate"]).to_pydatetime()
    if dt_event is None:
        raise ValueError(f"Hedef olay için geçerli UTC zamanı bulunamadı: {target_event.get('event_id')}")

    ev_utc_str = dt_event.strftime("%Y-%m-%dT%H:%M:%S")
    ev_tr_str = str(
        target_event.get("event_time_tr")
        or target_event.get("timestamp")
        or dt_event.replace(tzinfo=catalog_db.UTC_TZ).astimezone(catalog_db.TR_TZ).strftime("%Y-%m-%d %H:%M:%S")
    )
    ev_lat = float(target_event["latitude"])
    ev_lon = float(target_event["longitude"])
    ev_depth = float(target_event.get("depth") or 0.0)
    ev_mag = float(target_event["magnitude"])
    ev_loc = str(target_event.get("location") or "Bilinmeyen Konum")
    ev_id = str(target_event["event_id"])

    # Katı nedensellik kesimi: YALNIZCA t < dt_event olayları
    t_event_ts = pd.Timestamp(dt_event)
    df_before = df_sorted[df_sorted["ParsedDate"] < t_event_ts] if not df_sorted.empty else df_sorted

    is_aftershock_cascade = False
    parent_event_id: Optional[str] = None
    parent_magnitude: Optional[float] = None
    cyl_400 = pd.DataFrame()

    if not df_before.empty:
        # 1. Uhrhammer (1986) artçı/kaskad kontrolü
        parent_df = df_before[df_before["magnitude"] > ev_mag + 1e-9]
        if not parent_df.empty:
            p_mags = parent_df["magnitude"].to_numpy(dtype=np.float64)
            p_lats = parent_df["latitude"].to_numpy(dtype=np.float64)
            p_lons = parent_df["longitude"].to_numpy(dtype=np.float64)
            p_dates = parent_df["ParsedDate"]
            dt_days = ((t_event_ts - p_dates).dt.total_seconds() / 86400.0).to_numpy(dtype=np.float64)
            t_win = np.exp(-2.87 + 1.235 * p_mags)
            r_win = np.exp(-1.024 + 0.804 * p_mags)
            p_dists = _haversine_km_vec(ev_lat, ev_lon, p_lats, p_lons)
            hits_mask = (dt_days > 0.0) & (dt_days <= t_win) & (p_dists <= r_win)
            if np.any(hits_mask):
                hit_rows = parent_df.iloc[np.flatnonzero(hits_mask)].sort_values(
                    by=["magnitude", "ParsedDate"], ascending=[False, False]
                )
                top_parent = hit_rows.iloc[0]
                is_aftershock_cascade = True
                parent_event_id = str(top_parent.get("event_id") or "") or None
                parent_magnitude = round(float(top_parent["magnitude"]), 1)

        # 2. 50 km silindir (son 400 gün)
        cutoff_400 = t_event_ts - pd.Timedelta(days=400)
        df_400_before = df_before[df_before["ParsedDate"] >= cutoff_400]
        if not df_400_before.empty:
            dists_400 = _haversine_km_vec(
                ev_lat,
                ev_lon,
                df_400_before["latitude"].to_numpy(dtype=np.float64),
                df_400_before["longitude"].to_numpy(dtype=np.float64),
            )
            cyl_400 = df_400_before.iloc[np.flatnonzero(dists_400 <= seismic_engine.DEFAULT_RADIUS_KM)].copy()

    nearest_key, meta = _find_nearest_baseline_node(ev_lat, ev_lon, node_baselines)
    metrics = _extract_cylinder_signals(cyl_400, dt_event, meta, include_trajectory=True)
    dominant_mechanism, missed_alert_reason = _diagnose_mechanism(
        metrics,
        is_aftershock_cascade=is_aftershock_cascade,
        parent_magnitude=parent_magnitude,
    )
    composite_score = _compute_composite_score(metrics["active_signals"], learned_weights)

    return {
        "event_id": ev_id,
        "event_time_utc": ev_utc_str,
        "event_time_tr": ev_tr_str,
        "timestamp": ev_tr_str,
        "timestamp_utc": ev_utc_str,
        "latitude": ev_lat,
        "longitude": ev_lon,
        "depth": ev_depth,
        "magnitude": ev_mag,
        "location": ev_loc,
        "nearest_node_key": nearest_key,
        "dominant_mechanism": dominant_mechanism,
        "missed_alert_reason": missed_alert_reason,
        "pre_alert_level": metrics["pre_alert_level"],
        "b_live_60": metrics["b_live_60"],
        "b_live_30": metrics["b_live_30"],
        "b_baseline": metrics["b_baseline"],
        "b_prior": metrics["b_prior"],
        "mc_fixed": metrics["mc_fixed"],
        "z_local": metrics["z_local"],
        "z_national": metrics["z_national"],
        "b_positive": metrics["b_positive"],
        "etas_log_ratio": metrics["etas_log_ratio"],
        "sta_lta_30_180": metrics["sta_lta_30_180"],
        "benioff_ratio_30_180": metrics["benioff_ratio_30_180"],
        "iet_quiescence_ratio": metrics["iet_quiescence_ratio"],
        "iet_cv": metrics["iet_cv"],
        "mag_q90_excess": metrics["mag_q90_excess"],
        "depth_shift_km": metrics["depth_shift_km"],
        "foreshock_count_24h": metrics["foreshock_count_24h"],
        "foreshock_count_7d": metrics["foreshock_count_7d"],
        "max_foreshock_mag_7d": metrics["max_foreshock_mag_7d"],
        "is_aftershock_cascade": is_aftershock_cascade,
        "parent_event_id": parent_event_id,
        "parent_magnitude": parent_magnitude,
        "composite_precursor_score": composite_score,
        "metrics": metrics,
        "ai_autopsy_text": None,
        "telegram_notified": False,
    }


def _sample_background_signal_rates(
    df_sorted: pd.DataFrame,
    node_baselines: dict[str, dict],
    ref_utc: datetime,
    *,
    max_nodes: int = 120,
) -> tuple[dict[str, int], int]:
    """Mevcut ZMAP düğümlerinden deterministik arka plan (baz oran tau) kontrol örneklemi üretir."""
    if df_sorted.empty or not node_baselines:
        return {k: 0 for k, _, _ in PRECURSOR_SIGNALS}, 0

    ref_ts = pd.Timestamp(ref_utc)
    cutoff_400 = ref_ts - pd.Timedelta(days=400)
    df_400 = df_sorted[(df_sorted["ParsedDate"] >= cutoff_400) & (df_sorted["ParsedDate"] < ref_ts)]
    if df_400.empty:
        return {k: 0 for k, _, _ in PRECURSOR_SIGNALS}, 0

    sorted_keys = sorted(node_baselines.keys())
    if len(sorted_keys) > max_nodes:
        step = max(1, len(sorted_keys) // max_nodes)
        sampled_keys = sorted_keys[::step][:max_nodes]
    else:
        sampled_keys = sorted_keys

    coords_rad = np.radians(df_400[["latitude", "longitude"]].to_numpy(dtype=np.float64))
    node_coords_rad = np.radians(
        np.array([(float(node_baselines[k]["lat"]), float(node_baselines[k]["lon"])) for k in sampled_keys], dtype=np.float64)
    )
    tree = BallTree(coords_rad, metric="haversine")
    nbrs = tree.query_radius(node_coords_rad, r=seismic_engine.DEFAULT_RADIUS_KM / EARTH_RADIUS_KM, sort_results=False)

    bg_hits = {k: 0 for k, _, _ in PRECURSOR_SIGNALS}
    n_controls = 0
    for idx_n, node_key in enumerate(sampled_keys):
        raw_idx = np.sort(nbrs[idx_n])
        if len(raw_idx) == 0:
            continue
        cyl = df_400.iloc[raw_idx]
        sig_metrics = _extract_cylinder_signals(cyl, ref_utc, node_baselines[node_key], include_trajectory=False)
        flags = sig_metrics["active_signals"]
        n_controls += 1
        for sig_key, is_on in flags.items():
            if is_on:
                bg_hits[sig_key] += 1

    return bg_hits, n_controls


def update_learned_weights(
    conn,
    df_catalog: pd.DataFrame,
    node_baselines: dict[str, dict],
    *,
    now_utc: Optional[datetime] = None,
    catalog_prepared: bool = False,
) -> list[dict]:
    """Kayıtlı otopsiler ve arka plan düğüm baz oranlarıyla 7 sinyalin Molchan Lift ağırlıklarını günceller."""
    all_autopsies = catalog_db.get_event_autopsies(conn, limit=1000, min_mag=0.0)
    if not all_autopsies:
        return []

    df_sorted = df_catalog if catalog_prepared else _prepare_catalog_df(df_catalog)
    ref_utc = now_utc or datetime.now(catalog_db.UTC_TZ).replace(tzinfo=None)

    independent = [a for a in all_autopsies if not a.get("is_aftershock_cascade")]
    eval_events = independent if len(independent) >= 3 or not (len(all_autopsies) > len(independent)) else all_autopsies
    if not eval_events:
        eval_events = all_autopsies

    n_events = len(eval_events)
    bg_hits, n_controls = _sample_background_signal_rates(df_sorted, node_baselines, ref_utc)

    now_str = ref_utc.strftime("%Y-%m-%dT%H:%M:%S")
    rows: list[dict] = []
    raw_weights: list[float] = []

    for sig_key, label_tr, threshold_desc in PRECURSOR_SIGNALS:
        hits = 0
        for ev in eval_events:
            flags = (ev.get("metrics") or {}).get("active_signals")
            if not isinstance(flags, dict):
                flags = evaluate_signal_flags(ev)
            if flags.get(sig_key):
                hits += 1

        hit_rate = (hits + 0.5) / (n_events + 1.0)
        bg_rate = (bg_hits.get(sig_key, 0) + 1.0) / (max(n_controls, 0) + 2.0)
        lift = hit_rate / max(bg_rate, 0.01)
        molchan_skill = hit_rate - bg_rate
        raw_w = max(0.0, math.log(max(lift, 1.0)))
        raw_weights.append(raw_w)

        rows.append(
            {
                "signal_key": sig_key,
                "label_tr": label_tr,
                "threshold_desc": threshold_desc,
                "hit_count": hits,
                "total_mainshocks": n_events,
                "hit_rate": round(hit_rate, 4),
                "bg_rate": round(bg_rate, 4),
                "lift": round(lift, 3),
                "molchan_skill": round(molchan_skill, 4),
                "learned_weight": 0.0,
                "updated_at_utc": now_str,
            }
        )

    total_raw = sum(raw_weights)
    if total_raw > 0.0:
        for row, rw in zip(rows, raw_weights):
            row["learned_weight"] = round(rw / total_raw, 4)
    else:
        uniform = round(1.0 / len(rows), 4)
        for row in rows:
            row["learned_weight"] = uniform

    rows.sort(key=lambda r: (-r["learned_weight"], -r["lift"], r["signal_key"]))
    catalog_db.save_learned_signal_weights(conn, rows)
    return rows


def refresh_adaptive_baselines(
    conn,
    node_baselines: dict[str, dict],
    *,
    min_catalog_events: int = 500,
    shrink_k: float = 200.0,
    radius_km: float = seismic_engine.DEFAULT_RADIUS_KM,
    now_utc: Optional[datetime] = None,
) -> dict[str, Any]:
    """Son 400 günlük decluster edilmiş katalogla 0.25° düğüm b-zeminlerini Empirical Bayes ile yeniler."""
    if not node_baselines:
        return {"updated_nodes": 0, "skipped_reason": "no_baselines"}

    df_400 = catalog_db.get_analysis_dataframe(
        conn, days=400, polygon_only=True, shallow_only=True
    )
    if len(df_400) < int(min_catalog_events):
        return {"updated_nodes": 0, "skipped_reason": "insufficient_catalog", "catalog_rows": len(df_400)}

    df_400 = _prepare_catalog_df(df_400)
    decl_400 = seismic_engine.decluster_dataframe(
        df_400, "magnitude", "latitude", "longitude", "ParsedDate"
    )
    if decl_400.empty:
        return {"updated_nodes": 0, "skipped_reason": "empty_after_declustering"}

    coords_rad = np.radians(decl_400[["latitude", "longitude"]].to_numpy(dtype=np.float64))
    mags_all = decl_400["magnitude"].to_numpy(dtype=np.float64)
    mags_r_all = np.round(mags_all, 1)

    node_items = list(node_baselines.items())
    node_coords_rad = np.radians(
        np.array([(float(m["lat"]), float(m["lon"])) for _, m in node_items], dtype=np.float64)
    )
    tree = BallTree(coords_rad, metric="haversine")
    nbrs = tree.query_radius(node_coords_rad, r=float(radius_km) / EARTH_RADIUS_KM, sort_results=False)

    ref_utc = now_utc or datetime.now(catalog_db.UTC_TZ).replace(tzinfo=None)
    now_str = ref_utc.strftime("%Y-%m-%dT%H:%M:%S")
    rows: list[dict] = []

    for idx_n, (node_key, meta) in enumerate(node_items):
        raw_idx = np.sort(nbrs[idx_n])
        if len(raw_idx) < 60:
            continue
        node_mags = mags_all[raw_idx]
        mc_node = float(meta["mc"])
        valid_mags = node_mags[mags_r_all[raw_idx] >= mc_node - 1e-9]
        n_v = int(len(valid_mags))
        if n_v < 60:
            continue

        b_roll, _, _, _ = seismic_engine.calculate_b_aki_utsu(valid_mags, mc_node)
        if b_roll is None:
            continue
        mc_roll = seismic_engine.estimate_mc_gft95(node_mags, min_events=30)

        b_static = float(meta.get("b_static", meta["b_baseline"]))
        b_adaptive = round((float(shrink_k) * b_static + n_v * float(b_roll)) / (float(shrink_k) + n_v), 4)

        meta["b_static"] = b_static
        meta["b_baseline"] = b_adaptive

        rows.append(
            {
                "node_key": node_key,
                "b_static": round(b_static, 4),
                "b_rolling_400d": round(float(b_roll), 4),
                "b_adaptive": b_adaptive,
                "mc_rolling": round(float(mc_roll), 1) if mc_roll is not None else None,
                "n_400d": n_v,
                "updated_at_utc": now_str,
            }
        )

    if rows:
        catalog_db.save_adaptive_baselines(conn, rows)

    return {"updated_nodes": len(rows), "updated_at_utc": now_str}


def run_incremental_autopsy_and_learning(
    conn,
    node_baselines: dict[str, dict],
    *,
    min_mag: float = DEFAULT_AUTOPSY_MIN_MAG,
    lookback_days: int = DEFAULT_AUTOPSY_LOOKBACK_DAYS,
    now_utc: Optional[datetime] = None,
) -> dict[str, Any]:
    """
    Henüz otopsisi yapılmamış M>=min_mag depremler için katı nedensel otopsi çalıştırır
    ve değişiklik varsa öğrenilmiş sinyal ağırlıklarını günceller.
    """
    candidates = catalog_db.get_candidate_events_for_autopsy(
        conn, min_mag=min_mag, lookback_days=lookback_days
    )
    existing_weights = catalog_db.get_learned_signal_weights(conn)
    existing_stats = catalog_db.get_autopsy_summary_stats(conn)

    if not candidates and (existing_weights or existing_stats["total_autopsies"] == 0):
        return {
            "new_autopsies": [],
            "total_autopsies": existing_stats["total_autopsies"],
            "weights": existing_weights,
        }

    df_raw = catalog_db.get_analysis_dataframe(
        conn,
        days=int(lookback_days) + 400,
        polygon_only=True,
        shallow_only=True,
    )
    df_sorted = _prepare_catalog_df(df_raw)
    weight_map = {w["signal_key"]: float(w["learned_weight"]) for w in existing_weights}

    new_records: list[dict] = []
    for ev in candidates:
        record = compute_event_autopsy(
            ev,
            df_sorted,
            node_baselines,
            learned_weights=weight_map,
            catalog_prepared=True,
        )
        catalog_db.upsert_event_autopsy(conn, record)
        new_records.append(record)

    weights = update_learned_weights(
        conn,
        df_sorted,
        node_baselines,
        now_utc=now_utc,
        catalog_prepared=True,
    )
    updated_weight_map = {w["signal_key"]: float(w["learned_weight"]) for w in weights}
    if updated_weight_map and new_records:
        for rec in new_records:
            rec["composite_precursor_score"] = _compute_composite_score(
                rec["metrics"]["active_signals"], updated_weight_map
            )
            catalog_db.upsert_event_autopsy(conn, rec)

    stats = catalog_db.get_autopsy_summary_stats(conn)
    return {
        "new_autopsies": new_records,
        "total_autopsies": stats["total_autopsies"],
        "weights": weights,
    }
