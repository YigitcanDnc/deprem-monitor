# -*- coding: utf-8 -*-
"""
Sismik Radar - Faz 3 Nedensel LANL Özellik Mühendisliği ve ETAS Tetiklenme Yoğunluğu

Tüm fonksiyonlar sıkı nedensellik (strictly causal) ilkesiyle yalnızca t < t_eval
geçmiş olay dizileri üzerinde çalışır ve gelecekten sızıntı (data leakage) içermez.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np
import pandas as pd

SECONDS_PER_DAY = 86400.0


def compute_benioff_strain(mags: np.ndarray | list[float]) -> float:
    """Büyüklük dizisinden kümülatif Benioff gerinimi proxy'si (sum 10^(0.75 * M)) hesaplar."""
    arr = np.asarray(mags, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return 0.0
    return float(np.sum(np.power(10.0, 0.75 * valid)))


def _slice_causal_window(
    times_sec: np.ndarray,
    mags: np.ndarray,
    t_start_sec: float,
    t_end_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    """[t_start_sec, t_end_sec) aralığındaki olayları sıralı diziden O(log N) ile keser."""
    if len(times_sec) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    i0 = int(np.searchsorted(times_sec, t_start_sec, side="left"))
    i1 = int(np.searchsorted(times_sec, t_end_sec, side="left"))
    if i1 <= i0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return times_sec[i0:i1], mags[i0:i1]


def compute_lanl_window_features(
    times_sec: np.ndarray,
    mags: np.ndarray,
    t_eval_sec: float,
    mc: float,
    short_days: float = 30.0,
    long_days: float = 180.0,
    assume_sorted: bool = False,
) -> dict[str, float]:
    """
    LANL zaman-serisi yaklaşımından uyarlanan çoklu pencere sismik özelliklerini çıkarır:
    - benioff_30d, benioff_180d, benioff_ratio_30_180 (günlük Benioff hızı oranı, log1p)
    - sta_lta_30_180 (kısa/uzun olay hızı oranı, STA/LTA)
    - iet_cv (olaylar arası süre değişim katsayısı = std/mean)
    - iet_quiescence_ratio (son olaydan geçen süre / medyan olaylar arası süre)
    - mag_q90_excess (90. yüzdelik büyüklük - Mc)
    """
    t_arr = np.asarray(times_sec, dtype=np.float64)
    m_arr = np.asarray(mags, dtype=np.float64)
    if not assume_sorted and t_arr.size > 1 and np.any(np.diff(t_arr) < 0):
        order = np.argsort(t_arr)
        t_arr = t_arr[order]
        m_arr = m_arr[order]

    t_long_start = float(t_eval_sec) - float(long_days) * SECONDS_PER_DAY
    t_short_start = float(t_eval_sec) - float(short_days) * SECONDS_PER_DAY
    w_times, w_mags = _slice_causal_window(t_arr, m_arr, t_long_start, float(t_eval_sec))

    mc_mask = w_mags >= float(mc) - 1e-9
    t_mc = w_times[mc_mask]
    m_mc = w_mags[mc_mask]
    n_long = int(t_mc.size)

    if n_long == 0:
        return {
            "benioff_30d": 0.0,
            "benioff_180d": 0.0,
            "benioff_ratio_30_180": 0.0,
            "sta_lta_30_180": 0.0,
            "iet_cv": 1.0,
            "iet_quiescence_ratio": 1.0,
            "mag_q90_excess": 0.0,
        }

    short_mask = t_mc >= t_short_start
    m_short = m_mc[short_mask]
    n_short = int(m_short.size)

    benioff_180 = compute_benioff_strain(m_mc)
    benioff_30 = compute_benioff_strain(m_short)

    rate_b_short = benioff_30 / max(float(short_days), 1e-6)
    rate_b_long = benioff_180 / max(float(long_days), 1e-6)
    benioff_ratio = math.log1p(rate_b_short / rate_b_long) if rate_b_long > 0.0 else 0.0

    rate_n_short = n_short / max(float(short_days), 1e-6)
    rate_n_long = n_long / max(float(long_days), 1e-6)
    sta_lta = rate_n_short / max(rate_n_long, 1e-6)

    if n_long >= 4:
        dts = np.diff(t_mc)
        mean_dt = float(np.mean(dts))
        iet_cv = float(np.std(dts) / mean_dt) if mean_dt > 0.0 else 1.0
    else:
        dts = np.diff(t_mc) if n_long >= 2 else np.empty(0, dtype=np.float64)
        iet_cv = 1.0

    if dts.size >= 1:
        med_dt = max(float(np.median(dts)), 1.0)
        elapsed = max(0.0, float(t_eval_sec) - float(t_mc[-1]))
        quiescence = min(20.0, elapsed / med_dt)
    else:
        quiescence = 1.0

    q90_excess = max(0.0, float(np.percentile(m_mc, 90)) - float(mc))

    return {
        "benioff_30d": round(benioff_30, 4),
        "benioff_180d": round(benioff_180, 4),
        "benioff_ratio_30_180": float(benioff_ratio),
        "sta_lta_30_180": float(sta_lta),
        "iet_cv": float(iet_cv),
        "iet_quiescence_ratio": float(quiescence),
        "mag_q90_excess": float(q90_excess),
    }


def compute_etas_bg_rate(n_events_mc: int, span_days: float, floor: float = 0.05) -> float:
    """ETAS tetiklenme oranı normalizasyonu için tabanlı arka plan günlük olay hızı."""
    return max(float(n_events_mc) / max(float(span_days), 1.0), float(floor))


def compute_etas_triggering_intensity(
    raw_times_sec: np.ndarray,
    raw_mags: np.ndarray,
    t_eval_sec: float,
    mc: float,
    bg_rate_per_day: float,
    alpha: float = 0.8,
    p: float = 1.1,
    c_days: float = 0.05,
    lookback_days: float = 180.0,
    assume_sorted: bool = False,
) -> dict[str, float]:
    """
    Ham sığ olaylar üzerinde Omori-Utsu + Utsu verimlilik çekirdeğiyle
    nedensel ETAS tetiklenme yoğunluğunu (lambda_trig) hesaplar:
        lambda_trig = sum(10^(alpha * (M_i - M_c)) * ((dt_days + c) / c)^(-p))
    """
    t_arr = np.asarray(raw_times_sec, dtype=np.float64)
    m_arr = np.asarray(raw_mags, dtype=np.float64)
    if not assume_sorted and t_arr.size > 1 and np.any(np.diff(t_arr) < 0):
        order = np.argsort(t_arr)
        t_arr = t_arr[order]
        m_arr = m_arr[order]

    t_start = float(t_eval_sec) - float(lookback_days) * SECONDS_PER_DAY
    w_times, w_mags = _slice_causal_window(t_arr, m_arr, t_start, float(t_eval_sec))

    mask = np.isfinite(w_mags) & np.isfinite(w_times) & (w_mags >= float(mc) - 1e-9)
    if not np.any(mask):
        return {"etas_lambda": 0.0, "etas_log_ratio": 0.0}

    t_ev = w_times[mask]
    m_ev = w_mags[mask]
    dt_days = np.maximum(0.0, (float(t_eval_sec) - t_ev) / SECONDS_PER_DAY)

    prod = np.power(10.0, float(alpha) * (m_ev - float(mc)))
    omori = np.power((dt_days + float(c_days)) / float(c_days), -float(p))
    lam_trig = float(np.sum(prod * omori))
    log_ratio = math.log1p(lam_trig / max(float(bg_rate_per_day), 1e-4))
    return {
        "etas_lambda": lam_trig,
        "etas_log_ratio": float(log_ratio),
    }


def compute_rank_ensemble_score(
    df: pd.DataFrame,
    feature_specs: Iterable[tuple[str, float]],
    group_col: Optional[str] = "step_idx",
) -> np.ndarray:
    """
    Zaman adımı içinde nedensel/kesitsel yüzdelik sıra (percentile rank) bileşimi üretir.
    Negatif ağırlık verilen özellikler (ör. z_score: -1.0) düşük değerde yüksek skor alır.
    """
    specs = [(col, float(w)) for col, w in feature_specs if float(w) != 0.0 and col in df.columns]
    n = len(df)
    if n == 0 or not specs:
        return np.zeros(n, dtype=np.float64)

    use_group = bool(group_col and group_col in df.columns)
    total_weight = sum(abs(w) for _, w in specs)
    acc = np.zeros(n, dtype=np.float64)

    for col, weight in specs:
        sign = 1.0 if weight >= 0.0 else -1.0
        vals = pd.to_numeric(df[col], errors="coerce") * sign
        if use_group:
            ranks = vals.groupby(df[group_col]).rank(pct=True, method="average", na_option="keep")
        else:
            ranks = vals.rank(pct=True, method="average", na_option="keep")
        acc += abs(weight) * ranks.fillna(0.5).to_numpy(dtype=np.float64)

    return acc / max(total_weight, 1e-9)
