# -*- coding: utf-8 -*-
"""
Sismik Radar - Faz 3 Nedensel LANL Özellik Mühendisliği & ETAS Molchan Backtest

Özellikler:
- Strictly causal (t < t_eval) olarak catalog_db, seismic_engine ve run_faz2_backtest
  altyapısını yeniden kullanır.
- Canlı motorla uyumlu N_live = 60 / 180 gün penceresi üzerinde:
  * Faz 2 Z-skoru ve Gamma p_drop
  * Boş modeller: Naif M >= 4.0 (30g) ve Salt Aktivite (N_live >= 60)
  * LANL çoklu pencere özellikleri: benioff_ratio_30_180, sta_lta_30_180, iet_cv,
    iet_quiescence_ratio, mag_q90_excess
  * ETAS Omori-Utsu tetiklenme yoğunluğu: etas_log_ratio
  * Faz 3 Nedensel Sıra-Topluluğu (faz3_rank_score)
  * Sıkı Nedensel Genişleyen Pencere Lojistik Regresyon (faz3_ml_prob)
- Pencere bazlı (Aktif & Tüm TR) ve Olay bazlı (Event-Level Silindir Birliği)
  Molchan AUC, Area Skill (0.5 - AUC) ve eşleşmiş-tau (0.05, 0.10, 0.20, 0.30)
  kıyaslamalarını üretir -> research/outputs/faz3_molchan_report.md & .json
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import gammainc
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import BallTree
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import faz3_features  # noqa: E402
import seismic_engine  # noqa: E402
from scripts import run_faz2_backtest as faz2  # noqa: E402

RADIUS_KM = seismic_engine.DEFAULT_RADIUS_KM
N_LIVE = seismic_engine.DEFAULT_N_LIVE
MAX_WINDOW_DAYS = seismic_engine.DEFAULT_MAX_WINDOW_DAYS
STEP_DAYS = faz2.STEP_DAYS
LOOKAHEAD_DAYS = faz2.LOOKAHEAD_DAYS
BASELINE_REFRESH_DAYS = 90
ML_REFRESH_DAYS = 90
ML_MIN_LABELED_DAYS = 120
SECONDS_PER_DAY = faz3_features.SECONDS_PER_DAY

ML_FEATURES = [
    "neg_z",
    "etas_log_ratio",
    "sta_lta_30_180",
    "benioff_ratio_30_180",
    "iet_cv",
    "iet_quiescence_ratio",
    "mag_q90_excess",
]

RANK_ENSEMBLE_SPECS = [
    ("z_score", -1.0),
    ("etas_log_ratio", 1.0),
    ("sta_lta_30_180", 1.0),
    ("benioff_ratio_30_180", 1.0),
    ("iet_cv", 0.5),
]


def _to_unix_sec(ts_series: pd.Series) -> np.ndarray:
    dt64 = ts_series.to_numpy(dtype="datetime64[s]")
    return dt64.astype(np.int64).astype(np.float64)


def _compute_score_molchan_curve(
    scores: np.ndarray,
    targets: np.ndarray,
    n_months: float,
    valid_mask: np.ndarray | None = None,
    higher_is_alarm: bool = True,
    n_grid: int = 60,
) -> tuple[float, float, list[dict]]:
    """Verilen skor dizisi için pencere bazlı Molchan eğrisi, AUC ve eşleşmiş-tau noktaları döndürür."""
    if valid_mask is None:
        valid_mask = np.isfinite(scores)
    else:
        valid_mask = valid_mask & np.isfinite(scores)

    n_total = len(scores)
    n_targets = int(targets.sum())
    valid_scores = scores[valid_mask]
    if n_total == 0 or n_targets == 0 or len(valid_scores) == 0:
        return 0.5, 0.0, []

    q_grid = np.linspace(0.995, 0.01, n_grid)
    if higher_is_alarm:
        thresholds = np.unique(np.quantile(valid_scores, q_grid))[::-1]
    else:
        thresholds = np.unique(np.quantile(valid_scores, 1.0 - q_grid))

    taus: list[float] = []
    nus: list[float] = []
    points: list[dict] = []

    for thr in thresholds:
        alarm = valid_mask & ((scores >= thr) if higher_is_alarm else (scores <= thr))
        m = faz2.eval_alarm_metrics(alarm, targets, n_months)
        m["threshold"] = round(float(thr), 5)
        taus.append(m["tau"])
        nus.append(m["nu"])
        points.append(m)

    # Eğer valid_mask tüm evreni kapsamıyorsa (ör. Aktif düğümler Tüm TR içinde), tüm valid_mask noktasını da ekle
    if not np.all(valid_mask):
        m_full = faz2.eval_alarm_metrics(valid_mask, targets, n_months)
        m_full["threshold"] = None
        taus.append(m_full["tau"])
        nus.append(m_full["nu"])
        points.append(m_full)

    auc, area_skill = faz2.compute_molchan_auc(taus, nus)
    return auc, area_skill, points


def _pick_matched_tau_points(
    points: list[dict],
    target_taus: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30),
    tau_key: str = "tau",
) -> dict[str, dict]:
    if not points:
        return {}
    out: dict[str, dict] = {}
    for t_target in target_taus:
        best = min(points, key=lambda p: abs(float(p[tau_key]) - t_target))
        out[f"{t_target:.2f}"] = best
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Faz 3 LANL + ETAS Nedensel Molchan Backtest")
    parser.add_argument("--db", default=None, help="SQLite veritabanı yolu (varsayılan: data/sismik_radar.db)")
    parser.add_argument("--out-dir", default=os.path.join("research", "outputs"), help="Çıktı dizini")
    parser.add_argument("--start-date", default="2021-01-01", help="Pseudo-prospektif test başlangıç tarihi")
    args = parser.parse_args()

    t_wall_start = time.monotonic()
    os.makedirs(args.out_dir, exist_ok=True)

    print("1/6 Katalog yükleniyor (Türkiye poligonu + sığ <= 40 km + doğal olaylar)...", flush=True)
    raw_df = faz2.load_filtered_catalog(args.db, since_utc="2012-01-01T00:00:00")
    if raw_df.empty:
        raise RuntimeError("Veritabanında filtrelenmiş AFAD olayı bulunamadı.")
    print(f"    Ham filtreli olay: {len(raw_df):,} ({raw_df['ParsedDate'].min()} -> {raw_df['ParsedDate'].max()})", flush=True)

    print("2/6 Forward-only Uhrhammer (1986) artçı temizliği çalıştırılıyor...", flush=True)
    ms_df = seismic_engine.decluster_dataframe(raw_df, "magnitude", "latitude", "longitude", "ParsedDate")
    ms_df = ms_df.sort_values("ParsedDate", ascending=True).reset_index(drop=True)
    print(f"    Bağımsız ana şok sayısı: {len(ms_df):,} (%{100.0 * len(ms_df) / len(raw_df):.1f})", flush=True)

    nodes = seismic_engine.generate_turkey_nodes_025()
    node_coords_rad = np.radians(np.array([(n[0], n[1]) for n in nodes], dtype=np.float64))
    node_tree = BallTree(node_coords_rad, metric="haversine")
    node_nbr_nodes = node_tree.query_radius(node_coords_rad, r=RADIUS_KM / seismic_engine.EARTH_RADIUS_KM)

    raw_coords_rad = np.radians(raw_df[["latitude", "longitude"]].to_numpy(dtype=np.float64))
    raw_tree = BallTree(raw_coords_rad, metric="haversine")
    raw_nbrs = raw_tree.query_radius(node_coords_rad, r=RADIUS_KM / seismic_engine.EARTH_RADIUS_KM)

    ms_coords_rad = np.radians(ms_df[["latitude", "longitude"]].to_numpy(dtype=np.float64))
    ms_tree = BallTree(ms_coords_rad, metric="haversine")
    ms_nbrs = ms_tree.query_radius(node_coords_rad, r=RADIUS_KM / seismic_engine.EARTH_RADIUS_KM)

    raw_times = raw_df["ParsedDate"].to_numpy(dtype="datetime64[ns]")
    raw_times_sec = _to_unix_sec(raw_df["ParsedDate"])
    raw_mags = raw_df["magnitude"].to_numpy(dtype=np.float64)

    ms_times = ms_df["ParsedDate"].to_numpy(dtype="datetime64[ns]")
    ms_times_sec = _to_unix_sec(ms_df["ParsedDate"])
    ms_mags = ms_df["magnitude"].to_numpy(dtype=np.float64)

    raw_times_by_node: list[np.ndarray] = []
    raw_sec_by_node: list[np.ndarray] = []
    raw_mags_by_node: list[np.ndarray] = []
    ms_times_by_node: list[np.ndarray] = []
    ms_sec_by_node: list[np.ndarray] = []
    ms_mags_by_node: list[np.ndarray] = []

    for i in range(len(nodes)):
        r_idx = np.sort(raw_nbrs[i])
        raw_times_by_node.append(raw_times[r_idx])
        raw_sec_by_node.append(raw_times_sec[r_idx])
        raw_mags_by_node.append(raw_mags[r_idx])

        m_idx = np.sort(ms_nbrs[i])
        ms_times_by_node.append(ms_times[m_idx])
        ms_sec_by_node.append(ms_times_sec[m_idx])
        ms_mags_by_node.append(ms_mags[m_idx])

    max_raw_dt = raw_df["ParsedDate"].max().to_pydatetime()
    end_eval_dt = max_raw_dt - timedelta(days=LOOKAHEAD_DAYS)
    eval_dates = pd.date_range(args.start_date, end_eval_dt, freq=f"{STEP_DAYS}D")
    n_months = max(1.0, (eval_dates[-1] - eval_dates[0]).days / 30.4375)

    test_end_ts = pd.Timestamp(eval_dates[-1]) + pd.Timedelta(days=LOOKAHEAD_DAYS)
    target_events_df = ms_df[
        (ms_df["ParsedDate"] >= pd.Timestamp(args.start_date))
        & (ms_df["ParsedDate"] <= test_end_ts)
        & (ms_df["magnitude"] >= 5.0 - 1e-9)
    ].copy().reset_index(drop=True)

    print(
        f"3/6 Nedensel zeminler ve LANL + ETAS pencere taraması: {len(nodes)} düğüm, "
        f"{len(eval_dates)} adım ({n_months:.1f} ay), N_live={N_LIVE}, "
        f"{len(target_events_df)} bağımsız M>=5.0...",
        flush=True,
    )

    t_b0 = time.monotonic()
    refresh_snapshots: list[dict[int, dict]] = []
    step_to_refresh: list[int] = []
    last_refresh_dt: pd.Timestamp | None = None
    qualifying_nodes: set[int] = set()
    for t_eval in eval_dates:
        if last_refresh_dt is None or (t_eval - last_refresh_dt).days >= BASELINE_REFRESH_DAYS:
            t64 = np.datetime64(t_eval.to_datetime64())
            snap = faz2.compute_causal_baselines(nodes, ms_times_by_node, ms_mags_by_node, t64)
            refresh_snapshots.append(snap)
            qualifying_nodes.update(snap.keys())
            last_refresh_dt = t_eval
        step_to_refresh.append(len(refresh_snapshots) - 1)
    print(
        f"    {len(refresh_snapshots)} nedensel zemin dilimi ({len(qualifying_nodes)} nitelikli düğüm) "
        f"{time.monotonic() - t_b0:.1f} sn içinde hazır.",
        flush=True,
    )

    t_s0 = time.monotonic()
    t64_arr = np.array([np.datetime64(d.to_datetime64()) for d in eval_dates])
    t64_live_arr = np.array([np.datetime64((d - pd.Timedelta(days=MAX_WINDOW_DAYS)).to_datetime64()) for d in eval_dates])
    t64_30d_arr = np.array([np.datetime64((d - pd.Timedelta(days=30)).to_datetime64()) for d in eval_dates])
    t64_fwd_arr = np.array([np.datetime64((d + pd.Timedelta(days=LOOKAHEAD_DAYS)).to_datetime64()) for d in eval_dates])
    t_eval_sec_arr = t64_arr.astype("datetime64[s]").astype(np.int64).astype(np.float64)

    col_step_idx: list[int] = []
    col_node_idx: list[int] = []
    col_active_n60: list[bool] = []
    col_z_score: list[float] = []
    col_p_drop: list[float] = []
    col_benioff_ratio: list[float] = []
    col_sta_lta: list[float] = []
    col_iet_cv: list[float] = []
    col_iet_quiescence: list[float] = []
    col_mag_q90_excess: list[float] = []
    col_etas_log_ratio: list[float] = []
    col_naive_m4: list[bool] = []
    col_hit_m5: list[bool] = []
    col_hit_m45: list[bool] = []

    log10_e = math.log(10.0)
    n_eval_steps = len(eval_dates)

    for node_idx in sorted(qualifying_nodes):
        rt = raw_times_by_node[node_idx]
        rm = raw_mags_by_node[node_idx]
        rs = raw_sec_by_node[node_idx]
        r_live_starts = np.searchsorted(rt, t64_live_arr, side="left")
        r_30_starts = np.searchsorted(rt, t64_30d_arr, side="left")
        r_nows = np.searchsorted(rt, t64_arr, side="left")
        raw_prod_base = np.power(10.0, 0.8 * rm)

        mt = ms_times_by_node[node_idx]
        mm = ms_mags_by_node[node_idx]
        ms_s = ms_sec_by_node[node_idx]
        m_live_starts = np.searchsorted(mt, t64_live_arr, side="left")
        m_nows = np.searchsorted(mt, t64_arr, side="left")
        m_fwds = np.searchsorted(mt, t64_fwd_arr, side="left")
        ms_benioff = np.power(10.0, 0.75 * mm)
        first_ms_sec = float(ms_s[0]) if ms_s.size > 0 else 0.0

        for step_idx in range(n_eval_steps):
            meta = refresh_snapshots[step_to_refresh[step_idx]].get(node_idx)
            if meta is None:
                continue

            t_eval_sec = float(t_eval_sec_arr[step_idx])
            r_l = int(r_live_starts[step_idx])
            r_30 = int(r_30_starts[step_idx])
            r_n = int(r_nows[step_idx])
            naive_m4_raw = bool(r_n > r_30 and np.any(rm[r_30:r_n] >= 4.0 - 1e-9))

            m_l = int(m_live_starts[step_idx])
            m_n = int(m_nows[step_idx])
            m_f = int(m_fwds[step_idx])
            hit_m5_ms = bool(m_f > m_n and np.any(mm[m_n:m_f] >= 5.0 - 1e-9))
            hit_m45_ms = bool(m_f > m_n and np.any(mm[m_n:m_f] >= 4.5 - 1e-9))

            mc_fixed = meta["mc"]
            win_mags = mm[m_l:m_n]
            mc_mask = win_mags >= mc_fixed - 1e-9
            m_mc = win_mags[mc_mask]
            t_mc = ms_s[m_l:m_n][mc_mask]
            b_mc = ms_benioff[m_l:m_n][mc_mask]
            n_long = int(t_mc.size)

            active_n60 = False
            z_score = math.nan
            p_drop = math.nan

            if n_long >= N_LIVE:
                valid_mags_win = m_mc[-N_LIVE:]
                b_val, sig_live, n_v, sum_exc = seismic_engine.calculate_b_aki_utsu(valid_mags_win, mc_fixed)
                if b_val is not None and sig_live is not None and sum_exc > 0.0:
                    active_n60 = True
                    b_baz = meta["b_baseline"]
                    z_denom = math.sqrt(sig_live ** 2 + meta["sigma_baseline"] ** 2 + meta["sigma_natural"] ** 2)
                    z_score = (float(b_val) - b_baz) / max(z_denom, 1e-6)
                    beta_thresh = 0.8 * b_baz * log10_e
                    p_drop = float(gammainc(n_v, beta_thresh * sum_exc))

            if n_long == 0:
                benioff_ratio = 0.0
                sta_lta = 0.0
                iet_cv = 1.0
                quiescence = 1.0
                q90_excess = 0.0
            else:
                t_short_start = t_eval_sec - 30.0 * SECONDS_PER_DAY
                short_pos = int(np.searchsorted(t_mc, t_short_start, side="left"))
                benioff_180 = float(np.sum(b_mc))
                benioff_30 = float(np.sum(b_mc[short_pos:]))
                rate_b_short = benioff_30 / 30.0
                rate_b_long = benioff_180 / float(MAX_WINDOW_DAYS)
                benioff_ratio = math.log1p(rate_b_short / rate_b_long) if rate_b_long > 0.0 else 0.0

                n_short = n_long - short_pos
                sta_lta = (n_short / 30.0) / max(n_long / float(MAX_WINDOW_DAYS), 1e-6)

                if n_long >= 4:
                    dts = np.diff(t_mc)
                    mean_dt = float(np.mean(dts))
                    iet_cv = float(np.std(dts) / mean_dt) if mean_dt > 0.0 else 1.0
                else:
                    dts = np.diff(t_mc) if n_long >= 2 else np.empty(0, dtype=np.float64)
                    iet_cv = 1.0

                if dts.size >= 1:
                    dts_s = np.sort(dts)
                    nd = int(dts_s.size)
                    mid = (nd - 1) >> 1
                    raw_med = float(dts_s[mid]) if (nd & 1) else 0.5 * float(dts_s[mid] + dts_s[mid + 1])
                    med_dt = max(raw_med, 1.0)
                    quiescence = min(20.0, max(0.0, t_eval_sec - float(t_mc[-1])) / med_dt)
                else:
                    quiescence = 1.0

                m_s = np.sort(m_mc)
                pos90 = 0.9 * (n_long - 1)
                lo90 = int(pos90)
                hi90 = min(lo90 + 1, n_long - 1)
                q90_val = float(m_s[lo90] + (pos90 - lo90) * (m_s[hi90] - m_s[lo90]))
                q90_excess = max(0.0, q90_val - mc_fixed)

            if r_n > r_l:
                rm_sl = rm[r_l:r_n]
                rm_mask = rm_sl >= mc_fixed - 1e-9
                if np.any(rm_mask):
                    dt_days = np.maximum(0.0, (t_eval_sec - rs[r_l:r_n][rm_mask]) / SECONDS_PER_DAY)
                    omori = np.power((dt_days + 0.05) / 0.05, -1.1)
                    lam_trig = float(np.dot(raw_prod_base[r_l:r_n][rm_mask], omori)) * (10.0 ** (-0.8 * mc_fixed))
                    bg_days = max(365.0, (t_eval_sec - first_ms_sec) / SECONDS_PER_DAY) if ms_s.size > 0 else 365.0
                    bg_rate = float(meta["n_long"]) / bg_days
                    etas_lr = math.log1p(lam_trig / max(bg_rate, 1e-4))
                else:
                    etas_lr = 0.0
            else:
                etas_lr = 0.0

            col_step_idx.append(step_idx)
            col_node_idx.append(node_idx)
            col_active_n60.append(active_n60)
            col_z_score.append(z_score)
            col_p_drop.append(p_drop)
            col_benioff_ratio.append(benioff_ratio)
            col_sta_lta.append(sta_lta)
            col_iet_cv.append(iet_cv)
            col_iet_quiescence.append(quiescence)
            col_mag_q90_excess.append(q90_excess)
            col_etas_log_ratio.append(etas_lr)
            col_naive_m4.append(naive_m4_raw)
            col_hit_m5.append(hit_m5_ms)
            col_hit_m45.append(hit_m45_ms)

    print(f"    Özellik ve Z-skoru çıkarımı {time.monotonic() - t_s0:.1f} sn sürdü ({len(col_step_idx):,} satır).", flush=True)

    node_lat_arr = np.array([n[0] for n in nodes], dtype=np.float64)
    node_lon_arr = np.array([n[1] for n in nodes], dtype=np.float64)
    node_key_arr = np.array([n[2] for n in nodes], dtype=object)

    df_all = pd.DataFrame({
        "step_idx": np.array(col_step_idx, dtype=np.int32),
        "node_idx": np.array(col_node_idx, dtype=np.int32),
        "active_n60": np.array(col_active_n60, dtype=bool),
        "z_score": np.array(col_z_score, dtype=np.float64),
        "p_drop": np.array(col_p_drop, dtype=np.float64),
        "benioff_ratio_30_180": np.array(col_benioff_ratio, dtype=np.float64),
        "sta_lta_30_180": np.array(col_sta_lta, dtype=np.float64),
        "iet_cv": np.array(col_iet_cv, dtype=np.float64),
        "iet_quiescence_ratio": np.array(col_iet_quiescence, dtype=np.float64),
        "mag_q90_excess": np.array(col_mag_q90_excess, dtype=np.float64),
        "etas_log_ratio": np.array(col_etas_log_ratio, dtype=np.float64),
        "naive_m4_raw": np.array(col_naive_m4, dtype=bool),
        "hit_m5_ms": np.array(col_hit_m5, dtype=bool),
        "hit_m45_ms": np.array(col_hit_m45, dtype=bool),
    })
    df_all = df_all.sort_values(["step_idx", "node_idx"], kind="mergesort").reset_index(drop=True)
    step_np = df_all["step_idx"].to_numpy()
    node_np = df_all["node_idx"].to_numpy()
    df_all["t_eval"] = eval_dates[step_np].to_numpy()
    df_all["lat"] = node_lat_arr[node_np]
    df_all["lon"] = node_lon_arr[node_np]
    df_all["node_key"] = node_key_arr[node_np]
    df_all["neg_z"] = -df_all["z_score"]
    df_all["faz3_rank_score"] = np.nan
    act_mask_global = df_all["active_n60"].to_numpy(dtype=bool)
    df_act = df_all.loc[act_mask_global].copy()
    df_act["faz3_rank_score"] = faz3_features.compute_rank_ensemble_score(
        df_act, RANK_ENSEMBLE_SPECS, group_col="step_idx"
    )
    df_all.loc[act_mask_global, "faz3_rank_score"] = df_act["faz3_rank_score"].to_numpy(dtype=np.float64)

    print(
        f"4/6 Sıkı Nedensel ML (Expanding-Window LogisticRegression) eğitiliyor... "
        f"(Toplam={len(df_all):,}, Aktif={len(df_act):,})",
        flush=True,
    )
    df_all["faz3_ml_prob"] = np.nan
    df_act = df_act.reset_index()  # preserves original index in df_all via 'index' column
    t_act_arr = df_act["t_eval"].to_numpy()
    step_act_arr = df_act["step_idx"].to_numpy(dtype=int)
    X_act = df_act[ML_FEATURES].to_numpy(dtype=np.float64)
    y_act = df_act["hit_m5_ms"].to_numpy(dtype=int)

    ml_probs = np.full(len(df_act), np.nan, dtype=np.float64)
    last_ml_fit_dt: pd.Timestamp | None = None
    ml_pipe: Pipeline | None = None
    coef_snapshots: list[dict] = []
    first_eval_dt = eval_dates[0]

    for step_idx, t_eval in enumerate(eval_dates):
        if (t_eval - first_eval_dt).days < (ML_MIN_LABELED_DAYS + LOOKAHEAD_DAYS):
            continue

        if ml_pipe is None or last_ml_fit_dt is None or (t_eval - last_ml_fit_dt).days >= ML_REFRESH_DAYS:
            train_cutoff = np.datetime64((t_eval - pd.Timedelta(days=LOOKAHEAD_DAYS)).to_datetime64())
            train_mask = t_act_arr <= train_cutoff
            if int(np.sum(train_mask)) >= 200 and int(np.sum(y_act[train_mask])) >= 5:
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=0.5, max_iter=300, random_state=42)),
                ])
                pipe.fit(X_act[train_mask], y_act[train_mask])
                ml_pipe = pipe
                last_ml_fit_dt = t_eval
                coefs = pipe.named_steps["clf"].coef_[0]
                coef_snapshots.append({
                    "date": str(t_eval.date()),
                    "n_train": int(np.sum(train_mask)),
                    "n_pos": int(np.sum(y_act[train_mask])),
                    "coefs": {fname: round(float(c), 4) for fname, c in zip(ML_FEATURES, coefs)},
                })

        if ml_pipe is not None:
            step_mask = step_act_arr == step_idx
            if np.any(step_mask):
                ml_probs[step_mask] = ml_pipe.predict_proba(X_act[step_mask])[:, 1]

    df_act["faz3_ml_prob"] = ml_probs
    df_all.loc[df_act["index"].to_numpy(dtype=int), "faz3_ml_prob"] = ml_probs

    print("5/6 Molchan AUC ve Event-Level Silindir Birliği değerlendiriliyor...", flush=True)
    # Event-Level precomputation
    n_nodes = len(nodes)
    n_steps_tot = len(eval_dates)
    eligible_grid = np.zeros((n_nodes, n_steps_tot), dtype=bool)
    eligible_grid[df_all["node_idx"].to_numpy(dtype=int), df_all["step_idx"].to_numpy(dtype=int)] = True
    step_span = LOOKAHEAD_DAYS // STEP_DAYS

    indptr = [0]
    indices_list: list[int] = []
    for nbrs in node_nbr_nodes:
        indices_list.extend(int(x) for x in nbrs)
        indptr.append(len(indices_list))
    nbr_csr = csr_matrix(
        (
            np.ones(len(indices_list), dtype=np.int8),
            np.array(indices_list, dtype=np.int32),
            np.array(indptr, dtype=np.int32),
        ),
        shape=(n_nodes, n_nodes),
    )

    all_node_arr = df_all["node_idx"].to_numpy(dtype=int)
    all_step_arr = df_all["step_idx"].to_numpy(dtype=int)
    act_node_arr = df_act["node_idx"].to_numpy(dtype=int)
    act_step_arr = df_act["step_idx"].to_numpy(dtype=int)

    all_event_row_idxs: list[np.ndarray] = []
    act_event_row_idxs: list[np.ndarray] = []
    naive_m4_df = df_all[df_all["naive_m4_raw"]]
    naive_m4_event_hit: list[bool] = []

    for ev in target_events_df.itertuples():
        t_eq = ev.ParsedDate
        lat_eq, lon_eq = float(ev.latitude), float(ev.longitude)
        t_low = t_eq - pd.Timedelta(days=LOOKAHEAD_DAYS)

        sub_all = df_all[(df_all["t_eval"] < t_eq) & (df_all["t_eval"] >= t_low)]
        hit_all = [
            int(r.Index)
            for r in sub_all.itertuples()
            if seismic_engine._haversine_km(float(r.lat), float(r.lon), lat_eq, lon_eq) <= RADIUS_KM
        ]
        all_event_row_idxs.append(np.asarray(hit_all, dtype=int))

        sub_act = df_act[(df_act["t_eval"] < t_eq) & (df_act["t_eval"] >= t_low)]
        hit_act = [
            int(r.Index)
            for r in sub_act.itertuples()
            if seismic_engine._haversine_km(float(r.lat), float(r.lon), lat_eq, lon_eq) <= RADIUS_KM
        ]
        act_event_row_idxs.append(np.asarray(hit_act, dtype=int))

        sub_nm4 = naive_m4_df[(naive_m4_df["t_eval"] < t_eq) & (naive_m4_df["t_eval"] >= t_low)]
        naive_m4_event_hit.append(
            any(
                seismic_engine._haversine_km(float(r.lat), float(r.lon), lat_eq, lon_eq) <= RADIUS_KM
                for r in sub_nm4.itertuples()
            )
        )

    distinct_total = len(target_events_df)

    def eval_event_level_subset(
        alarm_nodes: np.ndarray,
        alarm_steps: np.ndarray,
        tau_point: float,
        event_row_idxs: list[np.ndarray],
        row_mask: np.ndarray,
        event_subset_mask: np.ndarray | None = None,
        eligible_override: np.ndarray | None = None,
        hits_override: int | None = None,
    ) -> dict:
        ev_indices = (
            np.flatnonzero(event_subset_mask)
            if event_subset_mask is not None
            else np.arange(distinct_total)
        )
        n_ev = int(len(ev_indices))
        if hits_override is not None:
            d_hits = int(hits_override)
        else:
            d_hits = sum(
                1
                for ei in ev_indices
                if len(event_row_idxs[int(ei)]) > 0 and bool(np.any(row_mask[event_row_idxs[int(ei)]]))
            )

        elig = eligible_override if eligible_override is not None else eligible_grid
        alarm_grid = np.zeros((n_nodes, n_steps_tot), dtype=np.int8)
        if len(alarm_nodes) > 0:
            alarm_grid[alarm_nodes, alarm_steps] = 1
        spatial_hit = (nbr_csr @ alarm_grid) > 0
        covered = np.zeros((n_nodes, n_steps_tot), dtype=bool)
        for lag in range(1, step_span + 1):
            covered[:, lag:] |= spatial_hit[:, :-lag]
        tau_union = float(covered[elig].mean()) if np.any(elig) else 0.0

        d_rate = float(d_hits / n_ev) if n_ev > 0 else 0.0
        d_nu = 1.0 - d_rate
        p_un = (
            float(binom.sf(d_hits - 1, n_ev, tau_union))
            if (d_hits > 0 and 0.0 < tau_union < 1.0 and n_ev > 0)
            else 1.0
        )
        if n_ev > 0 and 0.0 < tau_union < 1.0:
            rand_low_un = max(0.0, 1.0 - float(binom.ppf(0.975, n_ev, tau_union)) / n_ev)
        else:
            rand_low_un = 1.0 - tau_union

        return {
            "distinct_hits": d_hits,
            "distinct_total": n_ev,
            "distinct_hit_rate": round(d_rate, 4),
            "distinct_nu": round(d_nu, 4),
            "tau_point": round(tau_point, 5),
            "tau_union": round(tau_union, 4),
            "distinct_skill_union": round(d_rate - tau_union, 4),
            "p_value_union": round(p_un, 5),
            "beats_rand95_union": bool(d_nu < rand_low_un and p_un < 0.05),
        }

    def eval_event_level_curve(
        scores: np.ndarray,
        valid_mask: np.ndarray,
        node_arr: np.ndarray,
        step_arr: np.ndarray,
        event_row_idxs: list[np.ndarray],
        higher_is_alarm: bool = True,
        event_subset_mask: np.ndarray | None = None,
        eligible_override: np.ndarray | None = None,
    ) -> tuple[float, float, list[dict]]:
        elig_vals = scores[valid_mask]
        if len(elig_vals) == 0:
            return 0.5, 0.0, []
        q_pts = np.array([0.995, 0.99, 0.98, 0.97, 0.95, 0.92, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.02])
        if higher_is_alarm:
            thrs = np.unique(np.quantile(elig_vals, q_pts))[::-1]
        else:
            thrs = np.unique(np.quantile(elig_vals, 1.0 - q_pts))

        taus: list[float] = []
        nus: list[float] = []
        pts: list[dict] = []
        for thr in thrs:
            m = valid_mask & ((scores >= thr) if higher_is_alarm else (scores <= thr))
            res = eval_event_level_subset(
                node_arr[m],
                step_arr[m],
                float(m.mean()),
                event_row_idxs,
                m,
                event_subset_mask=event_subset_mask,
                eligible_override=eligible_override,
            )
            res["threshold"] = round(float(thr), 5)
            taus.append(res["tau_union"])
            nus.append(res["distinct_nu"])
            pts.append(res)

        if not np.all(valid_mask):
            res_full = eval_event_level_subset(
                node_arr[valid_mask],
                step_arr[valid_mask],
                float(valid_mask.mean()),
                event_row_idxs,
                valid_mask,
                event_subset_mask=event_subset_mask,
                eligible_override=eligible_override,
            )
            res_full["threshold"] = None
            taus.append(res_full["tau_union"])
            nus.append(res_full["distinct_nu"])
            pts.append(res_full)

        auc, area_skill = faz2.compute_molchan_auc(taus, nus)
        return auc, area_skill, pts

    # Hedef dizileri
    tgt_act_m5 = df_act["hit_m5_ms"].to_numpy(dtype=bool)
    tgt_all_m5 = df_all["hit_m5_ms"].to_numpy(dtype=bool)

    # Boş modeller
    null_models = {
        "active_naive_m4": faz2.eval_alarm_metrics(df_act["naive_m4_raw"].to_numpy(dtype=bool), tgt_act_m5, n_months),
        "all_tr_naive_m4": faz2.eval_alarm_metrics(df_all["naive_m4_raw"].to_numpy(dtype=bool), tgt_all_m5, n_months),
        "all_tr_active_n60": faz2.eval_alarm_metrics(act_mask_global, tgt_all_m5, n_months),
        "event_naive_m4": eval_event_level_subset(
            all_node_arr[df_all["naive_m4_raw"].to_numpy(dtype=bool)],
            all_step_arr[df_all["naive_m4_raw"].to_numpy(dtype=bool)],
            float(df_all["naive_m4_raw"].mean()),
            all_event_row_idxs,
            df_all["naive_m4_raw"].to_numpy(dtype=bool),
            hits_override=sum(1 for x in naive_m4_event_hit if x),
        ),
        "event_active_n60": eval_event_level_subset(
            act_node_arr,
            act_step_arr,
            float(act_mask_global.mean()),
            act_event_row_idxs,
            np.ones(len(df_act), dtype=bool),
        ),
    }

    # Değerlendirilecek skorlar
    feature_evals = [
        ("z_score", "Faz 2 Z-Skoru", False, True),
        ("p_drop", "Faz 2 Gamma p_drop", True, True),
        ("etas_log_ratio", "ETAS Tetiklenme (etas_log_ratio)", True, False),
        ("sta_lta_30_180", "LANL STA/LTA (30g / 180g)", True, False),
        ("benioff_ratio_30_180", "LANL Benioff Enerji Oranı (30g/180g)", True, False),
        ("iet_cv", "LANL Olaylar Arası Süre CV", True, False),
        ("iet_quiescence_ratio", "LANL Sessizlik Oranı", True, False),
        ("mag_q90_excess", "LANL Q90 Büyüklük Fazlası", True, False),
        ("faz3_rank_score", "Faz 3 Sıra-Topluluğu (Z+ETAS+LANL)", True, True),
    ]

    model_results: list[dict] = []
    for col, label, higher_is_alarm, active_only in feature_evals:
        s_act = df_act[col].to_numpy(dtype=np.float64)
        auc_act, skill_act, pts_act = _compute_score_molchan_curve(
            s_act, tgt_act_m5, n_months, higher_is_alarm=higher_is_alarm
        )

        s_all = df_all[col].to_numpy(dtype=np.float64)
        valid_all = act_mask_global if active_only else np.isfinite(s_all)
        auc_all, skill_all, pts_all = _compute_score_molchan_curve(
            s_all, tgt_all_m5, n_months, valid_mask=valid_all, higher_is_alarm=higher_is_alarm
        )

        if active_only:
            auc_ev, skill_ev, pts_ev = eval_event_level_curve(
                s_act,
                np.isfinite(s_act),
                act_node_arr,
                act_step_arr,
                act_event_row_idxs,
                higher_is_alarm=higher_is_alarm,
            )
        else:
            auc_ev, skill_ev, pts_ev = eval_event_level_curve(
                s_all,
                np.isfinite(s_all),
                all_node_arr,
                all_step_arr,
                all_event_row_idxs,
                higher_is_alarm=higher_is_alarm,
            )

        model_results.append({
            "feature": col,
            "label": label,
            "scope": "active_n60" if active_only else "all_turkey_nodes",
            "active_auc": auc_act,
            "active_area_skill": skill_act,
            "all_tr_auc": auc_all,
            "all_tr_area_skill": skill_all,
            "event_union_auc": auc_ev,
            "event_union_area_skill": skill_ev,
            "matched_tau_active": _pick_matched_tau_points(pts_act),
            "matched_tau_all_tr": _pick_matched_tau_points(pts_all),
            "matched_tau_event": _pick_matched_tau_points(pts_ev, tau_key="tau_union"),
        })

    # Post-warmup Out-Of-Sample Causal ML kıyaslaması (eşit pencere üzerinde Faz 2 Z-Skoru + Null ile)
    oos_act_mask = np.isfinite(df_act["faz3_ml_prob"].to_numpy(dtype=np.float64))
    oos_all_mask = np.isfinite(df_all["faz3_ml_prob"].to_numpy(dtype=np.float64))
    oos_steps = set(df_all.loc[oos_all_mask, "step_idx"].astype(int).tolist())
    oos_step_idx_arr = np.array(sorted(oos_steps), dtype=int)
    oos_months = max(1.0, len(oos_steps) * STEP_DAYS / 30.4375)

    oos_elig_grid = np.zeros_like(eligible_grid)
    if len(oos_step_idx_arr) > 0:
        oos_elig_grid[:, oos_step_idx_arr] = eligible_grid[:, oos_step_idx_arr]

    if oos_steps:
        min_oos_dt = df_all.loc[df_all["step_idx"].isin(oos_steps), "t_eval"].min()
        oos_ev_mask = (target_events_df["ParsedDate"] > min_oos_dt).to_numpy(dtype=bool)
    else:
        oos_ev_mask = np.zeros(distinct_total, dtype=bool)

    oos_comparisons: list[dict] = []
    if int(np.sum(oos_act_mask)) > 0 and int(np.sum(oos_ev_mask)) > 0:
        oos_all_universe = df_all["step_idx"].isin(oos_steps).to_numpy(dtype=bool)
        df_act_oos = df_act.loc[oos_act_mask]
        df_all_oos = df_all.loc[oos_all_universe]
        tgt_act_oos = df_act_oos["hit_m5_ms"].to_numpy(dtype=bool)
        tgt_all_oos = df_all_oos["hit_m5_ms"].to_numpy(dtype=bool)

        for col, label, higher_is_alarm, active_only in [
            ("faz3_ml_prob", "Faz 3 Nedensel ML (OOS)", True, True),
            ("faz3_rank_score", "Faz 3 Sıra-Topluluğu (OOS)", True, True),
            ("z_score", "Faz 2 Z-Skoru (OOS)", False, True),
            ("etas_log_ratio", "ETAS Tetiklenme (OOS)", True, False),
        ]:
            s_a = df_act_oos[col].to_numpy(dtype=np.float64)
            auc_a, sk_a, pts_a = _compute_score_molchan_curve(
                s_a, tgt_act_oos, oos_months, higher_is_alarm=higher_is_alarm
            )
            s_t = df_all_oos[col].to_numpy(dtype=np.float64)
            val_t = (df_all_oos["active_n60"].to_numpy(dtype=bool)) if active_only else np.isfinite(s_t)
            auc_t, sk_t, pts_t = _compute_score_molchan_curve(
                s_t, tgt_all_oos, oos_months, valid_mask=val_t, higher_is_alarm=higher_is_alarm
            )

            if active_only:
                auc_e, sk_e, pts_e = eval_event_level_curve(
                    df_act["faz3_ml_prob"].to_numpy(dtype=np.float64) if col == "faz3_ml_prob" else df_act[col].to_numpy(dtype=np.float64),
                    oos_act_mask,
                    act_node_arr,
                    act_step_arr,
                    act_event_row_idxs,
                    higher_is_alarm=higher_is_alarm,
                    event_subset_mask=oos_ev_mask,
                    eligible_override=oos_elig_grid,
                )
            else:
                auc_e, sk_e, pts_e = eval_event_level_curve(
                    df_all[col].to_numpy(dtype=np.float64),
                    oos_all_universe & np.isfinite(df_all[col].to_numpy(dtype=np.float64)),
                    all_node_arr,
                    all_step_arr,
                    all_event_row_idxs,
                    higher_is_alarm=higher_is_alarm,
                    event_subset_mask=oos_ev_mask,
                    eligible_override=oos_elig_grid,
                )

            oos_comparisons.append({
                "feature": col,
                "label": label,
                "oos_events": int(np.sum(oos_ev_mask)),
                "active_auc": auc_a,
                "active_area_skill": sk_a,
                "all_tr_auc": auc_t,
                "all_tr_area_skill": sk_t,
                "event_union_auc": auc_e,
                "event_union_area_skill": sk_e,
                "matched_tau_active": _pick_matched_tau_points(pts_a),
            })

    runtime_s = round(time.monotonic() - t_wall_start, 2)
    results = {
        "meta": {
            "total_turkey_nodes": len(nodes),
            "n_live": N_LIVE,
            "max_window_days": MAX_WINDOW_DAYS,
            "start_date": str(eval_dates[0].date()),
            "end_date": str(eval_dates[-1].date()),
            "n_steps": len(eval_dates),
            "n_months": round(n_months, 2),
            "all_windows": len(df_all),
            "active_windows": len(df_act),
            "distinct_m5_ms_events": distinct_total,
            "all_m5_ms_targets": int(tgt_all_m5.sum()),
            "active_m5_ms_targets": int(tgt_act_m5.sum()),
            "oos_ml_windows": int(np.sum(oos_act_mask)),
            "oos_ml_events": int(np.sum(oos_ev_mask)),
            "runtime_seconds": runtime_s,
        },
        "null_models": null_models,
        "feature_and_model_results": model_results,
        "oos_ml_comparisons": oos_comparisons,
        "ml_coef_snapshots": coef_snapshots,
    }

    json_path = os.path.join(args.out_dir, "faz3_molchan_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Markdown raporu
    best_event = max(model_results, key=lambda x: x["event_union_area_skill"])
    best_active = max(model_results, key=lambda x: x["active_area_skill"])
    z_row = next(r for r in model_results if r["feature"] == "z_score")

    md_lines = [
        "# Faz 3 Nedensel LANL Özellik Mühendisliği & ETAS Molchan Backtest Raporu",
        "",
        f"- **Tarih Aralığı:** `{results['meta']['start_date']}` → `{results['meta']['end_date']}` ({len(eval_dates)} adım × {STEP_DAYS} gün = **{results['meta']['n_months']} ay**)",
        f"- **Parametreler:** Sabit `0.25°` düğümler ({len(nodes)} aday) | Canlı pencere: `N_live={N_LIVE} / {MAX_WINDOW_DAYS} gün` | Artçı temizleme: Uhrhammer (1986) forward-only",
        f"- **Toplam Düğüm-Pencere:** {len(df_all):,} | **Aktif (`N_live>={N_LIVE}`):** {len(df_act):,} | **Bağımsız `M >= 5.0` Ana Şok:** **{distinct_total}**",
        f"- **Çalışma Süresi:** {runtime_s} sn",
        "",
        "## 1. Boş Modeller (`M >= 5.0` declustered)",
        "| Boş Model | `tau` | `nu` | İsabet | Skill (`1-tau-nu`) | `p-value` |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Aktif (`N>={N_LIVE}`) — Naif `M>=4.0 (30g)` | {null_models['active_naive_m4']['tau']:.4f} | {null_models['active_naive_m4']['nu']:.4f} | {null_models['active_naive_m4']['hits']}/{null_models['active_naive_m4']['n_targets']} | {null_models['active_naive_m4']['skill']:+.4f} | {null_models['active_naive_m4']['p_value']:.5f} |",
        f"| Tüm TR — Naif `M>=4.0 (30g)` | {null_models['all_tr_naive_m4']['tau']:.4f} | {null_models['all_tr_naive_m4']['nu']:.4f} | {null_models['all_tr_naive_m4']['hits']}/{null_models['all_tr_naive_m4']['n_targets']} | {null_models['all_tr_naive_m4']['skill']:+.4f} | {null_models['all_tr_naive_m4']['p_value']:.5f} |",
        f"| Tüm TR — Salt Aktivite `N>={N_LIVE}` | {null_models['all_tr_active_n60']['tau']:.4f} | {null_models['all_tr_active_n60']['nu']:.4f} | {null_models['all_tr_active_n60']['hits']}/{null_models['all_tr_active_n60']['n_targets']} | {null_models['all_tr_active_n60']['skill']:+.4f} | {null_models['all_tr_active_n60']['p_value']:.5f} |",
        f"| Event-Level (Silindir Birliği) — Naif `M>=4.0` | {null_models['event_naive_m4']['tau_union']:.4f} | {null_models['event_naive_m4']['distinct_nu']:.4f} | {null_models['event_naive_m4']['distinct_hits']}/{distinct_total} | {null_models['event_naive_m4']['distinct_skill_union']:+.4f} | {null_models['event_naive_m4']['p_value_union']:.5f} |",
        f"| Event-Level (Silindir Birliği) — Salt Aktivite `N>={N_LIVE}` | {null_models['event_active_n60']['tau_union']:.4f} | {null_models['event_active_n60']['distinct_nu']:.4f} | {null_models['event_active_n60']['distinct_hits']}/{distinct_total} | {null_models['event_active_n60']['distinct_skill_union']:+.4f} | {null_models['event_active_n60']['p_value_union']:.5f} |",
        "",
        "## 2. Tekil Özellikler, Faz 2 `Z`-Skoru ve Faz 3 Sıra-Topluluğu — Molchan AUC Kıyaslaması",
        "| Model / Özellik | Kapsam | Aktif AUC (Skill) | Tüm TR AUC (Skill) | Event-Level AUC (Skill) |",
        "|---|---|---:|---:|---:|",
    ]
    for r in model_results:
        scope_tr = f"Aktif (`N>={N_LIVE}`)" if r["scope"] == "active_n60" else "Tüm TR"
        md_lines.append(
            f"| {r['label']} | {scope_tr} | "
            f"{r['active_auc']:.4f} ({r['active_area_skill']:+.4f}) | "
            f"{r['all_tr_auc']:.4f} ({r['all_tr_area_skill']:+.4f}) | "
            f"{r['event_union_auc']:.4f} ({r['event_union_area_skill']:+.4f}) |"
        )

    md_lines.extend([
        "",
        "## 3. Eşleşmiş `tau` (`0.05, 0.10, 0.20, 0.30`) Skill Kıyaslaması (Aktif Pencere Evreni)",
        "| Model / Özellik | `tau≈0.05` Skill (`nu`) | `tau≈0.10` Skill (`nu`) | `tau≈0.20` Skill (`nu`) | `tau≈0.30` Skill (`nu`) |",
        "|---|---:|---:|---:|---:|",
    ])
    for r in model_results:
        mt = r["matched_tau_active"]
        cells = []
        for tk in ("0.05", "0.10", "0.20", "0.30"):
            pt = mt.get(tk)
            cells.append(f"{pt['skill']:+.3f} ({pt['nu']:.3f})" if pt else "-")
        md_lines.append(f"| {r['label']} | {' | '.join(cells)} |")

    if oos_comparisons:
        md_lines.extend([
            "",
            f"## 4. Sıkı Nedensel ML (`LogisticRegression`, Out-of-Sample `N_olay={results['meta']['oos_ml_events']}`)",
            "| Model (Eşit OOS Dönemi) | Aktif AUC (Skill) | Tüm TR AUC (Skill) | Event-Level AUC (Skill) |",
            "|---|---:|---:|---:|",
        ])
        for r in oos_comparisons:
            md_lines.append(
                f"| {r['label']} | "
                f"{r['active_auc']:.4f} ({r['active_area_skill']:+.4f}) | "
                f"{r['all_tr_auc']:.4f} ({r['all_tr_area_skill']:+.4f}) | "
                f"{r['event_union_auc']:.4f} ({r['event_union_area_skill']:+.4f}) |"
            )

    if coef_snapshots:
        last_snap = coef_snapshots[-1]
        md_lines.extend([
            "",
            f"### Son Genişleyen Pencere ML Katsayıları (`{last_snap['date']}`, N={last_snap['n_train']:,}, Pozitif={last_snap['n_pos']})",
            "| Özellik | Standartlaştırılmış Katsayı |",
            "|---|---:|",
        ])
        for fname, val in sorted(last_snap["coefs"].items(), key=lambda kv: -abs(kv[1])):
            md_lines.append(f"| `{fname}` | {val:+.4f} |")

    md_lines.extend([
        "",
        "## 5. Bilimsel Yorum (Faz 2 → Faz 3)",
        f"- **Aktif düğümlerde en yüksek pencere becerisi:** `{best_active['label']}` (`AUC={best_active['active_auc']:.4f}`, `Area Skill={best_active['active_area_skill']:+.4f}` — Faz 2 `Z`-Skoru: `AUC={z_row['active_auc']:.4f}`, `Area Skill={z_row['active_area_skill']:+.4f}`).",
        f"- **Olay bazlı (Event-Level) en yüksek beceri:** `{best_event['label']}` (`AUC={best_event['event_union_auc']:.4f}`, `Area Skill={best_event['event_union_area_skill']:+.4f}`).",
        "- **Politika Notu:** LANL çoklu pencere ve ETAS özellikleri artçı/ön-küme ve enerji hızı bilgisini eklese de, sistem Faz 2/Faz 3 doğrulama sınırları içinde yalnızca **istatistiksel izleme ve araştırma metriği** olarak değerlendirilir; deprem tahmini veya erken uyarı iddiası taşımaz.",
        "",
    ])

    md_path = os.path.join(args.out_dir, "faz3_molchan_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"6/6 Raporlar kaydedildi:\n    JSON: {json_path}\n    MD  : {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
