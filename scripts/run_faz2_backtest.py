# -*- coding: utf-8 -*-
"""
Sismik Radar - Faz 2 Nedensel (Strictly Causal) Pseudo-Prospektif Backtest & Molchan Kalibrasyonu

Özellikler:
- Doğrudan catalog_db.py ve seismic_engine.py fonksiyonlarını kullanır (kod tekrarı yok).
- Türkiye poligonu + sığ kabuk (depth <= 40 km) + patlatma filtresi + ileri yönlü Uhrhammer (1986).
- Genişleyen pencere (expanding window): Her 60 günde bir yalnızca t_eval öncesi (< t_eval) veriden
  sabit Mc (GFT %95 + 0.1), b_self, sigma_baseline, sigma_natural (MAD), b_pos_baseline ve
  ulusal medyan öncüllü empirical Bayes shrinkage (b_baseline) hesaplanır.
- 2021-01-01 -> (max_date - 30 gün), 5 günlük adımlarla tüm nitelikli 0.25° düğümler değerlendirilir.
- Hem Aktif Düğüm Evreni (N_live >= 100), hem Tüm Türkiye Düğüm Evreni, hem de Otokorelasyonsuz
  Bağımsız Ana Şok (Event-Level) Molchan için:
  - Z-skoru, Gamma p_drop ve birleşik (Z & p_drop) eşik taramaları
  - Naif boş model (son 30 günde M >= 4.0) ve Salt Aktivite boş modeli (N_live >= 100)
  - Rastgele %95 güven bandı, kesin binom p-değeri, Molchan AUC ve Area Skill Score (0.5 - AUC)
  - 50 km pik tekilleştirme, kalıcılık filtresi (15 yeni olay / 48 saat) ve epizot dökümü
"""
import argparse
from datetime import timedelta
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import binom, gamma as gamma_dist
from sklearn.neighbors import BallTree

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import catalog_db  # noqa: E402
import seismic_engine  # noqa: E402

RADIUS_KM = seismic_engine.DEFAULT_RADIUS_KM
N_LIVE = seismic_engine.DEFAULT_N_LIVE
MAX_WINDOW_DAYS = seismic_engine.DEFAULT_MAX_WINDOW_DAYS
MIN_LONG_EVENTS = seismic_engine.DEFAULT_MIN_LONG_EVENTS
SHRINKAGE_N0 = seismic_engine.DEFAULT_SHRINKAGE_N0

LOOKAHEAD_DAYS = 30
STEP_DAYS = 5
BASELINE_REFRESH_DAYS = 60
PERSISTENCE_MIN_NEW_EVENTS = 15
PERSISTENCE_MIN_HOURS = 48.0
ALERT_COOLDOWN_SECONDS = 259200  # 72 saat (api.py ile aynı)


def load_filtered_catalog(db_path: str | None = None, since_utc: str = "2012-01-01T00:00:00") -> pd.DataFrame:
    """SQLite veritabanından poligon + sığ derinlik + doğal olay filtresinden geçmiş kataloğu yükler."""
    with catalog_db.open_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT event_id, latitude, longitude, depth, magnitude, location,
                   event_time_tr AS timestamp, event_time_utc
            FROM earthquakes
            WHERE event_time_utc >= ?
              AND in_turkey_polygon = 1
              AND is_shallow = 1
              AND is_quarry_like = 0
            ORDER BY event_time_utc ASC
            """,
            conn,
            params=(since_utc,),
        )
    if df.empty:
        return df

    df["ParsedDate"] = pd.to_datetime(df["event_time_utc"], errors="coerce")
    df["magnitude"] = np.round(pd.to_numeric(df["magnitude"], errors="coerce"), 1)
    df = df.dropna(subset=["ParsedDate", "latitude", "longitude", "magnitude"]).copy()
    df = df.sort_values("ParsedDate", ascending=True).reset_index(drop=True)
    return df


def compute_causal_baselines(
    nodes: list[tuple[float, float, str]],
    ms_times_by_node: list[np.ndarray],
    ms_mags_by_node: list[np.ndarray],
    t64_cutoff: np.datetime64,
) -> dict[int, dict]:
    """Yalnızca < t64_cutoff geçmiş verisini kullanarak düğüm zeminlerini nedensel olarak hesaplar."""
    prelim: dict[int, dict] = {}
    self_b_values: list[float] = []

    for node_idx, (lat, lon, node_key) in enumerate(nodes):
        ntimes = ms_times_by_node[node_idx]
        if len(ntimes) < MIN_LONG_EVENTS:
            continue
        cut = int(np.searchsorted(ntimes, t64_cutoff, side="left"))
        if cut < MIN_LONG_EVENTS:
            continue

        mags_past = ms_mags_by_node[node_idx][:cut]
        mc_node = seismic_engine.estimate_mc_gft95(mags_past, min_events=30)
        if mc_node is None:
            continue

        valid_mags = mags_past[mags_past >= mc_node - 1e-9]
        n_long = int(len(valid_mags))
        if n_long < MIN_LONG_EVENTS:
            continue

        b_self, sigma_baz, _, _ = seismic_engine.calculate_b_aki_utsu(valid_mags, mc_node)
        if b_self is None or sigma_baz is None:
            continue

        b_pos_baz, _, _ = seismic_engine.calculate_b_positive(mags_past, dm_min=0.2, min_diffs=25)

        step = 25 if n_long >= 225 else 10
        rolling_b: list[float] = []
        if n_long >= N_LIVE:
            for end in range(N_LIVE, n_long + 1, step):
                bw, _, _, _ = seismic_engine.calculate_b_aki_utsu(valid_mags[end - N_LIVE : end], mc_node)
                if bw is not None and 0.2 <= bw <= 2.5:
                    rolling_b.append(bw)

        if len(rolling_b) >= 4:
            rb_arr = np.asarray(rolling_b, dtype=np.float64)
            med_b = float(np.median(rb_arr))
            sigma_nat = max(0.03, float(1.4826 * np.median(np.abs(rb_arr - med_b))))
        else:
            sigma_nat = 0.06

        self_b_values.append(b_self)
        prelim[node_idx] = {
            "node_idx": node_idx,
            "node_key": node_key,
            "lat": lat,
            "lon": lon,
            "mc": float(mc_node),
            "b_self": float(b_self),
            "sigma_baseline": float(sigma_baz),
            "sigma_natural": float(sigma_nat),
            "b_pos_baseline": float(b_pos_baz) if b_pos_baz is not None else None,
            "n_long": n_long,
        }

    if not prelim:
        return {}

    b_prior = float(np.median(self_b_values))
    for item in prelim.values():
        n_l = item["n_long"]
        item["b_baseline"] = (SHRINKAGE_N0 * b_prior + n_l * item["b_self"]) / (SHRINKAGE_N0 + n_l)
        item["b_prior"] = b_prior
    return prelim


def eval_alarm_metrics(alarm: np.ndarray, target: np.ndarray, n_months: float, n_unique_steps: int | None = None) -> dict:
    """Molchan tau, nu, isabet, beceri skoru, binom p-değeri ve %95 rastgele bandı hesaplar."""
    n_total = int(len(alarm))
    n_targets = int(target.sum())
    n_alarms = int(alarm.sum())
    tau = float(n_alarms / n_total) if n_total > 0 else 0.0
    hits = int((alarm & target).sum())
    hit_rate = float(hits / n_targets) if n_targets > 0 else 0.0
    nu = 1.0 - hit_rate
    skill = hit_rate - tau

    if hits == 0 or tau <= 0.0 or n_targets == 0:
        p_val = 1.0
    elif tau >= 1.0:
        p_val = 1.0 if hits <= n_targets else 0.0
    else:
        p_val = float(binom.sf(hits - 1, n_targets, tau))

    if n_targets > 0 and 0.0 < tau < 1.0:
        nu_rand_low = max(0.0, 1.0 - float(binom.ppf(0.975, n_targets, tau)) / n_targets)
        nu_rand_high = min(1.0, 1.0 - float(binom.ppf(0.025, n_targets, tau)) / n_targets)
    else:
        nu_rand_low = 1.0 - tau
        nu_rand_high = 1.0 - tau

    res = {
        "n_total": n_total,
        "n_targets": n_targets,
        "n_alarms": n_alarms,
        "alarms_per_month": round(n_alarms / max(n_months, 1e-6), 2),
        "hits": hits,
        "tau": round(tau, 4),
        "nu": round(nu, 4),
        "hit_rate": round(hit_rate, 4),
        "skill": round(skill, 4),
        "p_value": round(p_val, 5),
        "rand_nu_low95": round(nu_rand_low, 4),
        "rand_nu_high95": round(nu_rand_high, 4),
        "beats_rand95": bool(nu < nu_rand_low and p_val < 0.05),
    }
    if n_unique_steps is not None:
        res["dedup_alarms_per_month"] = round(n_unique_steps / max(n_months, 1e-6), 2)
    return res


def compute_molchan_auc(taus: list[float], nus: list[float]) -> tuple[float, float]:
    """(0,1) -> ... -> (1,0) arasında Molchan eğrisi altındaki alanı (AUC) ve Alan Beceri Skorunu (0.5 - AUC) hesaplar."""
    pts = sorted([(0.0, 1.0)] + list(zip(taus, nus)) + [(1.0, 0.0)], key=lambda x: (x[0], -x[1]))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    auc = float(np.trapezoid(ys, xs) if hasattr(np, "trapezoid") else np.trapz(ys, xs))
    return round(auc, 4), round(0.5 - auc, 4)


def deduplicate_step_indices(
    step_df: pd.DataFrame,
    mask: np.ndarray,
    sort_cols: list[str],
    ascending: list[bool],
) -> list[int]:
    """Tek bir zaman adımında alarm veren düğümler arasında 50 km pik tekilleştirme uygular."""
    sub = step_df.loc[mask].sort_values(by=sort_cols, ascending=ascending)
    selected_indices: list[int] = []
    selected_coords: list[tuple[float, float]] = []

    for row in sub.itertuples():
        lat, lon = float(row.lat), float(row.lon)
        if any(seismic_engine._haversine_km(lat, lon, s_lat, s_lon) <= RADIUS_KM for s_lat, s_lon in selected_coords):
            continue
        selected_indices.append(int(row.Index))
        selected_coords.append((lat, lon))
    return selected_indices


def main() -> None:
    parser = argparse.ArgumentParser(description="Faz 2 Nedensel Backtest ve Molchan Kalibrasyonu")
    parser.add_argument("--db", default=None, help="SQLite veritabanı yolu (varsayılan: data/sismik_radar.db)")
    parser.add_argument("--out-dir", default=os.path.join("research", "outputs"), help="Çıktı dizini")
    parser.add_argument("--start-date", default="2021-01-01", help="Pseudo-prospektif test başlangıç tarihi")
    args = parser.parse_args()

    t_wall_start = time.monotonic()
    os.makedirs(args.out_dir, exist_ok=True)

    print("1/5 Katalog yükleniyor (Türkiye poligonu + sığ <= 40 km + doğal olaylar)...")
    raw_df = load_filtered_catalog(args.db, since_utc="2012-01-01T00:00:00")
    if raw_df.empty:
        raise RuntimeError("Veritabanında filtrelenmiş AFAD olayı bulunamadı.")
    print(f"    Ham filtreli olay: {len(raw_df):,} ({raw_df['ParsedDate'].min()} -> {raw_df['ParsedDate'].max()})")

    print("2/5 Forward-only Uhrhammer (1986) artçı temizliği çalıştırılıyor...")
    ms_df = seismic_engine.decluster_dataframe(raw_df, "magnitude", "latitude", "longitude", "ParsedDate")
    ms_df = ms_df.sort_values("ParsedDate", ascending=True).reset_index(drop=True)
    print(f"    Bağımsız ana şok sayısı: {len(ms_df):,} (%{100.0 * len(ms_df) / len(raw_df):.1f})")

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
    _, nearest_ms_idx = ms_tree.query(node_coords_rad, k=1)
    ms_locs = ms_df["location"].astype(str).to_numpy()
    node_loc_hints = [str(ms_locs[int(idx[0])]) for idx in nearest_ms_idx]

    raw_times = raw_df["ParsedDate"].to_numpy(dtype="datetime64[ns]")
    raw_mags = raw_df["magnitude"].to_numpy(dtype=np.float64)

    ms_times = ms_df["ParsedDate"].to_numpy(dtype="datetime64[ns]")
    ms_mags = ms_df["magnitude"].to_numpy(dtype=np.float64)
    ms_ids = ms_df["event_id"].astype(str).to_numpy()

    raw_times_by_node: list[np.ndarray] = []
    raw_mags_by_node: list[np.ndarray] = []
    ms_times_by_node: list[np.ndarray] = []
    ms_mags_by_node: list[np.ndarray] = []
    ms_ids_by_node: list[np.ndarray] = []

    for i in range(len(nodes)):
        r_idx = np.sort(raw_nbrs[i])
        raw_times_by_node.append(raw_times[r_idx])
        raw_mags_by_node.append(raw_mags[r_idx])

        m_idx = np.sort(ms_nbrs[i])
        ms_times_by_node.append(ms_times[m_idx])
        ms_mags_by_node.append(ms_mags[m_idx])
        ms_ids_by_node.append(ms_ids[m_idx])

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
    target_events_45_df = ms_df[
        (ms_df["ParsedDate"] >= pd.Timestamp(args.start_date))
        & (ms_df["ParsedDate"] <= test_end_ts)
        & (ms_df["magnitude"] >= 4.5 - 1e-9)
    ].copy().reset_index(drop=True)
    target_events_raw5_df = raw_df[
        (raw_df["ParsedDate"] >= pd.Timestamp(args.start_date))
        & (raw_df["ParsedDate"] <= test_end_ts)
        & (raw_df["magnitude"] >= 5.0 - 1e-9)
    ].copy().reset_index(drop=True)

    print(
        f"3/5 Nedensel genişleyen pencere taraması: {len(nodes)} aday düğüm, "
        f"{len(eval_dates)} zaman adımı ({n_months:.1f} ay), {len(target_events_df)} bağımsız M>=5.0 ana şok..."
    )

    causal_baselines: dict[int, dict] = {}
    last_refresh_dt: pd.Timestamp | None = None
    rows: list[dict] = []

    # Kalıcılık, soğuma ve epizot dökümü durumu takibi (canlı api.py ile aynı kurallar)
    persistence_state: dict[str, dict] = {}
    cooldown_12h_last: dict[str, pd.Timestamp] = {}
    cooldown_30d_last: dict[str, pd.Timestamp] = {}
    raw_prod_alerts_total = 0
    dedup_prod_alerts_total = 0
    persisted_dedup_alerts_total = 0
    persisted_dedup_cd30_total = 0
    persisted_episodes_total = 0
    dedup_trigger_records: list[dict] = []
    persisted_episodes_list: list[dict] = []

    def _find_future_events(
        events_df: pd.DataFrame,
        lat0: float,
        lon0: float,
        t_start: pd.Timestamp,
        t_end: pd.Timestamp,
    ) -> list[dict]:
        sub = events_df[(events_df["ParsedDate"] > t_start) & (events_df["ParsedDate"] <= t_end)]
        hits: list[dict] = []
        for ev in sub.itertuples():
            d_km = seismic_engine._haversine_km(lat0, lon0, float(ev.latitude), float(ev.longitude))
            if d_km <= RADIUS_KM:
                hits.append({
                    "time_utc": ev.ParsedDate.strftime("%Y-%m-%d %H:%M"),
                    "magnitude": float(ev.magnitude),
                    "location": str(ev.location),
                    "dist_km": round(d_km, 1),
                    "lead_days": round((ev.ParsedDate - t_start).total_seconds() / 86400.0, 1),
                })
        return hits

    def _finalize_episode(gk: str, st: dict) -> None:
        if st.get("confirmed_dt") is None:
            return
        c_dt = st["confirmed_dt"]
        f_dt = st["first_dt"]
        l_dt = st["last_dt"]
        hits_conf_m5 = _find_future_events(
            target_events_df, st["lat"], st["lon"], c_dt, c_dt + pd.Timedelta(days=LOOKAHEAD_DAYS)
        )
        hits_span_m5 = _find_future_events(
            target_events_df, st["lat"], st["lon"], f_dt, l_dt + pd.Timedelta(days=LOOKAHEAD_DAYS)
        )
        hits_conf_m45 = _find_future_events(
            target_events_45_df, st["lat"], st["lon"], c_dt, c_dt + pd.Timedelta(days=LOOKAHEAD_DAYS)
        )
        hits_span_m45 = _find_future_events(
            target_events_45_df, st["lat"], st["lon"], f_dt, l_dt + pd.Timedelta(days=LOOKAHEAD_DAYS)
        )
        hits_raw_m5 = _find_future_events(
            target_events_raw5_df, st["lat"], st["lon"], f_dt, l_dt + pd.Timedelta(days=LOOKAHEAD_DAYS)
        )
        persisted_episodes_list.append({
            "node_key": gk,
            "location": st["location"],
            "lat": st["lat"],
            "lon": st["lon"],
            "first_trigger_date": str(f_dt.date()),
            "confirmed_date": str(c_dt.date()),
            "end_date": str(l_dt.date()),
            "n_steps_active": st["n_steps_active"],
            "max_alert_level": st["max_alert_level"],
            "min_z_score": round(st["min_z"], 2),
            "max_p_drop": round(st["max_p"], 4),
            "min_b_pos_ratio": round(st["min_bpos_ratio"], 3) if st["min_bpos_ratio"] is not None else None,
            "any_stai_suspect": st["any_stai"],
            "all_stai_suspect": st["all_stai"],
            "hit_conf30_m5_ms": hits_conf_m5,
            "hit_span30_m5_ms": hits_span_m5,
            "hit_conf30_m45_ms": hits_conf_m45,
            "hit_span30_m45_ms": hits_span_m45,
            "hit_span30_m5_raw": hits_raw_m5,
        })

    for step_idx, t_eval in enumerate(eval_dates):
        t64 = np.datetime64(t_eval.to_datetime64())
        t64_live = np.datetime64((t_eval - pd.Timedelta(days=MAX_WINDOW_DAYS)).to_datetime64())
        t64_30d = np.datetime64((t_eval - pd.Timedelta(days=30)).to_datetime64())
        t64_fwd = np.datetime64((t_eval + pd.Timedelta(days=LOOKAHEAD_DAYS)).to_datetime64())

        if last_refresh_dt is None or (t_eval - last_refresh_dt).days >= BASELINE_REFRESH_DAYS:
            causal_baselines = compute_causal_baselines(nodes, ms_times_by_node, ms_mags_by_node, t64)
            last_refresh_dt = t_eval

        step_candidates: list[dict] = []

        for node_idx, meta in causal_baselines.items():
            # Hedef ve naif model bayrakları (tüm zemin düğümleri için)
            rt = raw_times_by_node[node_idx]
            rm = raw_mags_by_node[node_idx]
            r_30_start = int(np.searchsorted(rt, t64_30d, side="left"))
            r_now = int(np.searchsorted(rt, t64, side="left"))
            r_fwd = int(np.searchsorted(rt, t64_fwd, side="left"))

            naive_m4_raw = bool(r_now > r_30_start and np.any(rm[r_30_start:r_now] >= 4.0 - 1e-9))
            hit_m5_all = bool(r_fwd > r_now and np.any(rm[r_now:r_fwd] >= 5.0 - 1e-9))

            mt = ms_times_by_node[node_idx]
            mm = ms_mags_by_node[node_idx]
            mi = ms_ids_by_node[node_idx]
            m_live_start = int(np.searchsorted(mt, t64_live, side="left"))
            m_now = int(np.searchsorted(mt, t64, side="left"))
            m_fwd = int(np.searchsorted(mt, t64_fwd, side="left"))

            hit_m5_ms = bool(m_fwd > m_now and np.any(mm[m_now:m_fwd] >= 5.0 - 1e-9))
            hit_m45_ms = bool(m_fwd > m_now and np.any(mm[m_now:m_fwd] >= 4.5 - 1e-9))

            mc_fixed = meta["mc"]
            win_mags = mm[m_live_start:m_now]
            win_ids = mi[m_live_start:m_now]
            valid_mask = win_mags >= mc_fixed - 1e-9
            n_recent_valid = int(np.sum(valid_mask))

            active_n100 = False
            z_score = np.nan
            p_drop = np.nan
            b_live = np.nan
            b_pos = np.nan
            b_pos_ratio = np.nan
            stai_suspect = False
            alert_level = "inactive"
            recent_ids: list[str] = []

            if n_recent_valid >= N_LIVE:
                valid_mags_win = win_mags[valid_mask][-N_LIVE:]
                valid_ids_win = win_ids[valid_mask][-N_LIVE:]
                b_val, sig_live, n_v, sum_exc = seismic_engine.calculate_b_aki_utsu(valid_mags_win, mc_fixed)
                if b_val is not None and sig_live is not None and sum_exc > 0.0:
                    active_n100 = True
                    b_live = float(b_val)
                    b_baz = meta["b_baseline"]
                    z_denom = math.sqrt(sig_live ** 2 + meta["sigma_baseline"] ** 2 + meta["sigma_natural"] ** 2)
                    z_score = (b_live - b_baz) / max(z_denom, 1e-6)
                    beta_thresh = 0.8 * b_baz * math.log(10.0)
                    p_drop = float(gamma_dist.cdf(beta_thresh, a=n_v, scale=1.0 / sum_exc))

                    pos_mags = win_mags[-max(N_LIVE, 100):]
                    bp_val, _, _ = seismic_engine.calculate_b_positive(pos_mags, dm_min=0.2, min_diffs=25)
                    b_pos_baz = meta["b_pos_baseline"]
                    if bp_val is not None:
                        b_pos = float(bp_val)
                        if b_pos_baz:
                            b_pos_ratio = b_pos / float(b_pos_baz)

                    stai_suspect = bool(
                        bp_val is not None
                        and b_pos_baz is not None
                        and (bp_val >= float(b_pos_baz) * 0.95)
                        and (z_score <= -2.0 or p_drop >= 0.90)
                    )

                    if (z_score <= -3.0 or p_drop >= 0.97) and not stai_suspect:
                        alert_level = "red"
                    elif z_score <= -2.0 or p_drop >= 0.90:
                        alert_level = "orange"
                    else:
                        alert_level = "yellow"

                    recent_ids = valid_ids_win.tolist()

                    if alert_level in ("orange", "red"):
                        raw_prod_alerts_total += 1
                        step_candidates.append({
                            "node_idx": node_idx,
                            "node_key": meta["node_key"],
                            "location": node_loc_hints[node_idx],
                            "lat": meta["lat"],
                            "lon": meta["lon"],
                            "alert_level": alert_level,
                            "z_score": z_score,
                            "p_drop": p_drop,
                            "b_pos_ratio": None if math.isnan(b_pos_ratio) else float(b_pos_ratio),
                            "stai_suspect": stai_suspect,
                            "recent_ids": recent_ids,
                        })

            rows.append({
                "step_idx": step_idx,
                "t_eval": t_eval,
                "node_idx": node_idx,
                "node_key": meta["node_key"],
                "lat": meta["lat"],
                "lon": meta["lon"],
                "active_n100": active_n100,
                "z_score": z_score,
                "p_drop": p_drop,
                "b_live": b_live,
                "b_baseline": meta["b_baseline"],
                "b_pos_ratio": b_pos_ratio,
                "stai_suspect": stai_suspect,
                "alert_level": alert_level,
                "naive_m4_raw": naive_m4_raw,
                "hit_m5_ms": hit_m5_ms,
                "hit_m5_all": hit_m5_all,
                "hit_m45_ms": hit_m45_ms,
            })

        # Canlı api.py 50 km pik tekilleştirme + kalıcılık simülasyonu
        sev_rank = {"red": 0, "orange": 1}
        step_candidates.sort(key=lambda c: (sev_rank[c["alert_level"]], c["z_score"]))
        dedup_cands: list[dict] = []
        for cand in step_candidates:
            if any(
                seismic_engine._haversine_km(cand["lat"], cand["lon"], s["lat"], s["lon"]) <= RADIUS_KM
                for s in dedup_cands
            ):
                continue
            dedup_cands.append(cand)

        dedup_prod_alerts_total += len(dedup_cands)
        active_alert_keys = {c["node_key"] for c in dedup_cands}

        for cand in dedup_cands:
            gk = cand["node_key"]
            t_end_30 = t_eval + pd.Timedelta(days=LOOKAHEAD_DAYS)
            trig_m5_ms = _find_future_events(target_events_df, cand["lat"], cand["lon"], t_eval, t_end_30)
            trig_m5_raw = _find_future_events(target_events_raw5_df, cand["lat"], cand["lon"], t_eval, t_end_30)
            trig_m45_ms = _find_future_events(target_events_45_df, cand["lat"], cand["lon"], t_eval, t_end_30)
            dedup_trigger_records.append({
                "date": str(t_eval.date()),
                "node_key": gk,
                "location": cand["location"],
                "alert_level": cand["alert_level"],
                "z_score": round(cand["z_score"], 2),
                "p_drop": round(cand["p_drop"], 4),
                "stai_suspect": cand["stai_suspect"],
                "hit_m5_ms": bool(trig_m5_ms),
                "hit_m5_all": bool(trig_m5_raw),
                "hit_m45_ms": bool(trig_m45_ms),
                "m5_ms_events": trig_m5_ms,
            })

            cur_ids = set(cand["recent_ids"])
            state = persistence_state.get(gk)
            if state is None:
                persistence_state[gk] = {
                    "first_dt": t_eval,
                    "confirmed_dt": None,
                    "last_dt": t_eval,
                    "trigger_ids": cur_ids,
                    "episode_emitted": False,
                    "lat": cand["lat"],
                    "lon": cand["lon"],
                    "location": cand["location"],
                    "n_steps_active": 1,
                    "max_alert_level": cand["alert_level"],
                    "min_z": float(cand["z_score"]),
                    "max_p": float(cand["p_drop"]),
                    "min_bpos_ratio": cand["b_pos_ratio"],
                    "any_stai": cand["stai_suspect"],
                    "all_stai": cand["stai_suspect"],
                }
            else:
                state["last_dt"] = t_eval
                state["n_steps_active"] += 1
                if cand["alert_level"] == "red":
                    state["max_alert_level"] = "red"
                state["min_z"] = min(state["min_z"], float(cand["z_score"]))
                state["max_p"] = max(state["max_p"], float(cand["p_drop"]))
                if cand["b_pos_ratio"] is not None:
                    if state["min_bpos_ratio"] is None:
                        state["min_bpos_ratio"] = cand["b_pos_ratio"]
                    else:
                        state["min_bpos_ratio"] = min(state["min_bpos_ratio"], cand["b_pos_ratio"])
                state["any_stai"] = state["any_stai"] or cand["stai_suspect"]
                state["all_stai"] = state["all_stai"] and cand["stai_suspect"]

                new_events = len(cur_ids - state["trigger_ids"])
                hrs = (t_eval - state["first_dt"]).total_seconds() / 3600.0
                if new_events >= PERSISTENCE_MIN_NEW_EVENTS or hrs >= PERSISTENCE_MIN_HOURS:
                    if not state["episode_emitted"]:
                        persisted_episodes_total += 1
                        state["episode_emitted"] = True
                        state["confirmed_dt"] = t_eval
                    last12 = cooldown_12h_last.get(gk)
                    if last12 is None or (t_eval - last12).total_seconds() > ALERT_COOLDOWN_SECONDS:
                        persisted_dedup_alerts_total += 1
                        cooldown_12h_last[gk] = t_eval
                    last30 = cooldown_30d_last.get(gk)
                    if last30 is None or (t_eval - last30).days >= 30:
                        persisted_dedup_cd30_total += 1
                        cooldown_30d_last[gk] = t_eval

        # Artık turuncu/kırmızı olmayan düğümleri kalıcılık tablosundan düşür
        for stale_key in [k for k in list(persistence_state.keys()) if k not in active_alert_keys]:
            _finalize_episode(stale_key, persistence_state[stale_key])
            del persistence_state[stale_key]

    for rem_key, rem_state in list(persistence_state.items()):
        _finalize_episode(rem_key, rem_state)
    persistence_state.clear()

    df_all = pd.DataFrame(rows)
    df_act = df_all[df_all["active_n100"]].copy().reset_index(drop=True)
    print(f"4/5 Değerlendirme tamamlandı: Toplam düğüm-pencere={len(df_all):,}, Aktif (N_live>={N_LIVE})={len(df_act):,}")

    # Bağımsız Olay Bazlı (Event-Level) Molchan için ön-hesaplama
    eligible_grid = np.zeros((len(nodes), len(eval_dates)), dtype=bool)
    eligible_grid[df_all["node_idx"].to_numpy(dtype=int), df_all["step_idx"].to_numpy(dtype=int)] = True
    step_span = LOOKAHEAD_DAYS // STEP_DAYS

    act_node_arr = df_act["node_idx"].to_numpy(dtype=int)
    act_step_arr = df_act["step_idx"].to_numpy(dtype=int)
    all_node_arr = df_all["node_idx"].to_numpy(dtype=int)
    all_step_arr = df_all["step_idx"].to_numpy(dtype=int)

    act_event_row_idxs: list[np.ndarray] = []
    naive_m4_df = df_all[df_all["naive_m4_raw"]]
    naive_m4_event_hit: list[bool] = []
    target_event_records: list[dict] = []

    for ev in target_events_df.itertuples():
        t_eq = ev.ParsedDate
        lat_eq, lon_eq = float(ev.latitude), float(ev.longitude)
        t_low = t_eq - pd.Timedelta(days=LOOKAHEAD_DAYS)

        sub_act = df_act[(df_act["t_eval"] < t_eq) & (df_act["t_eval"] >= t_low)]
        hit_act_idxs = [
            int(r.Index)
            for r in sub_act.itertuples()
            if seismic_engine._haversine_km(float(r.lat), float(r.lon), lat_eq, lon_eq) <= RADIUS_KM
        ]
        act_event_row_idxs.append(np.asarray(hit_act_idxs, dtype=int))

        sub_nm4 = naive_m4_df[(naive_m4_df["t_eval"] < t_eq) & (naive_m4_df["t_eval"] >= t_low)]
        nm4_hit = any(
            seismic_engine._haversine_km(float(r.lat), float(r.lon), lat_eq, lon_eq) <= RADIUS_KM
            for r in sub_nm4.itertuples()
        )
        naive_m4_event_hit.append(nm4_hit)

        target_event_records.append({
            "time_utc": t_eq.strftime("%Y-%m-%d %H:%M"),
            "magnitude": float(ev.magnitude),
            "location": str(ev.location),
            "lat": round(lat_eq, 3),
            "lon": round(lon_eq, 3),
            "any_active_n100_prior30d": bool(len(hit_act_idxs) > 0),
            "naive_m4_prior30d": nm4_hit,
        })

    distinct_total = len(target_events_df)

    def eval_event_level(
        alarm_nodes: np.ndarray,
        alarm_steps: np.ndarray,
        tau_point: float,
        act_mask: np.ndarray | None = None,
        hits_override: int | None = None,
    ) -> dict:
        if hits_override is not None:
            d_hits = int(hits_override)
        elif act_mask is not None:
            d_hits = sum(1 for idxs in act_event_row_idxs if len(idxs) > 0 and bool(np.any(act_mask[idxs])))
        else:
            d_hits = 0

        covered = np.zeros_like(eligible_grid)
        n_steps_tot = len(eval_dates)
        for na, sa in zip(alarm_nodes, alarm_steps):
            s1 = int(sa) + 1
            if s1 < n_steps_tot:
                s2 = min(n_steps_tot, int(sa) + step_span + 1)
                covered[node_nbr_nodes[int(na)], s1:s2] = True
        tau_union = float(covered[eligible_grid].mean())

        d_rate = float(d_hits / distinct_total) if distinct_total > 0 else 0.0
        d_nu = 1.0 - d_rate
        d_skill_pt = d_rate - tau_point
        d_skill_un = d_rate - tau_union

        p_pt = (
            float(binom.sf(d_hits - 1, distinct_total, tau_point))
            if (d_hits > 0 and 0.0 < tau_point < 1.0 and distinct_total > 0)
            else (1.0 if tau_point <= 0.0 or d_hits == 0 else 1.0)
        )
        p_un = (
            float(binom.sf(d_hits - 1, distinct_total, tau_union))
            if (d_hits > 0 and 0.0 < tau_union < 1.0 and distinct_total > 0)
            else 1.0
        )
        if distinct_total > 0 and 0.0 < tau_union < 1.0:
            rand_low_un = max(0.0, 1.0 - float(binom.ppf(0.975, distinct_total, tau_union)) / distinct_total)
        else:
            rand_low_un = 1.0 - tau_union

        return {
            "distinct_hits": d_hits,
            "distinct_total": distinct_total,
            "distinct_hit_rate": round(d_rate, 4),
            "distinct_nu": round(d_nu, 4),
            "tau_all_turkey": round(tau_point, 5),
            "distinct_skill_point": round(d_skill_pt, 4),
            "p_value_point": round(p_pt, 5),
            "tau_union": round(tau_union, 4),
            "distinct_skill_union": round(d_skill_un, 4),
            "p_value_union": round(p_un, 5),
            "beats_rand95_union": bool(d_nu < rand_low_un and p_un < 0.05),
        }

    # Ön gruplama: her eşik noktasında hızlı 50 km tekilleştirme için step bazlı gruplar
    act_step_groups = [g for _, g in df_act.groupby("step_idx", sort=False)]

    def count_dedup_alarms(mask_series: np.ndarray, sort_cols: list[str], ascending: list[bool]) -> int:
        total = 0
        for g in act_step_groups:
            g_mask = mask_series[g.index]
            if np.any(g_mask):
                total += len(deduplicate_step_indices(g, g_mask, sort_cols, ascending))
        return total

    # Z-skoru taramaları
    z_thresholds = [round(x, 2) for x in np.linspace(-3.5, -0.5, 31)]
    p_thresholds = [0.99, 0.98, 0.97, 0.95, 0.93, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50]

    n_dedup_trigs = len(dedup_trigger_records)
    n_dedup_hit_m5 = sum(1 for r in dedup_trigger_records if r["hit_m5_ms"])
    n_dedup_hit_m5_all = sum(1 for r in dedup_trigger_records if r["hit_m5_all"])
    n_dedup_hit_m45 = sum(1 for r in dedup_trigger_records if r["hit_m45_ms"])

    results: dict = {
        "meta": {
            "total_turkey_nodes": len(nodes),
            "start_date": str(eval_dates[0].date()),
            "end_date": str(eval_dates[-1].date()),
            "n_steps": len(eval_dates),
            "step_days": STEP_DAYS,
            "lookahead_days": LOOKAHEAD_DAYS,
            "n_months": round(n_months, 2),
            "all_windows": len(df_all),
            "active_windows": len(df_act),
            "distinct_m5_ms_events": distinct_total,
            "distinct_m5_all_events": len(target_events_raw5_df),
            "distinct_m45_ms_events": len(target_events_45_df),
            "targets": {
                "all_turkey_m5_ms": int(df_all["hit_m5_ms"].sum()),
                "all_turkey_m5_all": int(df_all["hit_m5_all"].sum()),
                "all_turkey_m45_ms": int(df_all["hit_m45_ms"].sum()),
                "active_m5_ms": int(df_act["hit_m5_ms"].sum()),
                "active_m5_all": int(df_act["hit_m5_all"].sum()),
                "active_m45_ms": int(df_act["hit_m45_ms"].sum()),
            },
            "runtime_seconds": round(time.monotonic() - t_wall_start, 2),
        },
        "production_rules_simulation": {
            "raw_orange_red_per_month": round(raw_prod_alerts_total / n_months, 2),
            "dedup50km_orange_red_per_month": round(dedup_prod_alerts_total / n_months, 2),
            "persisted_dedup_cd12h_per_month": round(persisted_dedup_alerts_total / n_months, 2),
        "persisted_dedup_cd72h_per_month": round(persisted_dedup_alerts_total / n_months, 2),
            "persisted_dedup_cd30d_per_month": round(persisted_dedup_cd30_total / n_months, 2),
            "persisted_unique_episodes_per_month": round(persisted_episodes_total / n_months, 2),
            "persisted_unique_episodes_total": persisted_episodes_total,
            "dedup_trigger_summary": {
                "total_dedup_triggers": n_dedup_trigs,
                "dedup_triggers_hitting_m5_ms": n_dedup_hit_m5,
                "precision_m5_ms": round(n_dedup_hit_m5 / max(1, n_dedup_trigs), 4),
                "dedup_triggers_hitting_m5_all": n_dedup_hit_m5_all,
                "precision_m5_all": round(n_dedup_hit_m5_all / max(1, n_dedup_trigs), 4),
                "dedup_triggers_hitting_m45_ms": n_dedup_hit_m45,
                "precision_m45_ms": round(n_dedup_hit_m45 / max(1, n_dedup_trigs), 4),
            },
            "persisted_episodes": persisted_episodes_list,
            "dedup_triggers": dedup_trigger_records,
        },
        "target_events": target_event_records,
        "null_models": {},
        "event_level_null_models": {},
        "z_sweep_active_m5_ms": [],
        "z_sweep_all_m5_ms": [],
        "p_sweep_active_m5_ms": [],
        "p_sweep_all_m5_ms": [],
        "combined_rules": [],
        "molchan_summary": {},
    }

    # Boş modeller (Her iki evren ve her hedef için)
    for univ_name, u_df in (("active", df_act), ("all_turkey", df_all)):
        results["null_models"][univ_name] = {}
        for tgt in ("hit_m5_ms", "hit_m5_all", "hit_m45_ms"):
            tgt_arr = u_df[tgt].to_numpy(dtype=bool)
            nm4 = u_df["naive_m4_raw"].to_numpy(dtype=bool)
            results["null_models"][univ_name][f"naive_m4_{tgt}"] = eval_alarm_metrics(nm4, tgt_arr, n_months)
            if univ_name == "all_turkey":
                act_flag = u_df["active_n100"].to_numpy(dtype=bool)
                results["null_models"][univ_name][f"active_n100_{tgt}"] = eval_alarm_metrics(act_flag, tgt_arr, n_months)

    # Event-level boş modeller
    nm4_all_mask = df_all["naive_m4_raw"].to_numpy(dtype=bool)
    results["event_level_null_models"]["naive_m4_raw"] = eval_event_level(
        all_node_arr[nm4_all_mask],
        all_step_arr[nm4_all_mask],
        float(nm4_all_mask.mean()),
        hits_override=sum(1 for x in naive_m4_event_hit if x),
    )
    act_true_mask = np.ones(len(df_act), dtype=bool)
    results["event_level_null_models"]["active_n100"] = eval_event_level(
        act_node_arr,
        act_step_arr,
        float(df_all["active_n100"].mean()),
        act_mask=act_true_mask,
    )

    # Z eşiği taraması
    z_act_arr = df_act["z_score"].to_numpy(dtype=np.float64)
    z_all_arr = df_all["z_score"].to_numpy(dtype=np.float64)
    act_flag_all = df_all["active_n100"].to_numpy(dtype=bool)

    tgt_act_m5ms = df_act["hit_m5_ms"].to_numpy(dtype=bool)
    tgt_all_m5ms = df_all["hit_m5_ms"].to_numpy(dtype=bool)
    tgt_act_m5all = df_act["hit_m5_all"].to_numpy(dtype=bool)
    tgt_all_m5all = df_all["hit_m5_all"].to_numpy(dtype=bool)
    tgt_act_m45 = df_act["hit_m45_ms"].to_numpy(dtype=bool)
    tgt_all_m45 = df_all["hit_m45_ms"].to_numpy(dtype=bool)

    taus_z_act, nus_z_act, taus_z_all, nus_z_all = [], [], [], []
    for zt in z_thresholds:
        m_act = z_act_arr <= zt
        dedup_cnt = count_dedup_alarms(m_act, ["z_score"], [True])
        r_act = eval_alarm_metrics(m_act, tgt_act_m5ms, n_months, n_unique_steps=dedup_cnt)
        r_act["z_threshold"] = zt
        r_act["skill_m5_all"] = eval_alarm_metrics(m_act, tgt_act_m5all, n_months)["skill"]
        r_act["skill_m45_ms"] = eval_alarm_metrics(m_act, tgt_act_m45, n_months)["skill"]
        results["z_sweep_active_m5_ms"].append(r_act)
        taus_z_act.append(r_act["tau"])
        nus_z_act.append(r_act["nu"])

        m_all = act_flag_all & (z_all_arr <= zt)
        r_all = eval_alarm_metrics(m_all, tgt_all_m5ms, n_months, n_unique_steps=dedup_cnt)
        r_all["z_threshold"] = zt
        r_all["skill_m5_all"] = eval_alarm_metrics(m_all, tgt_all_m5all, n_months)["skill"]
        r_all["skill_m45_ms"] = eval_alarm_metrics(m_all, tgt_all_m45, n_months)["skill"]
        r_all["event_level"] = eval_event_level(
            act_node_arr[m_act],
            act_step_arr[m_act],
            float(m_all.mean()),
            act_mask=m_act,
        )
        results["z_sweep_all_m5_ms"].append(r_all)
        taus_z_all.append(r_all["tau"])
        nus_z_all.append(r_all["nu"])

    # Gamma p_drop taraması
    p_act_arr = df_act["p_drop"].to_numpy(dtype=np.float64)
    p_all_arr = df_all["p_drop"].to_numpy(dtype=np.float64)
    taus_p_act, nus_p_act, taus_p_all, nus_p_all = [], [], [], []
    for pt in p_thresholds:
        m_act = p_act_arr >= pt
        dedup_cnt = count_dedup_alarms(m_act, ["p_drop"], [False])
        r_act = eval_alarm_metrics(m_act, tgt_act_m5ms, n_months, n_unique_steps=dedup_cnt)
        r_act["p_threshold"] = pt
        results["p_sweep_active_m5_ms"].append(r_act)
        taus_p_act.append(r_act["tau"])
        nus_p_act.append(r_act["nu"])

        m_all = act_flag_all & (p_all_arr >= pt)
        r_all = eval_alarm_metrics(m_all, tgt_all_m5ms, n_months, n_unique_steps=dedup_cnt)
        r_all["p_threshold"] = pt
        r_all["event_level"] = eval_event_level(
            act_node_arr[m_act],
            act_step_arr[m_act],
            float(m_all.mean()),
            act_mask=m_act,
        )
        results["p_sweep_all_m5_ms"].append(r_all)
        taus_p_all.append(r_all["tau"])
        nus_p_all.append(r_all["nu"])

    # Birleşik kural değerlendirmeleri (mevcut canlı kurallar + alternatif kalibre adaylar)
    stai_act = df_act["stai_suspect"].to_numpy(dtype=bool)
    stai_all = df_all["stai_suspect"].to_numpy(dtype=bool)
    bpos_ok_act = df_act["b_pos_ratio"].isna().to_numpy() | (df_act["b_pos_ratio"].to_numpy(dtype=np.float64) < 0.95)
    bpos_ok_all = df_all["b_pos_ratio"].isna().to_numpy() | (df_all["b_pos_ratio"].to_numpy(dtype=np.float64) < 0.95)

    combined_defs = [
        ("Mevcut Turuncu (Z<=-2.0 or P>=0.90)", (z_act_arr <= -2.0) | (p_act_arr >= 0.90), act_flag_all & ((z_all_arr <= -2.0) | (p_all_arr >= 0.90))),
        ("Mevcut Kirmizi ((Z<=-3.0 or P>=0.97) & !STAI)", ((z_act_arr <= -3.0) | (p_act_arr >= 0.97)) & (~stai_act), act_flag_all & ((z_all_arr <= -3.0) | (p_all_arr >= 0.97)) & (~stai_all)),
        ("Kati AND (Z<=-2.0 & P>=0.90)", (z_act_arr <= -2.0) & (p_act_arr >= 0.90), act_flag_all & (z_all_arr <= -2.0) & (p_all_arr >= 0.90)),
        ("Kati AND + b-pos<0.95 (Z<=-2.0 & P>=0.90 & bpos)", (z_act_arr <= -2.0) & (p_act_arr >= 0.90) & bpos_ok_act, act_flag_all & (z_all_arr <= -2.0) & (p_all_arr >= 0.90) & bpos_ok_all),
        ("Z<=-2.5 & P>=0.90", (z_act_arr <= -2.5) & (p_act_arr >= 0.90), act_flag_all & (z_all_arr <= -2.5) & (p_all_arr >= 0.90)),
        ("Z<=-2.5 or P>=0.95", (z_act_arr <= -2.5) | (p_act_arr >= 0.95), act_flag_all & ((z_all_arr <= -2.5) | (p_all_arr >= 0.95))),
        ("Z<=-1.5 & P>=0.80", (z_act_arr <= -1.5) & (p_act_arr >= 0.80), act_flag_all & (z_all_arr <= -1.5) & (p_all_arr >= 0.80)),
        ("Z<=-1.5", (z_act_arr <= -1.5), act_flag_all & (z_all_arr <= -1.5)),
    ]

    for label, m_act, m_all in combined_defs:
        dedup_cnt = count_dedup_alarms(m_act, ["z_score"], [True])
        results["combined_rules"].append({
            "rule": label,
            "active_m5_ms": eval_alarm_metrics(m_act, tgt_act_m5ms, n_months, n_unique_steps=dedup_cnt),
            "all_turkey_m5_ms": eval_alarm_metrics(m_all, tgt_all_m5ms, n_months, n_unique_steps=dedup_cnt),
            "active_m5_all": eval_alarm_metrics(m_act, tgt_act_m5all, n_months, n_unique_steps=dedup_cnt),
            "all_turkey_m45_ms": eval_alarm_metrics(m_all, tgt_all_m45, n_months, n_unique_steps=dedup_cnt),
            "event_level_m5_ms": eval_event_level(
                act_node_arr[m_act],
                act_step_arr[m_act],
                float(m_all.mean()),
                act_mask=m_act,
            ),
        })

    auc_z_act, skill_area_z_act = compute_molchan_auc(
        [float((z_act_arr <= zt).mean()) for zt in np.linspace(-4.5, 4.5, 91)],
        [1.0 - float(((z_act_arr <= zt) & tgt_act_m5ms).sum()) / max(1, int(tgt_act_m5ms.sum())) for zt in np.linspace(-4.5, 4.5, 91)],
    )
    auc_z_all, skill_area_z_all = compute_molchan_auc(
        [float((act_flag_all & (z_all_arr <= zt)).mean()) for zt in np.linspace(-4.5, 4.5, 91)],
        [1.0 - float((act_flag_all & (z_all_arr <= zt) & tgt_all_m5ms).sum()) / max(1, int(tgt_all_m5ms.sum())) for zt in np.linspace(-4.5, 4.5, 91)],
    )
    p_auc_grid = [round(x, 3) for x in np.linspace(1.0, 0.0, 101)]
    auc_p_act, skill_area_p_act = compute_molchan_auc(
        [float((p_act_arr >= pt).mean()) for pt in p_auc_grid],
        [1.0 - float(((p_act_arr >= pt) & tgt_act_m5ms).sum()) / max(1, int(tgt_act_m5ms.sum())) for pt in p_auc_grid],
    )
    auc_p_all, skill_area_p_all = compute_molchan_auc(
        [float((act_flag_all & (p_all_arr >= pt)).mean()) for pt in p_auc_grid],
        [1.0 - float((act_flag_all & (p_all_arr >= pt) & tgt_all_m5ms).sum()) / max(1, int(tgt_all_m5ms.sum())) for pt in p_auc_grid],
    )
    auc_ev_z_un, skill_ev_z_un = compute_molchan_auc(
        [r["event_level"]["tau_union"] for r in results["z_sweep_all_m5_ms"]] + [results["event_level_null_models"]["active_n100"]["tau_union"]],
        [r["event_level"]["distinct_nu"] for r in results["z_sweep_all_m5_ms"]] + [results["event_level_null_models"]["active_n100"]["distinct_nu"]],
    )
    auc_ev_p_un, skill_ev_p_un = compute_molchan_auc(
        [r["event_level"]["tau_union"] for r in results["p_sweep_all_m5_ms"]] + [results["event_level_null_models"]["active_n100"]["tau_union"]],
        [r["event_level"]["distinct_nu"] for r in results["p_sweep_all_m5_ms"]] + [results["event_level_null_models"]["active_n100"]["distinct_nu"]],
    )

    results["molchan_summary"] = {
        "z_active_m5_ms": {"auc": auc_z_act, "area_skill": skill_area_z_act},
        "z_all_turkey_m5_ms": {"auc": auc_z_all, "area_skill": skill_area_z_all},
        "p_drop_active_m5_ms": {"auc": auc_p_act, "area_skill": skill_area_p_act},
        "p_drop_all_turkey_m5_ms": {"auc": auc_p_all, "area_skill": skill_area_p_all},
        "z_event_level_union_m5_ms": {"auc": auc_ev_z_un, "area_skill": skill_ev_z_un},
        "p_drop_event_level_union_m5_ms": {"auc": auc_ev_p_un, "area_skill": skill_ev_p_un},
    }

    json_path = os.path.join(args.out_dir, "faz2_molchan_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Markdown özet raporu oluştur
    md_lines = [
        "# Faz 2 Nedensel Pseudo-Prospektif Backtest & Molchan Kalibrasyon Raporu (Uhrhammer 1986)",
        "",
        f"- **Tarih Aralığı:** `{results['meta']['start_date']}` → `{results['meta']['end_date']}` ({results['meta']['n_steps']} adım × {STEP_DAYS} gün = **{results['meta']['n_months']} ay**)",
        f"- **Aday 0.25° Düğüm:** {results['meta']['total_turkey_nodes']} | **Toplam Düğüm-Pencere:** {results['meta']['all_windows']:,} | **Aktif (N_live={N_LIVE}):** {results['meta']['active_windows']:,}",
        f"- **Gerçek Bağımsız Ana Şok Sayısı (Uhrhammer 1986 declustered):** `M >= 5.0`: **{distinct_total}** | `M >= 4.5`: **{len(target_events_45_df)}** (Tüm sığ `M >= 5.0`: {len(target_events_raw5_df)})",
        f"- **Hedef Olay Pencereleri (50 km, +30 gün):**",
        f"  - Tüm Türkiye `M >= 5.0` (declustered): **{results['meta']['targets']['all_turkey_m5_ms']}** | Aktif düğümler içinde: **{results['meta']['targets']['active_m5_ms']}**",
        f"  - Tüm Türkiye `M >= 5.0` (tüm sığ): **{results['meta']['targets']['all_turkey_m5_all']}** | Aktif düğümler içinde: **{results['meta']['targets']['active_m5_all']}**",
        f"  - Tüm Türkiye `M >= 4.5` (declustered): **{results['meta']['targets']['all_turkey_m45_ms']}** | Aktif düğümler içinde: **{results['meta']['targets']['active_m45_ms']}**",
        f"- **Çalışma Süresi:** {results['meta']['runtime_seconds']} sn",
        "",
        "## 1. Molchan AUC & Alan Beceri Skoru (`0.5 - AUC`)",
        "| Model / Evren (`M >= 5.0` declustered) | Molchan AUC | Area Skill (`0.5 - AUC`) |",
        "|---|---:|---:|",
        f"| Z-Skoru (Aktif Düğümler `N>={N_LIVE}`, Pencere Bazlı) | {auc_z_act:.4f} | {skill_area_z_act:+.4f} |",
        f"| Z-Skoru (Tüm Türkiye Düğümleri, Pencere Bazlı) | {auc_z_all:.4f} | {skill_area_z_all:+.4f} |",
        f"| Z-Skoru (Olay Bazlı / Event-Level Silindir Birliği) | {auc_ev_z_un:.4f} | {skill_ev_z_un:+.4f} |",
        f"| Gamma `p_drop` (Aktif Düğümler `N>={N_LIVE}`, Pencere Bazlı) | {auc_p_act:.4f} | {skill_area_p_act:+.4f} |",
        f"| Gamma `p_drop` (Tüm Türkiye Düğümleri, Pencere Bazlı) | {auc_p_all:.4f} | {skill_area_p_all:+.4f} |",
        f"| Gamma `p_drop` (Olay Bazlı / Event-Level Silindir Birliği) | {auc_ev_p_un:.4f} | {skill_ev_p_un:+.4f} |",
        "",
        "## 2. Boş Modeller (`M >= 5.0` declustered — Pencere Bazlı & Olay Bazlı)",
        "| Evren & Boş Model | `tau` | `nu` | İsabet | Skill (`1-tau-nu`) | `p-value` | Alarm/Ay |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for univ_key, label_u in (("active", "Aktif (Pencere)"), ("all_turkey", "Tüm TR (Pencere)")):
        nm = results["null_models"][univ_key]["naive_m4_hit_m5_ms"]
        md_lines.append(
            f"| {label_u} — Naif `M>=4.0 (30g)` | {nm['tau']:.4f} | {nm['nu']:.4f} | {nm['hits']}/{nm['n_targets']} | {nm['skill']:+.4f} | {nm['p_value']:.5f} | {nm['alarms_per_month']:.2f} |"
        )
    act_null = results["null_models"]["all_turkey"]["active_n100_hit_m5_ms"]
    md_lines.append(
        f"| Tüm TR (Pencere) — Salt Aktivite `N_live>={N_LIVE}` | {act_null['tau']:.4f} | {act_null['nu']:.4f} | {act_null['hits']}/{act_null['n_targets']} | {act_null['skill']:+.4f} | {act_null['p_value']:.5f} | {act_null['alarms_per_month']:.2f} |"
    )
    ev_nm4 = results["event_level_null_models"]["naive_m4_raw"]
    ev_act = results["event_level_null_models"]["active_n100"]
    md_lines.append(
        f"| Event-Level (Silindir Birliği) — Naif `M>=4.0` | {ev_nm4['tau_union']:.4f} | {ev_nm4['distinct_nu']:.4f} | {ev_nm4['distinct_hits']}/{ev_nm4['distinct_total']} | {ev_nm4['distinct_skill_union']:+.4f} | {ev_nm4['p_value_union']:.5f} | - |"
    )
    md_lines.append(
        f"| Event-Level (Silindir Birliği) — Salt Aktivite `N>={N_LIVE}` | {ev_act['tau_union']:.4f} | {ev_act['distinct_nu']:.4f} | {ev_act['distinct_hits']}/{ev_act['distinct_total']} | {ev_act['distinct_skill_union']:+.4f} | {ev_act['p_value_union']:.5f} | - |"
    )

    md_lines.extend([
        "",
        "## 3. Z-Skoru Eşik Kalibrasyonu — Olay Bazlı / Bağımsız Ana Şoklar (Event-Level, `N_olay=" + str(distinct_total) + "`)",
        "| Z Eşiği | Dedup Alarm/Ay | İsabet | `nu` | `tau_pt` / `Skill_pt` (`p_pt`) | `tau_union` / `Skill_union` (`p_union`) | %95 Rastgele Üstü (Union)? |",
        "|---:|---:|---:|---:|---|---|---|",
    ])
    for row in results["z_sweep_all_m5_ms"]:
        if round(row["z_threshold"], 2) in (-3.5, -3.0, -2.5, -2.2, -2.0, -1.8, -1.5, -1.2, -1.0, -0.5):
            evl = row["event_level"]
            md_lines.append(
                f"| {row['z_threshold']:.2f} | {row['dedup_alarms_per_month']:.2f} | {evl['distinct_hits']}/{evl['distinct_total']} | {evl['distinct_nu']:.4f} | "
                f"{evl['tau_all_turkey']:.4f} / {evl['distinct_skill_point']:+.3f} (p={evl['p_value_point']:.4f}) | "
                f"{evl['tau_union']:.4f} / {evl['distinct_skill_union']:+.3f} (p={evl['p_value_union']:.4f}) | "
                f"{'Evet' if evl['beats_rand95_union'] else 'Hayır'} |"
            )

    md_lines.extend([
        "",
        "## 4. Z-Skoru Eşik Kalibrasyonu — Pencere Bazlı (Aktif & Tüm TR, `M >= 5.0` declustered)",
        "| Z Eşiği | Dedup Alarm/Ay | Aktif `tau` / `nu` / İsabet / Skill | Tüm TR `tau` / `nu` / İsabet / Skill |",
        "|---:|---:|---|---|",
    ])
    for ra, rt in zip(results["z_sweep_active_m5_ms"], results["z_sweep_all_m5_ms"]):
        if round(ra["z_threshold"], 2) in (-3.5, -3.0, -2.5, -2.2, -2.0, -1.8, -1.5, -1.2, -1.0, -0.5):
            md_lines.append(
                f"| {ra['z_threshold']:.2f} | {ra['dedup_alarms_per_month']:.2f} | "
                f"{ra['tau']:.4f} / {ra['nu']:.4f} / {ra['hits']}/{ra['n_targets']} / {ra['skill']:+.3f} | "
                f"{rt['tau']:.4f} / {rt['nu']:.4f} / {rt['hits']}/{rt['n_targets']} / {rt['skill']:+.3f} |"
            )

    md_lines.extend([
        "",
        "## 5. Gamma `p_drop` Eşik Taraması (Olay Bazlı & Aktif Pencere, `M >= 5.0` declustered)",
        "| `p_drop` Eşiği | Dedup Alarm/Ay | Event-Level İsabet / `tau_union` / `Skill_union` (`p_un`) | Aktif Pencere İsabet / Skill (`p`) |",
        "|---:|---:|---|---|",
    ])
    for ra, rt in zip(results["p_sweep_active_m5_ms"], results["p_sweep_all_m5_ms"]):
        evl = rt["event_level"]
        md_lines.append(
            f"| {ra['p_threshold']:.2f} | {ra['dedup_alarms_per_month']:.2f} | "
            f"{evl['distinct_hits']}/{evl['distinct_total']} / {evl['tau_union']:.4f} / {evl['distinct_skill_union']:+.3f} (p={evl['p_value_union']:.4f}) | "
            f"{ra['hits']}/{ra['n_targets']} / {ra['skill']:+.3f} (p={ra['p_value']:.4f}) |"
        )

    md_lines.extend([
        "",
        "## 6. Birleşik Kurallar — Pencere & Olay Bazlı Kıyaslama",
        "| Kural | Dedup Alarm/Ay | Event-Level İsabet / `tau_un` / `Skill_un` (`p_un`) | Aktif Pencere İsabet / Skill |",
        "|---|---:|---|---|",
    ])
    for item in results["combined_rules"]:
        am = item["active_m5_ms"]
        evl = item["event_level_m5_ms"]
        md_lines.append(
            f"| {item['rule']} | {am['dedup_alarms_per_month']:.2f} | "
            f"{evl['distinct_hits']}/{evl['distinct_total']} / {evl['tau_union']:.4f} / {evl['distinct_skill_union']:+.3f} (p={evl['p_value_union']:.4f}) | "
            f"{am['hits']}/{am['n_targets']} / {am['skill']:+.3f} |"
        )

    sim = results["production_rules_simulation"]
    ds = sim["dedup_trigger_summary"]
    md_lines.extend([
        "",
        "## 7. Mevcut Üretim Kuralları (`api.py`) Tekilleştirme, Kalıcılık & Epizot Dökümü",
        f"- **Ham (Tekilleştirmesiz) Turuncu+Kırmızı:** {sim['raw_orange_red_per_month']:.2f} / ay",
        f"- **50 km Tekilleştirilmiş Tetikler (Kalıcılık Öncesi):** {sim['dedup50km_orange_red_per_month']:.2f} / ay "
        f"(Toplam **{ds['total_dedup_triggers']}** tetik → Bağımsız `M>=5.0` isabeti: **{ds['dedup_triggers_hitting_m5_ms']}** "
        f"[Kesinlik: **%{ds['precision_m5_ms']*100:.1f}**] | Tüm sığ `M>=5.0`: **{ds['dedup_triggers_hitting_m5_all']}** "
        f"[%{ds['precision_m5_all']*100:.1f}] | `M>=4.5`: **{ds['dedup_triggers_hitting_m45_ms']}** [%{ds['precision_m45_ms']*100:.1f}])",
        f"- **Kalıcılık Onaylı + 72 saat Soğuma (Mevcut `api.py`):** {sim['persisted_dedup_cd72h_per_month']:.2f} / ay",
        f"- **Kalıcılık Onaylı + 30 gün Soğuma:** {sim['persisted_dedup_cd30d_per_month']:.2f} / ay",
        f"- **Kalıcılık Onaylı Benzersiz Epizot:** {sim['persisted_unique_episodes_per_month']:.2f} / ay (Toplam **{sim['persisted_unique_episodes_total']}** epizot)",
        "",
        f"### Kalıcı Alarm Epizotları Listesi (50 km Tekilleştirilmiş + >={PERSISTENCE_MIN_NEW_EVENTS} Yeni Olay / >={int(PERSISTENCE_MIN_HOURS)} Saat Onaylı)",
        "| # | Düğüm & Konum | İlk Tetik → Onay → Bitiş (Adım) | Seviye | Min Z / Max P | b-pos Oran / STAI | Sonraki 30g Bağımsız `M>=5.0` / `M>=4.5` (50 km) |",
        "|---:|---|---|---:|---|---|---|",
    ])
    if persisted_episodes_list:
        for idx_ep, ep in enumerate(persisted_episodes_list, 1):
            m5_txt = ", ".join(
                f"M{e['magnitude']:.1f} {e['location']} ({e['time_utc']}, +{e['lead_days']}g, {e['dist_km']}km)"
                for e in ep["hit_span30_m5_ms"]
            ) or "-"
            m45_txt = ", ".join(
                f"M{e['magnitude']:.1f} ({e['time_utc']}, +{e['lead_days']}g)"
                for e in ep["hit_span30_m45_ms"]
            ) or "-"
            bpos_str = f"{ep['min_b_pos_ratio']:.3f}" if ep["min_b_pos_ratio"] is not None else "N/A"
            md_lines.append(
                f"| {idx_ep} | `{ep['node_key']}` {ep['location']} | {ep['first_trigger_date']} → {ep['confirmed_date']} → {ep['end_date']} ({ep['n_steps_active']}) | "
                f"{ep['max_alert_level']} | {ep['min_z_score']:.2f} / {ep['max_p_drop']:.3f} | {bpos_str} / {ep['any_stai_suspect']} | "
                f"**M>=5:** {m5_txt} <br> **M>=4.5:** {m45_txt} |"
            )
    else:
        md_lines.append("| - | Kalıcılık onayı alan epizot yok | - | - | - | - | - |")

    md_lines.extend([
        "",
        "### Kalıcılık Öncesi `M>=5.0` İsabet Eden 50 km Tekilleştirilmiş Tetikler",
        "| Tarih | Düğüm & Konum | Seviye | Z / P | STAI | İsabet Eden Bağımsız `M>=5.0` (+30g, 50 km) |",
        "|---|---|---|---:|---|---|",
    ])
    hit_trigs = [r for r in dedup_trigger_records if r["hit_m5_ms"]]
    if hit_trigs:
        for r in hit_trigs:
            ev_txt = "; ".join(
                f"M{e['magnitude']:.1f} {e['location']} ({e['time_utc']}, +{e['lead_days']}g, {e['dist_km']}km)"
                for e in r["m5_ms_events"]
            )
            md_lines.append(
                f"| {r['date']} | `{r['node_key']}` {r['location']} | {r['alert_level']} | {r['z_score']:.2f} / {r['p_drop']:.3f} | {r['stai_suspect']} | {ev_txt} |"
            )
    else:
        md_lines.append("| - | Hiçbir tekil tetik bağımsız M>=5.0 öncesinde düşmedi | - | - | - | - |")

    md_lines.append("")

    md_path = os.path.join(args.out_dir, "faz2_molchan_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"5/5 Raporlar kaydedildi:\n    JSON: {json_path}\n    MD  : {md_path}")
    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
