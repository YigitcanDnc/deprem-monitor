# -*- coding: utf-8 -*-
"""Offline smoke & harness verification tests for Sismik Radar (zero live DB/network calls)."""

from __future__ import annotations

from datetime import datetime, timedelta
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import api  # noqa: E402
import catalog_db  # noqa: E402
import seismic_engine  # noqa: E402
import telegram_bot  # noqa: E402


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module {name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


guard_pre_tool = _load_module("guard_pre_tool", REPO_ROOT / ".agent" / "hooks" / "guard_pre_tool.py")
stop_verify = _load_module("stop_verify", REPO_ROOT / ".agent" / "hooks" / "stop_verify.py")


class TestCatalogDBOffline(unittest.TestCase):
    def test_polygon_and_quarry_filters(self) -> None:
        self.assertTrue(catalog_db.point_in_turkey_polygon(39.93, 32.85))  # Ankara
        self.assertTrue(catalog_db.point_in_turkey_polygon(41.01, 28.97))  # Istanbul
        self.assertFalse(catalog_db.point_in_turkey_polygon(37.98, 23.72))  # Athens
        self.assertFalse(catalog_db.point_in_turkey_polygon(35.18, 33.38))  # Cyprus

        self.assertTrue(catalog_db.is_quarry_event("Taş Ocağı Patlatması"))
        self.assertTrue(catalog_db.is_quarry_event("Marmara Denizi", mag_type="QB"))
        self.assertFalse(catalog_db.is_quarry_event("Marmara Denizi", mag_type="ML"))

    def test_temp_db_upsert_persistence_and_cooldown(self) -> None:
        now_utc = datetime.now(catalog_db.UTC_TZ).replace(tzinfo=None)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test_sismik.db")
            created_path = catalog_db.init_db(db_path)
            self.assertEqual(created_path, db_path)

            events = [
                {
                    "eventID": "ev-1",
                    "dt_utc": now_utc - timedelta(hours=2),
                    "latitude": 39.00,
                    "longitude": 29.00,
                    "depth": 8.5,
                    "magnitude": 3.4,
                    "type": "ML",
                    "location": "Kütahya Merkez",
                },
                {
                    "eventID": "ev-2",
                    "dt_utc": now_utc - timedelta(hours=1),
                    "latitude": 39.05,
                    "longitude": 29.05,
                    "depth": 11.0,
                    "magnitude": 2.9,
                    "type": "ML",
                    "location": "Simav (Kütahya)",
                },
                {
                    "eventID": "ev-3",
                    "dt_utc": now_utc - timedelta(minutes=30),
                    "latitude": 38.95,
                    "longitude": 29.10,
                    "depth": 7.0,
                    "magnitude": 1.8,
                    "type": "QB",
                    "location": "Taş Ocağı Patlatması",
                },
            ]

            with catalog_db.open_connection(db_path) as conn:
                inserted = catalog_db.upsert_events(conn, events)
                self.assertEqual(inserted, 3)

                stats = catalog_db.get_db_stats(conn)
                self.assertEqual(stats["total_events"], 3)
                self.assertEqual(stats["events_24h"], 3)
                self.assertAlmostEqual(stats["max_magnitude_24h"], 3.4, places=1)

                recent = catalog_db.get_recent_earthquakes(conn, hours=24)
                self.assertEqual(len(recent), 3)

                catalog_db.record_alert_sent(conn, "39.00,29.00", "orange", 60, sent_at_utc=now_utc)
                cooldowns = catalog_db.load_alert_cooldowns(conn, cooldown_seconds=3600)
                self.assertIn("39.00,29.00", cooldowns)

                initial_ids = [f"init-{i}" for i in range(60)]
                confirmed_1, new_1, hrs_1 = catalog_db.update_node_persistence(
                    conn,
                    "39.00,29.00",
                    "orange",
                    initial_ids,
                    min_new_events=15,
                    min_hours=48.0,
                    now_utc=now_utc,
                )
                self.assertEqual((confirmed_1, new_1, hrs_1), (False, 0, 0.0))

                updated_ids = initial_ids[15:] + [f"new-{i}" for i in range(15)]
                confirmed_2, new_2, _ = catalog_db.update_node_persistence(
                    conn,
                    "39.00,29.00",
                    "orange",
                    updated_ids,
                    min_new_events=15,
                    min_hours=48.0,
                    now_utc=now_utc + timedelta(hours=1),
                )
                self.assertTrue(confirmed_2)
                self.assertEqual(new_2, 15)


class TestSeismicEngineOffline(unittest.TestCase):
    def test_decluster_uhrhammer_forward_only(self) -> None:
        base_t = pd.Timestamp("2026-01-10 12:00:00")
        df = pd.DataFrame(
            [
                {"event_id": "foreshock", "latitude": 39.00, "longitude": 29.00, "magnitude": 2.9, "ParsedDate": base_t - pd.Timedelta(hours=2)},
                {"event_id": "mainshock", "latitude": 39.00, "longitude": 29.00, "magnitude": 5.2, "ParsedDate": base_t},
                {"event_id": "after_1", "latitude": 39.02, "longitude": 29.02, "magnitude": 3.1, "ParsedDate": base_t + pd.Timedelta(hours=1)},
                {"event_id": "after_2", "latitude": 39.03, "longitude": 29.03, "magnitude": 2.8, "ParsedDate": base_t + pd.Timedelta(hours=2)},
                {"event_id": "distant", "latitude": 41.00, "longitude": 32.00, "magnitude": 3.0, "ParsedDate": base_t + pd.Timedelta(hours=3)},
            ]
        )
        declustered = seismic_engine.decluster_dataframe(df)
        kept_ids = set(declustered["event_id"].tolist())
        self.assertEqual(kept_ids, {"foreshock", "mainshock", "distant"})

    def test_aki_utsu_b_positive_and_evaluate_live_nodes(self) -> None:
        rng = np.random.default_rng(42)
        exp_samples = rng.exponential(scale=1.0 / (1.0 * np.log(10.0)), size=120)
        mags = np.round(np.clip(1.5 + exp_samples, 1.5, 2.7), 1)
        # Ensure magnitudes >= 1.5 and enough positive differences for b-positive
        mc = seismic_engine.estimate_mc_gft95(mags, min_events=30)
        self.assertIsNotNone(mc)

        b_val, sigma_b, n_valid, sum_excess = seismic_engine.calculate_b_aki_utsu(mags, 1.5)
        self.assertIsNotNone(b_val)
        self.assertIsNotNone(sigma_b)
        self.assertEqual(n_valid, 120)
        self.assertGreater(sum_excess, 0.0)
        self.assertGreater(b_val, 0.5)

        b_pos, sigma_pos, n_pos = seismic_engine.calculate_b_positive(mags, dm_min=0.2, min_diffs=20)
        self.assertIsNotNone(b_pos)
        self.assertIsNotNone(sigma_pos)
        self.assertGreaterEqual(n_pos, 20)

        now_utc = datetime(2026, 6, 1, 12, 0, 0)
        rows = []
        for idx, mag in enumerate(mags):
            rows.append(
                {
                    "event_id": f"syn-{idx}",
                    "latitude": 39.0 + float(rng.uniform(-0.20, 0.20)),
                    "longitude": 29.0 + float(rng.uniform(-0.20, 0.20)),
                    "magnitude": float(mag),
                    "location": "Kütahya Test",
                    "ParsedDate": now_utc - timedelta(days=120 - idx),
                }
            )
        df_live = pd.DataFrame(rows)
        baselines = {
            "39.00,29.00": {
                "node_key": "39.00,29.00",
                "lat": 39.0,
                "lon": 29.0,
                "mc": 1.5,
                "b_baseline": 1.8,
                "sigma_baseline": 0.08,
                "sigma_natural": 0.08,
                "b_pos_baseline": 1.8,
                "location_hint": "Kütahya Test",
            }
        }
        res = seismic_engine.evaluate_live_nodes(df_live, baselines, now_utc=now_utc)
        self.assertIn("count", res)
        self.assertIn("evaluated_nodes", res)
        self.assertIn("anomalies", res)
        self.assertEqual(res["evaluated_nodes"], 1)


class TestApiOfflineSmoke(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmpdir.name) / "api_smoke.db")
        catalog_db.init_db(self.db_path)

        now_utc = datetime.now(catalog_db.UTC_TZ).replace(tzinfo=None)
        with catalog_db.open_connection(self.db_path) as conn:
            catalog_db.upsert_events(
                conn,
                [
                    {
                        "eventID": "smoke-1",
                        "dt_utc": now_utc - timedelta(hours=2),
                        "latitude": 39.90,
                        "longitude": 32.85,
                        "depth": 10.0,
                        "magnitude": 3.1,
                        "type": "ML",
                        "location": "Ankara Test",
                    },
                    {
                        "eventID": "smoke-2",
                        "dt_utc": now_utc - timedelta(hours=1),
                        "latitude": 40.95,
                        "longitude": 29.00,
                        "depth": 9.0,
                        "magnitude": 2.7,
                        "type": "ML",
                        "location": "Marmara Test",
                    },
                ],
            )

        self._env_patch = patch.dict(
            os.environ,
            {
                "SISMIK_DB_PATH": self.db_path,
                "GOOGLE_MAPS_API_KEY": "DUMMY_MAPS_TEST_KEY",
            },
        )
        self._env_patch.start()
        self._fetch_patch = patch.object(api, "fetch_live_data", return_value=None)
        self._tg_patch = patch.object(api, "send_telegram_alert", return_value=False)
        self._usgs_patch = patch.object(api, "_fetch_usgs_diagnostic_count", return_value=0)
        self._ai_patch = patch.object(api, "generate_seismic_ai_commentary", return_value="Offline mock")
        self._fetch_patch.start()
        self._tg_patch.start()
        self._usgs_patch.start()
        self._ai_patch.start()

        # Instantiate without context manager so lifespan does not seed CSV or spawn background tasks.
        self.client = TestClient(api.app)

    def tearDown(self) -> None:
        self._ai_patch.stop()
        self._usgs_patch.stop()
        self._tg_patch.stop()
        self._fetch_patch.stop()
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def test_root_and_api_endpoints(self) -> None:
        root_resp = self.client.get("/")
        self.assertEqual(root_resp.status_code, 200)
        self.assertEqual(root_resp.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(root_resp.headers.get("X-Frame-Options"), "SAMEORIGIN")
        self.assertIn("DUMMY_MAPS_TEST_KEY", root_resp.text)
        self.assertNotIn("{{GOOGLE_MAPS_API_KEY}}", root_resp.text)

        health_resp = self.client.get("/api/health")
        self.assertEqual(health_resp.status_code, 200)
        health = health_resp.json()
        self.assertEqual(health["status"], "healthy")
        self.assertEqual(health["monitoring_mode"], "info-panel-neutral")
        self.assertEqual(health["decluster_method"], "uhrhammer-1986")
        self.assertTrue(str(health["last_update"]).endswith("+03:00"))
        self.assertEqual(health["gemini_model"], "gemini-4-hydrogen")

        eq_resp = self.client.get("/api/earthquakes")
        self.assertEqual(eq_resp.status_code, 200)
        eqs = eq_resp.json()["earthquakes"]
        self.assertEqual(len(eqs), 2)

        anom_resp = self.client.get("/api/anomalies")
        self.assertEqual(anom_resp.status_code, 200)
        anom = anom_resp.json()
        self.assertIn("count", anom)
        self.assertIn("evaluated_nodes", anom)
        self.assertIn("anomalies", anom)


class TestHarnessHooks(unittest.TestCase):
    def test_pre_tool_guard_deny_and_allow(self) -> None:
        denied_cases = [
            ("git push origin main", "agent/test"),
            ("git push --force origin agent/test", "agent/test"),
            ("git merge agent/test", "main"),
            ('sqlite3 data/sismik_radar.db "DROP TABLE earthquakes"', "agent/test"),
            ("curl https://api.telegram.org/bot12345/sendMessage", "agent/test"),
            ("gcloud compute ssh deprem-monitor-vm", "agent/test"),
            ("Remove-Item .env", "agent/test"),
        ]
        for cmd, branch in denied_cases:
            res = guard_pre_tool.evaluate_command(cmd, branch)
            self.assertEqual(res["decision"], "deny", f"Expected deny for: {cmd}")

        allowed_cases = [
            ("git status", "agent/test"),
            ("git diff", "main"),
            ("python scripts/verify_harness.py", "agent/test"),
            (r".\.venv\Scripts\python.exe -m unittest discover -s tests -v", "agent/test"),
        ]
        for cmd, branch in allowed_cases:
            res = guard_pre_tool.evaluate_command(cmd, branch)
            self.assertEqual(res["decision"], "allow", f"Expected allow for: {cmd}")

    def test_stop_verify_receipt_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_root = Path(tmpdir)
            (fake_root / ".agent").mkdir(parents=True, exist_ok=True)
            ws_state = {
                "branch": "agent/demo",
                "head_commit": "abc123",
                "dirty_files": ["api.py"],
                "branch_diff_files": ["api.py"],
                "has_changes": True,
                "fingerprint": "fp-demo-1",
            }

            # User cancellation always allowed
            self.assertEqual(
                stop_verify.evaluate_stop({"terminationReason": "USER_CANCELED"}, fake_root, ws_state)["decision"],
                "allow",
            )

            # Missing receipt forces continue
            self.assertEqual(
                stop_verify.evaluate_stop({"terminationReason": "NO_TOOL_CALL"}, fake_root, ws_state)["decision"],
                "continue",
            )

            # Valid passed receipt allows stop
            (fake_root / ".agent" / "receipt.json").write_text(
                json.dumps(
                    {
                        "status": "passed",
                        "branch": "agent/demo",
                        "branch_policy_ok": True,
                        "workspace_fingerprint": "fp-demo-1",
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                stop_verify.evaluate_stop({"terminationReason": "NO_TOOL_CALL"}, fake_root, ws_state)["decision"],
                "allow",
            )

            # Stale fingerprint forces continue
            stale_state = {**ws_state, "fingerprint": "fp-demo-2"}
            self.assertEqual(
                stop_verify.evaluate_stop({"terminationReason": "NO_TOOL_CALL"}, fake_root, stale_state)["decision"],
                "continue",
            )

            # Blocked receipt matching current fingerprint allows clean stop (3-strike brake)
            (fake_root / ".agent" / "receipt.json").write_text(
                json.dumps(
                    {
                        "status": "blocked",
                        "branch": "agent/demo",
                        "workspace_fingerprint": "fp-demo-2",
                        "consecutive_failures": 3,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                stop_verify.evaluate_stop({"terminationReason": "NO_TOOL_CALL"}, fake_root, stale_state)["decision"],
                "allow",
            )


class TestTelegramRegionBotOffline(unittest.TestCase):
    def setUp(self) -> None:
        self.baselines = {
            "38.50,27.25": {
                "node_key": "38.50,27.25",
                "lat": 38.5,
                "lon": 27.25,
                "mc": 1.5,
                "b_baseline": 1.0,
                "sigma_baseline": 0.06,
                "sigma_natural": 0.06,
                "b_pos_baseline": 1.0,
                "location_hint": "Bornova (İzmir)",
            },
            "37.50,35.25": {
                "node_key": "37.50,35.25",
                "lat": 37.5,
                "lon": 35.25,
                "mc": 1.5,
                "b_baseline": 1.05,
                "sigma_baseline": 0.06,
                "sigma_natural": 0.06,
                "b_pos_baseline": 1.05,
                "location_hint": "Aladağ (Adana)",
            },
            "40.75,29.75": {
                "node_key": "40.75,29.75",
                "lat": 40.75,
                "lon": 29.75,
                "mc": 1.5,
                "b_baseline": 0.95,
                "sigma_baseline": 0.06,
                "sigma_natural": 0.06,
                "b_pos_baseline": 0.95,
                "location_hint": "Körfez (Kocaeli)",
            },
            "36.25,36.25": {
                "node_key": "36.25,36.25",
                "lat": 36.25,
                "lon": 36.25,
                "mc": 1.6,
                "b_baseline": 0.90,
                "sigma_baseline": 0.06,
                "sigma_natural": 0.06,
                "b_pos_baseline": 0.90,
                "location_hint": "Defne (Hatay)",
            },
            "39.00,29.00": {
                "node_key": "39.00,29.00",
                "lat": 39.0,
                "lon": 29.0,
                "mc": 1.5,
                "b_baseline": 1.80,
                "sigma_baseline": 0.06,
                "sigma_natural": 0.06,
                "b_pos_baseline": 1.80,
                "location_hint": "Simav (Kütahya)",
            },
        }

    def test_normalize_tr_and_resolve_region_nodes(self) -> None:
        self.assertEqual(telegram_bot.normalize_tr("İZMİR / Bornova Şube"), "izmir bornova sube")
        self.assertEqual(telegram_bot.normalize_tr("Aladağ (Çukurova)"), "aladag cukurova")

        lbl_izmir, keys_izmir = telegram_bot.resolve_region_nodes("İzmir", self.baselines)
        self.assertEqual(lbl_izmir, "İzmir")
        self.assertIn("38.50,27.25", keys_izmir)

        _, keys_izmir_lower = telegram_bot.resolve_region_nodes("izmir", self.baselines)
        self.assertEqual(keys_izmir_lower, keys_izmir)

        _, keys_aladag = telegram_bot.resolve_region_nodes("Aladağ", self.baselines)
        self.assertIn("37.50,35.25", keys_aladag)

        lbl_marmara, keys_marmara = telegram_bot.resolve_region_nodes("Marmara", self.baselines)
        self.assertEqual(lbl_marmara, "Marmara Bölgesi")
        self.assertIn("40.75,29.75", keys_marmara)

        lbl_coord, keys_coord = telegram_bot.resolve_region_nodes("39.00, 29.00", self.baselines)
        self.assertEqual(lbl_coord, "39.00, 29.00")
        self.assertEqual(keys_coord[0], "39.00,29.00")

        _, keys_unknown = telegram_bot.resolve_region_nodes("Atlantis Okyanusu", self.baselines)
        self.assertEqual(keys_unknown, [])

    def test_evaluate_region_nodes_states(self) -> None:
        rng = np.random.default_rng(7)
        now_utc = datetime(2026, 6, 1, 12, 0, 0)
        rows = []
        # 80 synthetic events for Simav (Kütahya) anomaly node (low b ≈ 0.54 vs baseline=1.80)
        mags_anom = [1.5 + 0.3 * (i % 6) for i in range(80)]
        for i, mag in enumerate(mags_anom):
            rows.append(
                {
                    "event_id": f"k-{i}",
                    "latitude": 39.0 + float(rng.uniform(-0.12, 0.12)),
                    "longitude": 29.0 + float(rng.uniform(-0.12, 0.12)),
                    "magnitude": round(float(mag), 1),
                    "location": "Simav (Kütahya)",
                    "ParsedDate": now_utc - timedelta(days=80 - i),
                }
            )
        # 80 synthetic events for Bornova (İzmir) normal node (high b ≈ 1.74 vs baseline=1.00)
        mags_norm = [1.5 + 0.1 * (i % 5) for i in range(80)]
        for i, mag in enumerate(mags_norm):
            rows.append(
                {
                    "event_id": f"i-{i}",
                    "latitude": 38.5 + float(rng.uniform(-0.12, 0.12)),
                    "longitude": 27.25 + float(rng.uniform(-0.12, 0.12)),
                    "magnitude": round(float(mag), 1),
                    "location": "Bornova (İzmir)",
                    "ParsedDate": now_utc - timedelta(days=80 - i),
                }
            )
        # Only 5 recent events for Defne (Hatay) -> insufficient sample
        for i in range(5):
            rows.append(
                {
                    "event_id": f"h-{i}",
                    "latitude": 36.25,
                    "longitude": 36.25,
                    "magnitude": 2.4 + 0.2 * i,
                    "location": "Defne (Hatay)",
                    "ParsedDate": now_utc - timedelta(days=2, hours=i),
                }
            )
        df = pd.DataFrame(rows)

        rep_anom = seismic_engine.evaluate_region_nodes(df, self.baselines, ["39.00,29.00"], now_utc=now_utc)
        self.assertTrue(rep_anom["found"])
        p_anom = rep_anom["primary_node"]
        self.assertIn(p_anom["alert_level"], ("yellow", "orange", "red"))
        self.assertIn("observed_since_tr", p_anom)
        self.assertGreater(p_anom["events_7d"], 0)

        rep_norm = seismic_engine.evaluate_region_nodes(df, self.baselines, ["38.50,27.25"], now_utc=now_utc)
        self.assertEqual(rep_norm["primary_node"]["alert_level"], "normal")
        self.assertGreater(rep_norm["primary_node"]["events_30d"], 0)

        rep_insuff = seismic_engine.evaluate_region_nodes(df, self.baselines, ["36.25,36.25"], now_utc=now_utc)
        self.assertEqual(rep_insuff["primary_node"]["alert_level"], "insufficient")
        self.assertEqual(rep_insuff["primary_node"]["events_7d"], 5)

    def test_telegram_commands_and_authorization(self) -> None:
        allowed = telegram_bot.parse_allowed_chat_ids("111222", "333444, ")
        self.assertTrue(telegram_bot.is_chat_authorized("111222", allowed))
        self.assertTrue(telegram_bot.is_chat_authorized(333444, allowed))
        self.assertFalse(telegram_bot.is_chat_authorized("999999", allowed))
        self.assertFalse(telegram_bot.is_chat_authorized("111222", set()))

        sample_report_normal = (
            "İzmir",
            {
                "found": True,
                "evaluated_at_tr": "2026-12-04T14:30:00+03:00",
                "node_count": 1,
                "primary_node": {
                    "location": "Bornova (İzmir)",
                    "grid_key": "38.50,27.25",
                    "alert_level": "normal",
                    "description": "1.02 ±0.08",
                    "earthquake_count": 60,
                    "window_days_span": 85.0,
                    "baseline": 1.0,
                    "mc_fixed": 1.5,
                    "z_score": 0.15,
                    "p_drop": 0.08,
                    "b_positive": 1.05,
                    "stai_suspect": False,
                    "events_7d": 12,
                    "max_mag_7d": 3.2,
                    "events_30d": 44,
                    "max_mag_30d": 3.8,
                },
                "nodes": [],
            },
        )
        unmatched_report = ("Atlantis", {"found": False, "node_count": 0, "primary_node": None, "nodes": []})

        def fake_region_fn(q: str):
            norm = telegram_bot.normalize_tr(q)
            if norm in ("izmir", "hatay"):
                return sample_report_normal if norm == "izmir" else ("Hatay", sample_report_normal[1])
            return unmatched_report

        def fake_anoms_fn():
            return {
                "count": 1,
                "evaluated_nodes": 300,
                "anomalies": [
                    {
                        "alert_level": "orange",
                        "location": "Simav (Kütahya)",
                        "description": "0.65 ±0.07",
                        "z_score": -2.4,
                        "observed_since_tr": "01.12.2026 10:00",
                    }
                ],
            }

        ai_calls: list[str] = []

        def fake_ai_fn(node: dict) -> str:
            ai_calls.append(node["grid_key"])
            return "Özet: Rutin İzleme — Test AI yorumu.\n\nDetay satırı."

        help_txt = telegram_bot.handle_telegram_command(
            "/start",
            node_baselines=self.baselines,
            get_region_report_fn=fake_region_fn,
            get_active_anomalies_fn=fake_anoms_fn,
        )
        self.assertIn("/durum İzmir", help_txt)

        ozet_txt = telegram_bot.handle_telegram_command(
            "/ozet",
            node_baselines=self.baselines,
            get_region_report_fn=fake_region_fn,
            get_active_anomalies_fn=fake_anoms_fn,
        )
        self.assertIn("Simav (Kütahya)", ozet_txt)

        durum_txt = telegram_bot.handle_telegram_command(
            "/durum@sismikyigit_bot İzmir",
            node_baselines=self.baselines,
            get_region_report_fn=fake_region_fn,
            get_active_anomalies_fn=fake_anoms_fn,
            get_ai_commentary_fn=fake_ai_fn,
        )
        self.assertIn("Bornova (İzmir)", durum_txt)
        self.assertIn("Rutin İzleme", durum_txt)
        self.assertEqual(ai_calls, [])

        plain_txt = telegram_bot.handle_telegram_command(
            "Hatay",
            node_baselines=self.baselines,
            get_region_report_fn=fake_region_fn,
            get_active_anomalies_fn=fake_anoms_fn,
        )
        self.assertIn("Bölge Durumu: Hatay", plain_txt)

        ai_txt = telegram_bot.handle_telegram_command(
            "/yorum İzmir",
            node_baselines=self.baselines,
            get_region_report_fn=fake_region_fn,
            get_active_anomalies_fn=fake_anoms_fn,
            get_ai_commentary_fn=fake_ai_fn,
        )
        self.assertIn("Test AI yorumu", ai_txt)
        self.assertEqual(ai_calls, ["38.50,27.25"])

        unknown_txt = telegram_bot.handle_telegram_command(
            "/durum Atlantis",
            node_baselines=self.baselines,
            get_region_report_fn=fake_region_fn,
            get_active_anomalies_fn=fake_anoms_fn,
        )
        self.assertIn("Bölge Eşleşmedi", unknown_txt)

    def test_region_status_api_endpoint_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "region_api.db")
            catalog_db.init_db(db_path)
            now_utc = datetime.now(catalog_db.UTC_TZ).replace(tzinfo=None)
            with catalog_db.open_connection(db_path) as conn:
                catalog_db.upsert_events(
                    conn,
                    [
                        {
                            "eventID": f"kut-{idx}",
                            "dt_utc": now_utc - timedelta(days=1, hours=idx),
                            "latitude": 39.02,
                            "longitude": 29.02,
                            "depth": 8.0,
                            "magnitude": 2.8,
                            "type": "ML",
                            "location": "Simav (Kütahya)",
                        }
                        for idx in range(3)
                    ],
                )

            with (
                patch.dict(os.environ, {"SISMIK_DB_PATH": db_path, "SISMIK_HARNESS_OFFLINE": "1"}),
                patch.dict(api.baseline_nodes_025, self.baselines, clear=True),
            ):
                client = TestClient(api.app)
                bad = client.get("/api/region-status")
                self.assertEqual(bad.status_code, 400)

                resp = client.get("/api/region-status?q=Kütahya")
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertTrue(body["found"])
                self.assertEqual(body["primary_node"]["grid_key"], "39.00,29.00")
                self.assertEqual(body["primary_node"]["events_7d"], 3)


if __name__ == "__main__":
    unittest.main()
