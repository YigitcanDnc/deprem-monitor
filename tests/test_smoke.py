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


if __name__ == "__main__":
    unittest.main()
