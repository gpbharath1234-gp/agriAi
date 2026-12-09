"""Unit tests for AgriAI core persistence, auth, scan history, and model helpers."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import core  # noqa: E402
from tests import test_gemini_features  # noqa: E402, F401
import gemini_features  # noqa: E402


def _sample_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(30, 120, 45)).save(buf, format="JPEG")
    return buf.getvalue()


class CorePersistenceTestCase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_agriai.db")
        self.prev_db = os.environ.get("CROPGUARD_DB")
        self.prev_pg = os.environ.pop("DATABASE_URL", None)
        os.environ["CROPGUARD_DB"] = self.db_path
        core._INITIALIZED_DBS.clear()
        core.init_db(force=True)

    def tearDown(self):
        if self.prev_db is not None:
            os.environ["CROPGUARD_DB"] = self.prev_db
        else:
            os.environ.pop("CROPGUARD_DB", None)
        if self.prev_pg is not None:
            os.environ["DATABASE_URL"] = self.prev_pg
        self.tmpdir.cleanup()

    def test_user_registration_auth_and_password_update(self):
        user = core.create_user("Farmer@Example.com", "Ravi Kumar", "StrongPass1")
        self.assertEqual(user["email"], "farmer@example.com")

        with self.assertRaises(core.DuplicateEmailError):
            core.create_user("farmer@example.com", "Ravi", "StrongPass1")

        self.assertIsNone(core.authenticate_user("farmer@example.com", "WrongPass1"))
        authed = core.authenticate_user("farmer@example.com", "StrongPass1")
        self.assertIsNotNone(authed)
        self.assertEqual(authed["name"], "Ravi Kumar")

        core.update_user_name(user["id"], "Ravi K")
        self.assertEqual(core.get_user_by_id(user["id"])["name"], "Ravi K")

        self.assertFalse(core.update_user_password(user["id"], "BadCurrent1", "NewPass123"))
        self.assertTrue(core.update_user_password(user["id"], "StrongPass1", "NewPass123"))
        self.assertIsNotNone(core.authenticate_user("farmer@example.com", "NewPass123"))

    def test_market_rates_and_scan_history_roundtrip(self):
        self.assertIsNone(core.get_market_rates_record())
        payload = {"prices": {"rice": 2350, "maize": 2100}, "date": "2026-12-08", "source": "Hubballi APMC"}
        core.save_market_rates_record(payload)
        self.assertEqual(core.get_market_rates_record()["source"], "Hubballi APMC")
        core.reset_market_rates_record()
        self.assertIsNone(core.get_market_rates_record())

        user = core.create_user("grower@example.com", "Asha", "GrowerPass1")
        scan_id = core.save_scan_record(
            user["id"],
            crop="tomato",
            label="tomato_early_blight",
            confidence=0.88,
            triage={"severity_score": 1.7},
            notes="spots on lower leaves",
        )
        core.update_scan_record(
            scan_id,
            user["id"],
            diagnosis={"summary_en": "Early blight signs", "summary_kn": "ಆರಂಭಿಕ ಅಂಗಮಾರಿ ಲಕ್ಷಣಗಳು"},
        )
        scans = core.list_user_scans(user["id"], limit=5)
        self.assertEqual(len(scans), 1)
        self.assertEqual(scans[0]["crop"], "tomato")
        self.assertEqual(scans[0]["triage"]["severity_score"], 1.7)
        self.assertEqual(scans[0]["diagnosis"]["summary_en"], "Early blight signs")

    def test_run_crop_model_with_mocked_keras_model(self):
        labels = ["rice_healthy", "rice_leaf_blast", "tomato_early_blight"]
        probs = np.array([0.15, 0.75, 0.10], dtype=np.float64)
        fake_model = MagicMock(return_value=[probs])

        with patch.object(core, "load_crop_model_and_labels", return_value=(fake_model, labels)):
            result = core.run_crop_model(_sample_jpeg_bytes(), "auto")

        self.assertEqual(result["crop"], "rice")
        self.assertAlmostEqual(result["crop_confidence"], 0.90)
        self.assertEqual(result["results"][0]["label"], "rice_leaf_blast")

        invalid = core.run_crop_model(b"not-an-image", "auto")
        self.assertIn("error", invalid)

    def test_diagnose_general_crop_for_extended_crops(self):
        payload = {
            "consistent_with_scan": True,
            "summary_en": "Coconut frond shows yellowing near tips.",
            "summary_kn": "ತೆಂಗಿನ ಗರಿಯಲ್ಲಿ ತುದಿಯ ಭಾಗ ಹಳದಿಯಾಗಿದೆ.",
            "visible_signs_en": ["Tip yellowing"],
            "visible_signs_kn": ["ತುದಿ ಹಳದಿ ಬಣ್ಣ"],
            "safe_next_steps_en": ["Check soil drainage"],
            "safe_next_steps_kn": ["ಮಣ್ಣಿನ ನೀರಿನ ಹರಿವು ಪರಿಶೀಲಿಸಿ"],
            "escalation_guidance_en": "Confirm with local KVK.",
            "escalation_guidance_kn": "ಸ್ಥಳೀಯ KVK ಸಂಪರ್ಕಿಸಿ.",
        }
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = SimpleNamespace(output_text=json.dumps(payload))
        with patch.object(gemini_features, "make_client", return_value=mock_client):
            report = gemini_features.diagnose_general_crop("test-key", _sample_jpeg_bytes())
        self.assertTrue(report.consistent_with_scan)
        self.assertIn("Coconut", report.summary_en)


if __name__ == "__main__":
    unittest.main()
