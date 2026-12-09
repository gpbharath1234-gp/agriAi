"""Unit tests for AgriAI Gemini API integrations."""

from __future__ import annotations

import base64
import io
import json
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_stub_modules():
    """Provide lightweight stubs when google-genai or pydantic aren't installed in test env."""
    if "google" not in sys.modules:
        google_pkg = types.ModuleType("google")
        genai_mod = types.ModuleType("google.genai")
        genai_mod.Client = MagicMock()
        google_pkg.genai = genai_mod
        sys.modules["google"] = google_pkg
        sys.modules["google.genai"] = genai_mod
    if "pydantic" not in sys.modules:
        pydantic_mod = types.ModuleType("pydantic")

        class _BaseModel:
            def __init__(self, **kwargs):
                for key, val in kwargs.items():
                    setattr(self, key, val)

            def model_dump(self):
                return dict(self.__dict__)

            @classmethod
            def model_json_schema(cls):
                return {"type": "object", "properties": {}}

            @classmethod
            def model_validate_json(cls, raw):
                return cls(**json.loads(raw))

        pydantic_mod.BaseModel = _BaseModel
        pydantic_mod.Field = lambda **kwargs: None
        sys.modules["pydantic"] = pydantic_mod


_ensure_stub_modules()
import gemini_features  # noqa: E402


def _make_sample_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (1200, 900), color=(42, 110, 52)).save(buf, format="PNG")
    return buf.getvalue()


class GeminiFeaturesTestCase(unittest.TestCase):
    def setUp(self):
        gemini_features._WORKING_MODEL_BY_KEY.clear()

    def test_resolve_model_replaces_deprecated_models(self):
        self.assertEqual(gemini_features.resolve_model(None), "gemini-4-hydrogen")
        self.assertEqual(gemini_features.resolve_model(""), "gemini-4-hydrogen")
        self.assertEqual(gemini_features.resolve_model("gemini-2.5-flash"), "gemini-4-hydrogen")
        self.assertEqual(gemini_features.resolve_model("gemini-2.0-flash"), "gemini-4-hydrogen")
        self.assertEqual(gemini_features.resolve_model("gemini-1.5-pro"), "gemini-4-hydrogen")
        self.assertEqual(gemini_features.resolve_model("gemini-4-neon"), "gemini-4-neon")

    def test_prepare_jpeg_bytes_resizes_large_images(self):
        raw = _make_sample_png_bytes()
        jpeg_bytes = gemini_features.prepare_jpeg_bytes(raw, max_size=768)
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            self.assertEqual(img.format, "JPEG")
            self.assertLessEqual(max(img.size), 768)

    def test_triage_crop_photo_uses_decisions_api_v1beta(self):
        mock_client = MagicMock()
        mock_client.decisions.create.return_value = SimpleNamespace(
            answers={
                "is_crop_photo": SimpleNamespace(noul=0.97, confidence=0.97),
                "photo_clear": SimpleNamespace(noul=0.91, confidence=0.91),
                "disease_signs_visible": SimpleNamespace(noul=0.84, confidence=0.84),
                "crop_match": SimpleNamespace(choice="tomato", confidence=0.92),
                "severity_level": SimpleNamespace(
                    score=2.1,
                    legend={
                        "0": "Healthy or no clear signs",
                        "1": "Mild early spots or stress",
                        "2": "Moderate spread on foliage or fruit",
                        "3": "Severe damage needing urgent expert check",
                    },
                    confidence=0.88,
                ),
            }
        )
        with patch.object(gemini_features, "make_client", return_value=mock_client) as mock_make:
            result = gemini_features.triage_crop_photo(
                "test-key", _make_sample_png_bytes(), expected_crop="tomato", notes="spots on lower leaves"
            )

        mock_make.assert_called_once_with("test-key", api_version="v1beta")
        call_kwargs = mock_client.decisions.create.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-decision-1")
        self.assertIn("severity_level", call_kwargs["questions"])
        self.assertAlmostEqual(result["is_crop_photo"], 0.97)
        self.assertEqual(result["crop_match"], "tomato")
        self.assertEqual(result["severity_label"], "Moderate spread on foliage or fruit")
        self.assertTrue(result["escalate_recommended"])

    def test_diagnose_crop_photo_returns_structured_bilingual_report(self):
        payload = {
            "consistent_with_scan": True,
            "summary_en": "Spots on lower tomato leaves align with early blight screening signs.",
            "summary_kn": "ಕೆಳಗಿನ ಟೊಮೇಟೊ ಎಲೆಗಳ ಮೇಲಿನ ಮಚ್ಚೆಗಳು ಆರಂಭಿಕ ಅಂಗಮಾರಿ ಲಕ್ಷಣಗಳಿಗೆ ಹೊಂದುತ್ತವೆ.",
            "visible_signs_en": ["Concentric brown spots", "Mild yellowing around lesions"],
            "visible_signs_kn": ["ವೃತ್ತಾಕಾರದ ಕಂದು ಮಚ್ಚೆಗಳು", "ಮಚ್ಚೆಗಳ ಸುತ್ತ ಹಳದಿ ಬಣ್ಣ"],
            "safe_next_steps_en": ["Remove heavily spotted lower leaves", "Water at soil level"],
            "safe_next_steps_kn": ["ಹೆಚ್ಚು ಮಚ್ಚೆಯಿರುವ ಕೆಳ ಎಲೆಗಳನ್ನು ತೆಗೆಯಿರಿ", "ಬೇರುಗಳ ಬಳಿ ಮಾತ್ರ ನೀರು ಹಾಯಿಸಿ"],
            "escalation_guidance_en": "Consult your local KVK if spots spread to upper canopy.",
            "escalation_guidance_kn": "ಮೇಲಿನ ಎಲೆಗಳಿಗೆ ಹರಡಿದರೆ ಸ್ಥಳೀಯ KVK ಸಂಪರ್ಕಿಸಿ.",
        }
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = SimpleNamespace(output_text=json.dumps(payload))

        with patch.object(gemini_features, "make_client", return_value=mock_client) as mock_make:
            report = gemini_features.diagnose_crop_photo(
                "test-key",
                _make_sample_png_bytes(),
                crop_name="Tomato",
                scan_label="tomato_early_blight",
                scan_confidence=0.86,
            )

        mock_make.assert_called_once_with("test-key")
        call_kwargs = mock_client.interactions.create.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-4-hydrogen")
        self.assertEqual(call_kwargs["response_format"]["mime_type"], "application/json")
        self.assertTrue(report.consistent_with_scan)
        self.assertEqual(report.summary_en, payload["summary_en"])
        self.assertEqual(report.summary_kn, payload["summary_kn"])

    def test_transcribe_and_synthesize_voice_features(self):
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = SimpleNamespace(output_text="ಟೊಮೇಟೊ ಎಲೆ ಹಳದಿಯಾಗಿದೆ")
        with patch.object(gemini_features, "make_client", return_value=mock_client) as mock_make:
            transcript = gemini_features.transcribe_field_audio(
                "test-key", b"RIFFfakewav", mime_type="audio/wav", language="ಕನ್ನಡ"
            )
        mock_make.assert_called_once_with("test-key", api_version="v1beta")
        t_kwargs = mock_client.interactions.create.call_args.kwargs
        self.assertEqual(t_kwargs["model"], "gemini-3.5-transcribe")
        self.assertEqual(t_kwargs["generation_config"]["transcription_config"]["language_codes"], ["kn-IN", "en-IN"])
        self.assertEqual(transcript, "ಟೊಮೇಟೊ ಎಲೆ ಹಳದಿಯಾಗಿದೆ")

        fake_wav = b"RIFF1234WAVE"
        mock_tts_client = MagicMock()
        mock_tts_client.interactions.create.return_value = SimpleNamespace(
            output_audio=SimpleNamespace(data=base64.b64encode(fake_wav).decode("ascii"))
        )
        with patch.object(gemini_features, "make_client", return_value=mock_tts_client):
            wav_out = gemini_features.synthesize_guidance_audio("test-key", "Keep leaves dry.", language="English")
        tts_kwargs = mock_tts_client.interactions.create.call_args.kwargs
        self.assertEqual(tts_kwargs["model"], "gemini-3.8-flash-tts")
        self.assertEqual(tts_kwargs["response_format"], {"type": "audio"})
        self.assertEqual(wav_out, fake_wav)

    def test_ask_field_advisor_extracts_citations_and_preserves_interaction_id(self):
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = SimpleNamespace(
            id="int_turn_2",
            output_text="Arecanut modal rate in Shivamogga APMC is around Rs 46,000/quintal.",
            steps=[
                SimpleNamespace(type="google_search_call", arguments={"queries": ["Shivamogga APMC arecanut rate today"]}),
                SimpleNamespace(
                    type="model_output",
                    content=[
                        SimpleNamespace(
                            type="text",
                            text="...",
                            annotations=[
                                SimpleNamespace(
                                    type="url_citation",
                                    title="krishimaratavahini.karnataka.gov.in",
                                    url="https://krishimaratavahini.karnataka.gov.in/",
                                ),
                                SimpleNamespace(
                                    type="url_citation",
                                    title="duplicate",
                                    url="https://krishimaratavahini.karnataka.gov.in/",
                                ),
                            ],
                        )
                    ],
                ),
            ],
        )
        with patch.object(gemini_features, "make_client", return_value=mock_client):
            res = gemini_features.ask_field_advisor(
                "test-key",
                "What about today's rate?",
                language="English",
                location="Shivamogga",
                crop="Arecanut",
                previous_interaction_id="int_turn_1",
            )

        kwargs = mock_client.interactions.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "gemini-3.5-flash-lite")
        self.assertEqual(kwargs["generation_config"]["thinking_level"], "minimal")
        self.assertEqual(kwargs["previous_interaction_id"], "int_turn_1")
        self.assertEqual(kwargs["tools"], [{"type": "google_search"}])
        self.assertEqual(res["interaction_id"], "int_turn_2")
        self.assertEqual(len(res["citations"]), 1)
        self.assertEqual(res["search_queries"], ["Shivamogga APMC arecanut rate today"])

    def test_should_use_google_search_and_streaming_advisor(self):
        self.assertTrue(gemini_features.should_use_google_search("Today's tomato mandi price in Mysuru"))
        self.assertFalse(gemini_features.should_use_google_search("How far apart should I plant ragi?"))

        stream_events = [
            SimpleNamespace(event_type="interaction.created", interaction=SimpleNamespace(id="int_stream_1")),
            SimpleNamespace(event_type="step.delta", delta=SimpleNamespace(type="text", text="Plant rows ")),
            SimpleNamespace(event_type="step.delta", delta=SimpleNamespace(type="text", text="25 cm apart.")),
            SimpleNamespace(event_type="interaction.completed"),
        ]
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = iter(stream_events)
        meta = {}
        with patch.object(gemini_features, "make_client", return_value=mock_client):
            chunks = list(
                gemini_features.stream_field_advisor(
                    "test-key",
                    "How far apart should I plant ragi?",
                    language="English",
                    meta_out=meta,
                )
            )
        self.assertEqual("".join(chunks), "Plant rows 25 cm apart.")
        self.assertEqual(meta["interaction_id"], "int_stream_1")
        self.assertFalse(meta["used_search"])
        create_kwargs = mock_client.interactions.create.call_args.kwargs
        self.assertTrue(create_kwargs["stream"])
        self.assertNotIn("tools", create_kwargs)

    def test_diagnose_crop_fast_and_translate_on_demand(self):
        fast_payload = {
            "consistent_with_scan": True,
            "summary": "Spots align with early blight.",
            "visible_signs": ["Dark concentric spots"],
            "safe_next_steps": ["Remove affected lower leaves"],
            "escalation_guidance": "Ask local KVK if spreading.",
        }
        kn_payload = {
            "consistent_with_scan": True,
            "summary": "ಮಚ್ಚೆಗಳು ಆರಂಭಿಕ ಅಂಗಮಾರಿಗೆ ಹೊಂದುತ್ತವೆ.",
            "visible_signs": ["ಕಪ್ಪು ವೃತ್ತಾಕಾರದ ಮಚ್ಚೆಗಳು"],
            "safe_next_steps": ["ಹಾನಿಗೊಂಡ ಕೆಳ ಎಲೆಗಳನ್ನು ತೆಗೆಯಿರಿ"],
            "escalation_guidance": "ಹರಡಿದರೆ ಸ್ಥಳೀಯ KVK ಸಂಪರ್ಕಿಸಿ.",
        }
        mock_client = MagicMock()
        mock_client.interactions.create.side_effect = [
            SimpleNamespace(output_text=json.dumps(fast_payload)),
            SimpleNamespace(output_text=json.dumps(kn_payload)),
        ]
        with patch.object(gemini_features, "make_client", return_value=mock_client):
            report = gemini_features.diagnose_crop_fast(
                "test-key",
                _make_sample_png_bytes(),
                crop_name="Tomato",
                scan_label="tomato_early_blight",
                scan_confidence=0.86,
                language="English",
            )
            self.assertEqual(report["summary_en"], "Spots align with early blight.")
            self.assertEqual(report["summary_kn"], "")

            translated = gemini_features.translate_diagnosis_fields(
                "test-key", report, to_language="ಕನ್ನಡ"
            )
            self.assertEqual(translated["summary_kn"], kn_payload["summary"])
            self.assertEqual(translated["summary_en"], "Spots align with early blight.")

    def test_fallback_retries_next_model_and_formats_errors(self):
        mock_client = MagicMock()
        mock_client.interactions.create.side_effect = [
            RuntimeError("404 model not found"),
            RuntimeError("400 bad previous_interaction_id"),
            RuntimeError("400 google_search unavailable"),
            RuntimeError("400 thinking_level unsupported"),
            SimpleNamespace(id="ok_1", output_text="Recovered reply", steps=[]),
        ]
        with patch.object(gemini_features, "make_client", return_value=mock_client):
            res = gemini_features.ask_field_advisor(
                "test-key",
                "Today's tomato rate?",
                previous_interaction_id="expired_id",
            )
        self.assertEqual(res["text"], "Recovered reply")
        self.assertEqual(mock_client.interactions.create.call_count, 5)
        self.assertIn("GEMINI_API_KEY", gemini_features.format_user_error(RuntimeError("API_KEY_INVALID")))
        self.assertIn("429", gemini_features.format_user_error(RuntimeError("429 RESOURCE_EXHAUSTED")))


if __name__ == "__main__":
    unittest.main()
