"""Gemini API feature integrations for AgriAI.

Implements four capabilities using the current google-genai SDK:
1. Multimodal structured crop diagnosis (gemini-4-hydrogen + JSON schema).
2. Calibrated crop photo triage (gemini-decision-1 via Decisions API v1beta).
3. Bilingual English/Kannada voice transcription and TTS
   (gemini-3.5-transcribe and gemini-3.8-flash-tts).
4. Stateful, Google Search-grounded field advisor (previous_interaction_id).
"""

from __future__ import annotations

import base64
import io
from typing import Any

from google import genai
from PIL import Image
from pydantic import BaseModel, Field

DEFAULT_MODEL = "gemini-4-hydrogen"
DECISION_MODEL = "gemini-decision-1"
TRANSCRIBE_MODEL = "gemini-3.5-transcribe"
TTS_MODEL = "gemini-3.8-flash-tts"
DEPRECATED_MODEL_PREFIXES = ("gemini-1.5-", "gemini-2.0-", "gemini-2.5-")


class CropDiagnosisReport(BaseModel):
    """Structured bilingual screening report returned by Gemini 4 Hydrogen."""

    consistent_with_scan: bool = Field(
        description="Whether visible signs in the photo align with the supplied screening label."
    )
    summary_en: str = Field(
        description="Plain-language English screening summary (2-3 short sentences)."
    )
    summary_kn: str = Field(
        description="Plain-language Kannada screening summary (2-3 short sentences)."
    )
    visible_signs_en: list[str] = Field(
        description="2-4 concise visual observations from the photo in English."
    )
    visible_signs_kn: list[str] = Field(
        description="2-4 concise visual observations from the photo in Kannada."
    )
    safe_next_steps_en: list[str] = Field(
        description="2-4 safe, non-chemical field checks or care steps in English."
    )
    safe_next_steps_kn: list[str] = Field(
        description="2-4 safe, non-chemical field checks or care steps in Kannada."
    )
    escalation_guidance_en: str = Field(
        description="When and what details to share with a local KVK or agriculture officer (English)."
    )
    escalation_guidance_kn: str = Field(
        description="When and what details to share with a local KVK or agriculture officer (Kannada)."
    )


def resolve_model(model_name: str | None = None) -> str:
    """Return an active Gemini model ID, replacing deprecated model names."""
    candidate = (model_name or "").strip()
    if not candidate or candidate.startswith(DEPRECATED_MODEL_PREFIXES):
        return DEFAULT_MODEL
    return candidate


def make_client(api_key: str, *, api_version: str | None = None) -> genai.Client:
    """Create a Google GenAI client, optionally pinned to an API version."""
    if not api_key or not api_key.strip():
        raise ValueError("GEMINI_API_KEY is required.")
    if api_version:
        return genai.Client(api_key=api_key.strip(), http_options={"api_version": api_version})
    return genai.Client(api_key=api_key.strip())


def prepare_jpeg_bytes(photo_bytes: bytes, max_size: int = 768) -> bytes:
    """Validate and resize an uploaded image to a compact JPEG payload."""
    image = Image.open(io.BytesIO(photo_bytes)).convert("RGB")
    image.thumbnail((max_size, max_size))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82, optimize=True)
    return buffer.getvalue()


def _attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def triage_crop_photo(
    api_key: str,
    photo_bytes: bytes,
    *,
    expected_crop: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Run zero-output-token calibrated photo triage with gemini-decision-1."""
    jpeg_bytes = prepare_jpeg_bytes(photo_bytes)
    image_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    context_parts = ["Evaluate this uploaded agricultural photo for crop health screening."]
    if expected_crop and expected_crop != "auto":
        context_parts.append(f"Selected crop hint: {expected_crop}.")
    if notes.strip():
        context_parts.append(f"Farmer notes: {notes.strip()}")

    client = make_client(api_key, api_version="v1beta")
    result = client.decisions.create(
        model=DECISION_MODEL,
        input=[
            {"type": "text", "text": " ".join(context_parts)},
            {
                "type": "image",
                "data": image_b64,
                "mime_type": "image/jpeg",
                "resolution": "medium",
            },
        ],
        questions={
            "is_crop_photo": {
                "type": "noul",
                "instructions": "Does the photo show a plant leaf, stem, fruit, or agricultural crop?",
            },
            "photo_clear": {
                "type": "noul",
                "instructions": "Is the plant tissue sharp, well-lit, and close enough to inspect symptoms?",
            },
            "disease_signs_visible": {
                "type": "noul",
                "instructions": "Are visible signs of disease, pest damage, or plant stress present?",
            },
            "crop_match": {
                "type": "choice",
                "instructions": "Which crop does this photo best match?",
                "criteria": {
                    "rice": "Rice / paddy plant or leaf",
                    "maize": "Maize / corn plant or leaf",
                    "tomato": "Tomato plant, leaf, or fruit",
                    "arecanut": "Arecanut palm, leaf, stem, or nut",
                    "ragi": "Ragi / finger millet plant or head",
                    "other": "Another plant species or non-crop subject",
                },
            },
            "severity_level": {
                "type": "score",
                "instructions": "Rate visible symptom severity on the plant in this image.",
                "criteria": [
                    "Healthy or no clear signs",
                    "Mild early spots or stress",
                    "Moderate spread on foliage or fruit",
                    "Severe damage needing urgent expert check",
                ],
            },
        },
    )

    answers = _attr(result, "answers", {}) or {}
    is_crop = answers.get("is_crop_photo")
    photo_clear = answers.get("photo_clear")
    disease_signs = answers.get("disease_signs_visible")
    crop_match = answers.get("crop_match")
    severity = answers.get("severity_level")

    severity_score = float(_attr(severity, "score", 0.0) or 0.0)
    legend = _attr(severity, "legend", {}) or {}
    nearest_idx = str(min(max(round(severity_score), 0), max(len(legend) - 1, 0)))
    severity_label = legend.get(nearest_idx, "Unknown")
    disease_prob = float(_attr(disease_signs, "noul", 0.0) or 0.0)

    return {
        "is_crop_photo": float(_attr(is_crop, "noul", 0.0) or 0.0),
        "photo_clear": float(_attr(photo_clear, "noul", 0.0) or 0.0),
        "disease_signs_visible": disease_prob,
        "crop_match": _attr(crop_match, "choice", "other") or "other",
        "crop_match_confidence": float(_attr(crop_match, "confidence", 0.0) or 0.0),
        "severity_score": severity_score,
        "severity_label": severity_label,
        "severity_confidence": float(_attr(severity, "confidence", 0.0) or 0.0),
        "escalate_recommended": severity_score >= 1.8 or disease_prob >= 0.75,
    }


def _format_triage_and_notes(triage: dict[str, Any] | None, notes: str) -> str:
    triage_context = ""
    if triage:
        triage_context = (
            f"Calibrated visual triage: crop_match={triage.get('crop_match')} "
            f"({triage.get('crop_match_confidence', 0):.0%}), "
            f"photo_clear={triage.get('photo_clear', 0):.0%}, "
            f"disease_signs={triage.get('disease_signs_visible', 0):.0%}, "
            f"severity={triage.get('severity_score', 0):.2f}/3 ({triage.get('severity_label')}). "
        )
    notes_context = f"Farmer notes: {notes.strip()}. " if notes.strip() else ""
    return f"{triage_context}{notes_context}"


def _run_structured_diagnosis(
    api_key: str,
    photo_bytes: bytes,
    prompt: str,
    model_name: str | None = None,
) -> CropDiagnosisReport:
    jpeg_bytes = prepare_jpeg_bytes(photo_bytes)
    image_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    client = make_client(api_key)
    response = client.interactions.create(
        model=resolve_model(model_name),
        input=[
            {"type": "text", "text": prompt},
            {"type": "image", "data": image_b64, "mime_type": "image/jpeg"},
        ],
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": CropDiagnosisReport.model_json_schema(),
        },
        generation_config={"thinking_level": "low"},
    )
    raw_json = (_attr(response, "output_text", "") or "").strip()
    if not raw_json:
        raise ValueError("Empty structured diagnosis response from Gemini.")
    return CropDiagnosisReport.model_validate_json(raw_json)


def diagnose_crop_photo(
    api_key: str,
    photo_bytes: bytes,
    *,
    crop_name: str,
    scan_label: str,
    scan_confidence: float,
    notes: str = "",
    triage: dict[str, Any] | None = None,
    model_name: str | None = None,
) -> CropDiagnosisReport:
    """Generate a structured English + Kannada crop screening report."""
    context = _format_triage_and_notes(triage, notes)
    prompt = (
        "You are AgriAI, a careful agricultural education assistant for growers in Karnataka and India. "
        "Inspect the attached crop photo alongside the local screening model output. "
        f"Crop: {crop_name}. Screening model label: {scan_label} (confidence {round(scan_confidence * 100)}%). "
        f"{context}"
        "Treat this strictly as preliminary screening, not a confirmed diagnosis. "
        "Do not prescribe specific chemical pesticides, fungicides, or chemical doses, and do not invent unobserved weather or soil facts. "
        "Return clear, practical guidance in both English and natural Kannada (ಕನ್ನಡ)."
    )
    return _run_structured_diagnosis(api_key, photo_bytes, prompt, model_name=model_name)


def diagnose_general_crop(
    api_key: str,
    photo_bytes: bytes,
    *,
    notes: str = "",
    triage: dict[str, Any] | None = None,
    model_name: str | None = None,
) -> CropDiagnosisReport:
    """Screen crops outside the 5-crop local Keras model using Gemini multimodal vision."""
    context = _format_triage_and_notes(triage, notes)
    prompt = (
        "You are AgriAI, a careful agricultural education assistant for growers in Karnataka and India. "
        "The local 5-crop classifier could not confidently match this photo to Rice, Maize, Tomato, Arecanut, or Ragi. "
        "Identify the visible crop or plant part if recognizable, describe any visible leaf/stem/fruit symptoms, "
        f"and provide cautious screening guidance. {context}"
        "Set consistent_with_scan=true if the image clearly shows a crop plant you can screen, or false if unclear. "
        "Treat this strictly as preliminary screening, not a confirmed diagnosis. "
        "Do not prescribe specific chemical pesticides, fungicides, or chemical doses. "
        "Return clear, practical guidance in both English and natural Kannada (ಕನ್ನಡ)."
    )
    return _run_structured_diagnosis(api_key, photo_bytes, prompt, model_name=model_name)


def transcribe_field_audio(
    api_key: str,
    audio_bytes: bytes,
    *,
    mime_type: str = "audio/wav",
    language: str = "English",
) -> str:
    """Transcribe a farmer voice clip in English or Kannada using Gemini 3.5 Transcribe."""
    if not audio_bytes:
        raise ValueError("Audio input is empty.")
    lang_codes = ["kn-IN", "en-IN"] if language == "ಕನ್ನಡ" else ["en-IN", "kn-IN"]
    client = make_client(api_key, api_version="v1beta")
    response = client.interactions.create(
        model=TRANSCRIBE_MODEL,
        input=[
            {
                "type": "audio",
                "data": base64.b64encode(audio_bytes).decode("ascii"),
                "mime_type": mime_type,
            }
        ],
        generation_config={
            "transcription_config": {
                "language_codes": lang_codes,
                "mode": "smart",
            }
        },
    )
    transcript = (_attr(response, "output_text", "") or "").strip()
    if not transcript:
        raise ValueError("No speech could be transcribed from the audio clip.")
    return transcript


def synthesize_guidance_audio(
    api_key: str,
    text: str,
    *,
    language: str = "English",
    voice: str = "Kore",
) -> bytes:
    """Convert English or Kannada crop guidance into WAV audio via Gemini 3.8 Flash TTS."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("No text provided for speech synthesis.")
    style = (
        "warm, clear, and helpful agricultural advisor speaking natural Kannada"
        if language == "ಕನ್ನಡ"
        else "warm, clear, and practical agricultural advisor"
    )
    client = make_client(api_key, api_version="v1beta")
    response = client.interactions.create(
        model=TTS_MODEL,
        input=[
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": clean_text[:1500],
                        "annotations": [
                            {
                                "type": "speech_metadata",
                                "style": style,
                            }
                        ],
                    }
                ],
            }
        ],
        response_format={"type": "audio"},
        generation_config={"speech_config": [{"voice": voice}]},
    )
    output_audio = _attr(response, "output_audio", None)
    audio_data = _attr(output_audio, "data", None)
    if not audio_data:
        raise ValueError("Gemini TTS did not return audio data.")
    return base64.b64decode(audio_data)


def _extract_grounding_metadata(interaction: Any) -> tuple[list[dict[str, str]], list[str]]:
    """Extract deduplicated url_citation links and search queries from interaction steps."""
    citations: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    queries: list[str] = []

    for step in _attr(interaction, "steps", []) or []:
        step_type = _attr(step, "type", "")
        if step_type == "google_search_call":
            args = _attr(step, "arguments", {}) or {}
            for query in _attr(args, "queries", []) or []:
                if isinstance(query, str) and query not in queries:
                    queries.append(query)
        elif step_type == "model_output":
            for block in _attr(step, "content", []) or []:
                for ann in _attr(block, "annotations", []) or []:
                    if _attr(ann, "type") == "url_citation":
                        url = (_attr(ann, "url") or "").strip()
                        title = (_attr(ann, "title") or url).strip()
                        if url and url not in seen_urls:
                            seen_urls.add(url)
                            citations.append({"title": title, "url": url})
    return citations, queries


def ask_field_advisor(
    api_key: str,
    question: str,
    *,
    language: str = "English",
    location: str = "",
    crop: str = "",
    previous_interaction_id: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Query the stateful, Google Search-grounded AgriAI advisor."""
    clean_question = (question or "").strip()
    if not clean_question:
        raise ValueError("Please enter or record a question.")

    target_lang = "Kannada (ಕನ್ನಡ)" if language == "ಕನ್ನಡ" else "English"
    system_instruction = (
        "You are AgriAI Field Advisor, a practical agricultural assistant for growers. "
        f"Respond clearly in {target_lang} using concise, farmer-friendly formatting. "
        "Use Google Search whenever asked about current mandi/APMC prices, seasonal weather advisories, "
        "government schemes, or regional pest alerts. Always cite uncertainty when local market rates vary, "
        "and remind growers to verify chemical treatments with a local Krishi Vigyan Kendra (KVK) or agricultural officer."
    )

    context_bits = []
    if crop and crop != "All":
        context_bits.append(f"Crop focus: {crop}")
    if location.strip():
        context_bits.append(f"Region/Market: {location.strip()}")
    prompt = f"[{'; '.join(context_bits)}]\n{clean_question}" if context_bits else clean_question

    client = make_client(api_key)
    kwargs: dict[str, Any] = {
        "model": resolve_model(model_name),
        "input": prompt,
        "system_instruction": system_instruction,
        "tools": [{"type": "google_search"}],
    }
    if previous_interaction_id:
        kwargs["previous_interaction_id"] = previous_interaction_id

    response = client.interactions.create(**kwargs)
    text = (_attr(response, "output_text", "") or "").strip()
    if not text:
        raise ValueError("The advisor returned an empty response.")
    citations, queries = _extract_grounding_metadata(response)
    return {
        "text": text,
        "interaction_id": _attr(response, "id", None),
        "citations": citations,
        "search_queries": queries,
    }
