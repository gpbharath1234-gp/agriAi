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
FAST_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.1-flash-lite")
_WORKING_MODEL_BY_KEY: dict[int, str] = {}
DECISION_MODEL = "gemini-decision-1"
TRANSCRIBE_MODEL = "gemini-3.5-transcribe"
TTS_MODEL = "gemini-3.8-flash-tts"
DEPRECATED_MODEL_PREFIXES = ("gemini-1.5-", "gemini-2.0-", "gemini-2.5-")
LIVE_SEARCH_KEYWORDS = (
    "price", "rate", "mandi", "apmc", "market", "weather", "rain", "forecast",
    "today", "latest", "current", "recent", "alert", "news", "scheme", "subsidy", "msp",
    "2025", "2026", "ದರ", "ಬೆಲೆ", "ಮಾರುಕಟ್ಟೆ", "ಹವಾಮಾನ", "ಮಳೆ", "ಇಂದು", "ಎಚ್ಚರಿಕೆ",
)


class SingleLanguageDiagnosisReport(BaseModel):
    """Compact single-language screening report for low-latency UI responses."""

    consistent_with_scan: bool = Field(
        description="Whether visible signs in the photo align with the supplied screening label."
    )
    summary: str = Field(
        description="Plain-language screening summary (2 short sentences)."
    )
    visible_signs: list[str] = Field(
        description="2-3 concise visual observations from the photo."
    )
    safe_next_steps: list[str] = Field(
        description="2-3 safe, non-chemical field checks or care steps."
    )
    escalation_guidance: str = Field(
        description="One concise sentence on when to consult a local KVK or agriculture officer."
    )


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


def resolve_model(model_name: str | None = None, *, default: str = DEFAULT_MODEL) -> str:
    """Return an active Gemini model ID, replacing deprecated model names."""
    candidate = (model_name or "").strip()
    if not candidate or candidate.startswith(DEPRECATED_MODEL_PREFIXES):
        return default
    return candidate


def fast_generation_config(model_name: str, *, max_output_tokens: int | None = None) -> dict[str, Any]:
    """Select the lowest-latency supported thinking level for the target model."""
    level = "low" if model_name.startswith("gemini-4-") else "minimal"
    config: dict[str, Any] = {"thinking_level": level}
    if max_output_tokens is not None:
        config["max_output_tokens"] = max_output_tokens
    return config


def _candidate_models(preferred: str, api_key: str | None = None) -> list[str]:
    ordered: list[str] = []
    cached = _WORKING_MODEL_BY_KEY.get(hash(api_key)) if api_key else None
    for m in (cached, preferred, *FALLBACK_MODELS):
        if m and m not in ordered:
            ordered.append(m)
    return ordered


def _is_auth_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("api_key_invalid", "invalid api key", "api key not valid", "401", "403", "permission_denied"))


def _is_model_unavailable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "404" in msg or "not found" in msg or "does not exist" in msg


def format_user_error(exc: Exception) -> str:
    """Return a concise, secret-safe error summary for UI diagnostics."""
    msg = str(exc).strip()
    lower = msg.lower()
    if any(tok in lower for tok in ("api_key_invalid", "invalid api key", "api key not valid")):
        return "GEMINI_API_KEY appears invalid. Update it in Streamlit Secrets or .streamlit/secrets.toml."
    if "429" in lower or "resource_exhausted" in lower or "quota" in lower:
        return "Gemini API rate limit or quota exceeded (429). Please wait a minute or check Google AI Studio quota."
    if "401" in lower or "403" in lower or "permission_denied" in lower:
        return "Gemini API permission denied (401/403). Check your GEMINI_API_KEY and billing/tier access."
    short = msg.splitlines()[0][:180] if msg else type(exc).__name__
    return f"{type(exc).__name__}: {short}"


def _create_with_fallback(
    client: Any,
    base_kwargs: dict[str, Any],
    *,
    allow_no_search: bool = True,
    api_key: str | None = None,
) -> Any:
    """Execute client.interactions.create with graceful fallback across models and options."""
    preferred = base_kwargs.get("model", FAST_MODEL)
    last_exc: Exception | None = None

    for model_id in _candidate_models(preferred, api_key=api_key):
        attempt_kwargs = dict(base_kwargs)
        attempt_kwargs["model"] = model_id
        if "generation_config" in attempt_kwargs:
            attempt_kwargs["generation_config"] = fast_generation_config(
                model_id,
                max_output_tokens=attempt_kwargs["generation_config"].get("max_output_tokens"),
            )

        variants = [attempt_kwargs]
        if "previous_interaction_id" in attempt_kwargs:
            no_prev = dict(attempt_kwargs)
            no_prev.pop("previous_interaction_id", None)
            variants.append(no_prev)
        if allow_no_search and "tools" in attempt_kwargs:
            no_tools = dict(attempt_kwargs)
            no_tools.pop("tools", None)
            no_tools.pop("previous_interaction_id", None)
            variants.append(no_tools)
        if "generation_config" in attempt_kwargs:
            no_cfg = dict(attempt_kwargs)
            no_cfg.pop("generation_config", None)
            no_cfg.pop("previous_interaction_id", None)
            variants.append(no_cfg)

        for variant in variants:
            try:
                res = client.interactions.create(**variant)
                if api_key:
                    _WORKING_MODEL_BY_KEY[hash(api_key)] = model_id
                return res
            except Exception as exc:
                last_exc = exc
                if _is_auth_error(exc):
                    raise
                if _is_model_unavailable_error(exc):
                    break

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Gemini interaction failed.")


def check_gemini_connection(api_key: str) -> dict[str, Any]:
    """Quick connectivity check for Settings diagnostics."""
    _WORKING_MODEL_BY_KEY.pop(hash(api_key), None)
    client = make_client(api_key)
    response = _create_with_fallback(
        client,
        {
            "model": FAST_MODEL,
            "input": "Reply with OK.",
            "generation_config": fast_generation_config(FAST_MODEL),
        },
        allow_no_search=False,
        api_key=api_key,
    )
    used_model = _WORKING_MODEL_BY_KEY.get(hash(api_key), FAST_MODEL)
    return {"ok": True, "model": used_model, "reply": (_attr(response, "output_text", "") or "OK").strip()}


def should_use_google_search(question: str) -> bool:
    """Return True when a question likely needs live web/market/weather grounding."""
    lowered = (question or "").lower()
    return any(keyword in lowered for keyword in LIVE_SEARCH_KEYWORDS)


def make_client(api_key: str, *, api_version: str | None = None) -> genai.Client:
    """Create a Google GenAI client, optionally pinned to an API version."""
    if not api_key or not api_key.strip():
        raise ValueError("GEMINI_API_KEY is required.")
    if api_version:
        return genai.Client(api_key=api_key.strip(), http_options={"api_version": api_version})
    return genai.Client(api_key=api_key.strip())


def prepare_jpeg_bytes(photo_bytes: bytes, max_size: int = 512, quality: int = 75) -> bytes:
    """Validate and resize an uploaded image to a compact JPEG payload."""
    image = Image.open(io.BytesIO(photo_bytes)).convert("RGB")
    image.thumbnail((max_size, max_size))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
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
    resolved = resolve_model(model_name)
    client = make_client(api_key)
    response = _create_with_fallback(
        client,
        {
            "model": resolved,
            "input": [
                {"type": "text", "text": prompt},
                {"type": "image", "data": image_b64, "mime_type": "image/jpeg"},
            ],
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": CropDiagnosisReport.model_json_schema(),
            },
            "generation_config": fast_generation_config(resolved),
        },
        allow_no_search=False,
        api_key=api_key,
    )
    raw_json = (_attr(response, "output_text", "") or "").strip()
    if not raw_json:
        raise ValueError("Empty structured diagnosis response from Gemini.")
    return CropDiagnosisReport.model_validate_json(raw_json)


def diagnose_crop_fast(
    api_key: str,
    photo_bytes: bytes,
    *,
    crop_name: str | None = None,
    scan_label: str | None = None,
    scan_confidence: float | None = None,
    language: str = "English",
    notes: str = "",
    triage: dict[str, Any] | None = None,
    model_name: str | None = None,
    extended: bool = False,
) -> dict[str, Any]:
    """Generate a low-latency single-language structured screening report."""
    target_lang = "Kannada (ಕನ್ನಡ)" if language == "ಕನ್ನಡ" else "English"
    context = _format_triage_and_notes(triage, notes)
    if extended:
        subject = "Identify the visible crop if recognizable and screen visible leaf/stem/fruit symptoms."
    else:
        conf_pct = round(float(scan_confidence or 0.0) * 100)
        subject = f"Crop: {crop_name}. Screening model label: {scan_label} (confidence {conf_pct}%)."

    prompt = (
        f"You are AgriAI. Respond ONLY in {target_lang} with short, farmer-friendly wording. "
        f"{subject} {context}"
        "Treat this strictly as preliminary screening, not a confirmed diagnosis. "
        "Do not prescribe specific chemical pesticides, fungicides, or doses."
    )
    jpeg_bytes = prepare_jpeg_bytes(photo_bytes, max_size=512, quality=75)
    image_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    resolved = resolve_model(model_name, default=FAST_MODEL)
    client = make_client(api_key)
    response = _create_with_fallback(
        client,
        {
            "model": resolved,
            "input": [
                {"type": "text", "text": prompt},
                {"type": "image", "data": image_b64, "mime_type": "image/jpeg"},
            ],
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": SingleLanguageDiagnosisReport.model_json_schema(),
            },
            "generation_config": fast_generation_config(resolved),
        },
        allow_no_search=False,
        api_key=api_key,
    )
    raw_json = (_attr(response, "output_text", "") or "").strip()
    if not raw_json:
        raise ValueError("Empty structured diagnosis response from Gemini.")
    single = SingleLanguageDiagnosisReport.model_validate_json(raw_json)
    is_kn = language == "ಕನ್ನಡ"
    return {
        "consistent_with_scan": single.consistent_with_scan,
        "summary_en": "" if is_kn else single.summary,
        "summary_kn": single.summary if is_kn else "",
        "visible_signs_en": [] if is_kn else single.visible_signs,
        "visible_signs_kn": single.visible_signs if is_kn else [],
        "safe_next_steps_en": [] if is_kn else single.safe_next_steps,
        "safe_next_steps_kn": single.safe_next_steps if is_kn else [],
        "escalation_guidance_en": "" if is_kn else single.escalation_guidance,
        "escalation_guidance_kn": single.escalation_guidance if is_kn else "",
    }


def translate_diagnosis_fields(
    api_key: str,
    report_dict: dict[str, Any],
    *,
    to_language: str,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Translate an existing diagnosis dict into the secondary language on demand."""
    from_kn = to_language != "ಕನ್ನಡ"
    src = {
        "consistent_with_scan": bool(report_dict.get("consistent_with_scan", True)),
        "summary": report_dict.get("summary_kn" if from_kn else "summary_en", ""),
        "visible_signs": report_dict.get("visible_signs_kn" if from_kn else "visible_signs_en", []),
        "safe_next_steps": report_dict.get("safe_next_steps_kn" if from_kn else "safe_next_steps_en", []),
        "escalation_guidance": report_dict.get("escalation_guidance_kn" if from_kn else "escalation_guidance_en", ""),
    }
    target_label = "natural Kannada (ಕನ್ನಡ)" if to_language == "ಕನ್ನಡ" else "plain English"
    resolved = resolve_model(model_name, default=FAST_MODEL)
    client = make_client(api_key)
    response = _create_with_fallback(
        client,
        {
            "model": resolved,
            "input": f"Translate this agricultural screening JSON accurately into {target_label}:\n{src}",
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": SingleLanguageDiagnosisReport.model_json_schema(),
            },
            "generation_config": fast_generation_config(resolved),
        },
        allow_no_search=False,
        api_key=api_key,
    )
    raw_json = (_attr(response, "output_text", "") or "").strip()
    if not raw_json:
        raise ValueError("Empty translation response from Gemini.")
    translated = SingleLanguageDiagnosisReport.model_validate_json(raw_json)
    updated = dict(report_dict)
    suffix = "kn" if to_language == "ಕನ್ನಡ" else "en"
    updated[f"summary_{suffix}"] = translated.summary
    updated[f"visible_signs_{suffix}"] = translated.visible_signs
    updated[f"safe_next_steps_{suffix}"] = translated.safe_next_steps
    updated[f"escalation_guidance_{suffix}"] = translated.escalation_guidance
    return updated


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


def _build_advisor_kwargs(
    question: str,
    *,
    language: str,
    location: str,
    crop: str,
    previous_interaction_id: str | None,
    model_name: str | None,
    use_search: bool | None,
    stream: bool,
) -> tuple[dict[str, Any], bool]:
    clean_question = (question or "").strip()
    if not clean_question:
        raise ValueError("Please enter or record a question.")

    target_lang = "Kannada (ಕನ್ನಡ)" if language == "ಕನ್ನಡ" else "English"
    resolved = resolve_model(model_name, default=FAST_MODEL)
    enable_search = should_use_google_search(clean_question) if use_search is None else bool(use_search)

    system_instruction = (
        "You are AgriAI Field Advisor, a concise agricultural assistant for growers. "
        f"Respond in {target_lang} in 3 to 5 short bullet points (keep answers under 90 words unless asked for full detail). "
        "Cite uncertainty when local market rates vary, and remind growers to verify chemical treatments with a local KVK or agricultural officer."
    )
    context_bits = []
    if crop and crop != "All":
        context_bits.append(f"Crop focus: {crop}")
    if location.strip():
        context_bits.append(f"Region/Market: {location.strip()}")
    prompt = f"[{'; '.join(context_bits)}]\n{clean_question}" if context_bits else clean_question

    kwargs: dict[str, Any] = {
        "model": resolved,
        "input": prompt,
        "system_instruction": system_instruction,
        "generation_config": fast_generation_config(resolved),
    }
    if enable_search:
        kwargs["tools"] = [{"type": "google_search"}]
    if previous_interaction_id:
        kwargs["previous_interaction_id"] = previous_interaction_id
    if stream:
        kwargs["stream"] = True
    return kwargs, enable_search


def ask_field_advisor(
    api_key: str,
    question: str,
    *,
    language: str = "English",
    location: str = "",
    crop: str = "",
    previous_interaction_id: str | None = None,
    model_name: str | None = None,
    use_search: bool | None = None,
) -> dict[str, Any]:
    """Query the stateful, fast AgriAI advisor (with auto or forced Google Search)."""
    kwargs, enable_search = _build_advisor_kwargs(
        question,
        language=language,
        location=location,
        crop=crop,
        previous_interaction_id=previous_interaction_id,
        model_name=model_name,
        use_search=use_search,
        stream=False,
    )
    client = make_client(api_key)
    response = _create_with_fallback(client, kwargs, allow_no_search=True, api_key=api_key)
    text = (_attr(response, "output_text", "") or "").strip()
    if not text:
        raise ValueError("The advisor returned an empty response.")
    citations, queries = _extract_grounding_metadata(response)
    return {
        "text": text,
        "interaction_id": _attr(response, "id", None),
        "citations": citations,
        "search_queries": queries,
        "used_search": enable_search,
    }


def stream_field_advisor(
    api_key: str,
    question: str,
    *,
    language: str = "English",
    location: str = "",
    crop: str = "",
    previous_interaction_id: str | None = None,
    model_name: str | None = None,
    use_search: bool | None = None,
    meta_out: dict[str, Any] | None = None,
):
    """Stream text chunks from AgriAI Field Advisor, falling back gracefully on model/stream errors."""
    kwargs, enable_search = _build_advisor_kwargs(
        question,
        language=language,
        location=location,
        crop=crop,
        previous_interaction_id=previous_interaction_id,
        model_name=model_name,
        use_search=use_search,
        stream=True,
    )
    client = make_client(api_key)

    interaction_id = None
    used_google_search_step = False
    queries: list[str] = []
    full_chunks: list[str] = []
    citations: list[dict[str, str]] = []

    try:
        stream = _create_with_fallback(client, kwargs, allow_no_search=True, api_key=api_key)
        for event in stream:
            ev_type = _attr(event, "event_type", "")
            if ev_type == "interaction.created":
                interaction = _attr(event, "interaction", None)
                interaction_id = _attr(interaction, "id", interaction_id)
            elif ev_type == "step.start":
                step = _attr(event, "step", None)
                if _attr(step, "type", "") == "google_search_call":
                    used_google_search_step = True
                    args = _attr(step, "arguments", {}) or {}
                    for query in _attr(args, "queries", []) or []:
                        if isinstance(query, str) and query not in queries:
                            queries.append(query)
            elif ev_type == "step.delta":
                delta = _attr(event, "delta", None)
                if _attr(delta, "type", "") == "text":
                    chunk = _attr(delta, "text", "") or ""
                    if chunk:
                        full_chunks.append(chunk)
                        yield chunk
            elif ev_type == "error":
                err_obj = _attr(event, "error", None)
                raise RuntimeError(_attr(err_obj, "message", "Streaming interaction error"))
    except Exception as exc:
        if _is_auth_error(exc) or full_chunks:
            raise
        # Non-streaming fallback across fallback models/options if stream failed before any text
        non_stream_kwargs = dict(kwargs)
        non_stream_kwargs.pop("stream", None)
        response = _create_with_fallback(client, non_stream_kwargs, allow_no_search=True, api_key=api_key)
        text = (_attr(response, "output_text", "") or "").strip()
        if not text:
            raise
        interaction_id = _attr(response, "id", None)
        citations, queries = _extract_grounding_metadata(response)
        full_chunks.append(text)
        yield text

    if used_google_search_step and interaction_id and not citations:
        try:
            completed = client.interactions.get(interaction_id)
            citations, fetched_queries = _extract_grounding_metadata(completed)
            if fetched_queries:
                queries = fetched_queries
        except Exception:
            pass

    if meta_out is not None:
        meta_out.update({
            "text": "".join(full_chunks).strip(),
            "interaction_id": interaction_id,
            "citations": citations,
            "search_queries": queries,
            "used_search": enable_search,
        })
