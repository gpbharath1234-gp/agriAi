"""Streamlit entry point for AgriAI.

The existing Flask app remains available for the current Render deployment.
This app reuses its model, image checks, labels, and SQLite schema while
providing Streamlit pages for sign-in, scans, rates, crop guides, and tools.
"""

import io
import os
import re
import time
from datetime import date

import streamlit as st
from PIL import Image

import core
import gemini_features


st.set_page_config(page_title="AgriAI · Smart Agriculture", page_icon="🌱", layout="wide")


def setting(name, default=""):
    try:
        value = st.secrets.get(name)
        if value is not None:
            return str(value)
    except Exception:
        pass
    return os.environ.get(name, default)


# Propagate Streamlit secrets into environment variables before initializing core.
for env_name in ("CROPGUARD_DB", "DATABASE_URL", "POSTGRES_URL"):
    override = setting(env_name)
    if override:
        os.environ[env_name] = override


@st.cache_resource
def init_shared_resources():
    core.init_db()
    return core.load_crop_labels()


MODEL_LABELS = init_shared_resources()


CROPS = {
    "rice": {
        "name": "Rice", "icon": "🌾", "season": "Kharif (Jun–Oct)",
        "soil": "Clay or clay loam", "water": "High; standing water early on", "price": 2200,
    },
    "maize": {
        "name": "Maize", "icon": "🌽", "season": "Kharif and rabi",
        "soil": "Well-drained loam, pH 6–7.5", "water": "Moderate; critical at tasseling", "price": 2100,
    },
    "tomato": {
        "name": "Tomato", "icon": "🍅", "season": "Rabi and summer (Oct–Feb)",
        "soil": "Well-drained loam, pH 6–7", "water": "Moderate; keep leaves dry", "price": 1500,
    },
    "arecanut": {
        "name": "Arecanut", "icon": "🌴", "season": "Year-round",
        "soil": "Laterite and red loam", "water": "High; regular irrigation", "price": 45000,
    },
    "ragi": {
        "name": "Ragi", "icon": "🌿", "season": "Kharif (Jun–Jul)",
        "soil": "Red loam, light soils", "water": "Low; drought tolerant", "price": 4000,
    },
}

DISEASE_GUIDANCE = {
    "healthy": (
        "The model found no clear pattern among its disease classes. A healthy result does not rule out every crop problem.",
        "ಮಾದರಿಯ ರೋಗ ವರ್ಗಗಳಲ್ಲಿ ಸ್ಪಷ್ಟ ಲಕ್ಷಣ ಕಂಡುಬಂದಿಲ್ಲ. ಆದರೂ ಬೇರೆ ಸಮಸ್ಯೆಗಳಿಲ್ಲವೆಂದು ಖಚಿತವಾಗುವುದಿಲ್ಲ.",
    ),
    "spot": (
        "Leaf spots may be brown, gray, or dark and can have several causes. Compare both sides of several leaves and watch whether marks spread.",
        "ಎಲೆ ಮಚ್ಚೆಗಳು ಕಂದು, ಬೂದು ಅಥವಾ ಕಪ್ಪಾಗಿರಬಹುದು; ಹಲವು ಕಾರಣಗಳಿರಬಹುದು. ಹಲವಾರು ಎಲೆಗಳ ಎರಡೂ ಬದಿಗಳನ್ನು ನೋಡಿ, ಮಚ್ಚೆಗಳು ಹರಡುತ್ತಿವೆಯೇ ಗಮನಿಸಿ.",
    ),
    "blight": (
        "Blight-like signs can include expanding dead areas, streaks, or yellowing. The photo alone cannot confirm the cause.",
        "ಅಂಗಮಾರಿ ಲಕ್ಷಣಗಳಲ್ಲಿ ಒಣ ಭಾಗಗಳು ವಿಸ್ತರಿಸುವುದು, ಗೆರೆಗಳು ಅಥವಾ ಹಳದಿ ಬಣ್ಣ ಕಾಣಿಸಬಹುದು. ಚಿತ್ರದಿಂದ ಮಾತ್ರ ಕಾರಣ ದೃಢವಾಗುವುದಿಲ್ಲ.",
    ),
    "bacterial": (
        "Bacterial leaf problems may show wet-looking streaks or spots that turn yellow or brown. Other stresses can look similar.",
        "ಬ್ಯಾಕ್ಟೀರಿಯಾ ಎಲೆ ಸಮಸ್ಯೆಗಳಲ್ಲಿ ಒದ್ದೆಯಾದಂತೆ ಗೆರೆಗಳು ಅಥವಾ ಮಚ್ಚೆಗಳು ಹಳದಿ ಅಥವಾ ಕಂದು ಬಣ್ಣವಾಗಬಹುದು. ಇತರ ಒತ್ತಡಗಳೂ ಹೋಲಬಹುದು.",
    ),
    "virus": (
        "Virus-like signs can include mottled color, curled leaves, or uneven growth. Nutrient, water, and pest stress may look similar.",
        "ವೈರಸ್‌ನಂತಹ ಲಕ್ಷಣಗಳಲ್ಲಿ ಮಿಶ್ರ ಬಣ್ಣ, ಮುದುಡಿದ ಎಲೆ ಅಥವಾ ಅಸಮಾನ ಬೆಳವಣಿಗೆ ಇರಬಹುದು. ಪೋಷಕಾಂಶ, ನೀರು ಅಥವಾ ಕೀಟದ ಒತ್ತಡವೂ ಹೋಲಬಹುದು.",
    ),
    "rust": (
        "Rust-like symptoms may look like orange or brown raised spots. Check both leaf surfaces and compare several plants.",
        "ತುಕ್ಕು ರೋಗದ ಲಕ್ಷಣಗಳು ಕಿತ್ತಳೆ ಅಥವಾ ಕಂದು ಉಬ್ಬಿದ ಮಚ್ಚೆಗಳಂತೆ ಕಾಣಬಹುದು. ಎಲೆಗಳ ಎರಡೂ ಬದಿಗಳನ್ನು ಮತ್ತು ಹಲವು ಸಸ್ಯಗಳನ್ನು ಹೋಲಿಸಿ.",
    ),
    "mites": (
        "Mite damage can appear as fine pale speckles or delicate webbing under leaves. Dust and other pests may look similar.",
        "ಹುಳಗಳ ಹಾನಿ ಸಣ್ಣ ಬಿಳುಪು ಚುಕ್ಕೆಗಳು ಅಥವಾ ಎಲೆ ಕೆಳಗಿನ ಸೂಕ್ಷ್ಮ ಜಾಲದಂತೆ ಕಾಣಬಹುದು. ಧೂಳು ಅಥವಾ ಇತರ ಕೀಟಗಳೂ ಹೋಲಬಹುದು.",
    ),
    "koleroga": (
        "Koleroga is associated with arecanut fruit rot. Look for dark, wet-looking patches on nuts or premature nut drop.",
        "ಕೊಳೆರೋಗವು ಅಡಿಕೆ ಕಾಯಿ ಕೊಳೆಯೊಂದಿಗೆ ಸಂಬಂಧಿಸಿದೆ. ಕಾಯಿಗಳ ಮೇಲೆ ಕಪ್ಪು, ಒದ್ದೆಯಾದ ಮಚ್ಚೆಗಳು ಅಥವಾ ಅಕಾಲಿಕ ಕಾಯಿ ಉದುರುವುದನ್ನು ಗಮನಿಸಿ.",
    ),
    "yellow": (
        "Yellowing can have disease, water, or nutrient causes. Note which leaves change and compare nearby palms.",
        "ಹಳದಿ ಬಣ್ಣಕ್ಕೆ ರೋಗ, ನೀರು ಅಥವಾ ಪೋಷಕಾಂಶದ ಕಾರಣಗಳಿರಬಹುದು. ಯಾವ ಎಲೆ ಬದಲಾಗುತ್ತಿದೆ ದಾಖಲಿಸಿ, ಹತ್ತಿರದ ಅಡಿಕೆ ಮರಗಳನ್ನು ಹೋಲಿಸಿ.",
    ),
    "stem": (
        "Stem damage can come from disease, insects, or physical injury. Photograph the full stem and the affected area.",
        "ಕಾಂಡದ ಹಾನಿಗೆ ರೋಗ, ಕೀಟ ಅಥವಾ ಗಾಯ ಕಾರಣವಾಗಿರಬಹುದು. ಪೂರ್ಣ ಕಾಂಡ ಮತ್ತು ಹಾನಿಗೊಂಡ ಭಾಗದ ಚಿತ್ರ ತೆಗೆದುಕೊಳ್ಳಿ.",
    ),
    "mottle": (
        "Mottling means irregular light and dark leaf areas. Disease, pests, or growing conditions can cause it.",
        "ಮಚ್ಚೆ ಬಣ್ಣ ಎಂದರೆ ಎಲೆಯ ಮೇಲೆ ಅಸಮವಾದ ತಿಳಿ ಮತ್ತು ಗಾಢ ಭಾಗಗಳು ಕಾಣಿಸುವುದು. ರೋಗ, ಕೀಟ ಅಥವಾ ಬೆಳೆಯುವ ಪರಿಸ್ಥಿತಿಗಳು ಕಾರಣವಾಗಬಹುದು.",
    ),
    "smut": (
        "Smut-like signs may include dark, powdery growth on seed heads. Compare a close photo with healthy heads.",
        "ಕಾಡಿಗೆ ರೋಗದಂತಹ ಲಕ್ಷಣಗಳಲ್ಲಿ ತೆನೆ ಮೇಲೆ ಕಪ್ಪು ಪುಡಿಯಂತಹ ಬೆಳವಣಿಗೆ ಇರಬಹುದು. ಹತ್ತಿರದ ಚಿತ್ರವನ್ನು ಆರೋಗ್ಯಕರ ತೆನೆಗಳೊಂದಿಗೆ ಹೋಲಿಸಿ.",
    ),
    "mildew": (
        "Downy-mildew-like signs may include pale patches above leaves and gray growth below, especially in damp conditions.",
        "ಡೌನಿ ಮಿಲ್ಡ್ಯೂ ಲಕ್ಷಣಗಳಲ್ಲಿ ಎಲೆಯ ಮೇಲೆ ತಿಳಿ ಮಚ್ಚೆಗಳು ಮತ್ತು ಕೆಳಗೆ ಬೂದು ಬೆಳವಣಿಗೆ ಇರಬಹುದು, ವಿಶೇಷವಾಗಿ ತೇವದಲ್ಲಿ.",
    ),
    "wilt": (
        "Wilting means leaves or stems droop. Dry soil, waterlogging, root damage, and disease can all cause it.",
        "ಬಾಡುವಿಕೆ ಎಂದರೆ ಎಲೆ ಅಥವಾ ಕಾಂಡ ಕುಗ್ಗಿ ಬಾಗುವುದು. ಒಣ ಮಣ್ಣು, ನೀರು ನಿಲ್ಲುವುದು, ಬೇರು ಹಾನಿ ಅಥವಾ ರೋಗ ಕಾರಣವಾಗಬಹುದು.",
    ),
    "mold": (
        "Leaf-mold-like signs may include pale areas above leaves and fuzzy growth below when foliage stays humid.",
        "ಎಲೆ ಬೂಷ್ಟಿನ ಲಕ್ಷಣಗಳಲ್ಲಿ ಮೇಲ್ಭಾಗದಲ್ಲಿ ತಿಳಿ ಭಾಗಗಳು ಮತ್ತು ಕೆಳಗೆ ಮೃದುವಾದ ಬೂಷ್ಟು ಇರಬಹುದು; ತೇವ ಹೆಚ್ಚಾದಾಗ ಕಾಣಿಸಬಹುದು.",
    ),
    "scald": (
        "Leaf-scald-like signs may form pale or brown bands along the leaf edge or tip. Other growing stresses can look similar.",
        "ಎಲೆ ಸುಡುವಿಕೆಯಂತಹ ಲಕ್ಷಣಗಳು ಎಲೆ ಅಂಚು ಅಥವಾ ತುದಿಯಲ್ಲಿ ತಿಳಿ ಅಥವಾ ಕಂದು ಪಟ್ಟಿಗಳಂತೆ ಕಾಣಿಸಬಹುದು. ಹಲವು ಬೆಳವಣಿಗೆ ಒತ್ತಡಗಳೂ ಹೋಲಬಹುದು.",
    ),
}

SAMPLE_RATES = {key: crop["price"] for key, crop in CROPS.items()}
LOGIN_FAILURES = {}
RATE_LIMIT_SECONDS = 900
MAX_LOGIN_FAILURES = 8
MAX_GEMINI_CALLS = 25


def check_gemini_rate_limit():
    now = time.time()
    recent = [t for t in st.session_state.get("explain_times", []) if now - t < RATE_LIMIT_SECONDS]
    if len(recent) >= MAX_GEMINI_CALLS:
        st.warning(tx(
            "You have reached the 15-minute AI request limit. Please wait a few minutes and try again.",
            "15 ನಿಮಿಷಗಳ AI ವಿನಂತಿ ಮಿತಿಯನ್ನು ತಲುಪಿದ್ದೀರಿ. ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.",
        ))
        return False
    recent.append(now)
    st.session_state.explain_times = recent
    return True


def render_gemini_missing_caption():
    st.caption(tx(
        "To enable Gemini AI features locally, add GEMINI_API_KEY to .streamlit/secrets.toml.",
        "ಸ್ಥಳೀಯವಾಗಿ Gemini AI ಸೇವೆಗಳನ್ನು ಪಡೆಯಲು .streamlit/secrets.toml ಫೈಲ್‌ನಲ್ಲಿ GEMINI_API_KEY ಸೇರಿಸಿ.",
    ))


def render_voice_capture(key_prefix, api_key, target_state_key, *, label=None):
    """Render mic recorder / audio upload and transcribe into target_state_key."""
    prompt_label = label or tx("Record or upload a voice note (English / ಕನ್ನಡ)", "ಧ್ವನಿ ಟಿಪ್ಪಣಿಯನ್ನು ರೆಕಾರ್ಡ್ ಅಥವಾ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ (English / ಕನ್ನಡ)")
    audio_file = None
    if hasattr(st, "audio_input"):
        audio_file = st.audio_input(prompt_label, key=f"{key_prefix}_mic")
    if audio_file is None:
        audio_file = st.file_uploader(
            tx("Or upload an audio clip", "ಅಥವಾ ಆಡಿಯೋ ಕ್ಲಿಪ್ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ"),
            type=["wav", "mp3", "m4a", "ogg"],
            key=f"{key_prefix}_upload",
        )
    if audio_file is not None and st.button(tx("🎙️ Transcribe voice note", "🎙️ ಧ್ವನಿಯನ್ನು ಪಠ್ಯಕ್ಕೆ ಪರಿವರ್ತಿಸಿ"), key=f"{key_prefix}_transcribe"):
        if check_gemini_rate_limit():
            try:
                with st.spinner(tx("Transcribing audio with Gemini…", "Gemini ಮೂಲಕ ಧ್ವನಿಯನ್ನು ಪಠ್ಯಕ್ಕೆ ಪರಿವರ್ತಿಸಲಾಗುತ್ತಿದೆ…")):
                    transcript = gemini_features.transcribe_field_audio(
                        api_key,
                        audio_file.getvalue(),
                        mime_type=getattr(audio_file, "type", None) or "audio/wav",
                        language=st.session_state.get("language", "English"),
                    )
                st.session_state[target_state_key] = transcript
                st.success(tx("Voice note transcribed.", "ಧ್ವನಿ ಟಿಪ್ಪಣಿ ಪಠ್ಯವಾಗಿದೆ."))
            except Exception as exc:
                st.error(f"{tx('Could not transcribe that audio clip.', 'ಈ ಆಡಿಯೋ ಕ್ಲಿಪ್ ಅನ್ನು ಪಠ್ಯಕ್ಕೆ ಪರಿವರ್ತಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ.')} ({gemini_features.format_user_error(exc)})")


def render_tts_player(text_to_speak, button_label, state_key, api_key):
    """Synthesize and play WAV speech for English or Kannada text."""
    language = st.session_state.get("language", "English")
    cache_tag = (language, text_to_speak)
    if st.button(button_label, key=f"{state_key}_btn"):
        if check_gemini_rate_limit():
            try:
                with st.spinner(tx("Generating spoken audio…", "ಧ್ವನಿ ಮಾರ್ಗದರ್ಶನ ಸಿದ್ಧಪಡಿಸಲಾಗುತ್ತಿದೆ…")):
                    wav_bytes = gemini_features.synthesize_guidance_audio(
                        api_key,
                        text_to_speak,
                        language=language,
                    )
                st.session_state[state_key] = (cache_tag, wav_bytes)
            except Exception as exc:
                st.error(f"{tx('Voice playback is currently unavailable.', 'ಧ್ವನಿ ಪ್ಲೇಬ್ಯಾಕ್ ಸದ್ಯಕ್ಕೆ ಲಭ್ಯವಿಲ್ಲ.')} ({gemini_features.format_user_error(exc)})")
    cached = st.session_state.get(state_key)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == cache_tag and cached[1]:
        st.audio(cached[1], format="audio/wav")


def render_citations(citations, queries=None):
    if queries:
        st.caption(tx("Search queries", "ಹುಡುಕಾಟ ಪ್ರಶ್ನೆಗಳು") + ": " + " · ".join(queries))
    if citations:
        links = " · ".join(f"[{item['title']}]({item['url']})" for item in citations[:5])
        st.caption(tx("Sources", "ಮೂಲಗಳು") + ": " + links)


def get_user_by_id(user_id):
    return core.get_user_by_id(user_id)


def set_signed_in_user(row, *, is_demo=False):
    st.session_state.user = {
        "id": row["id"],
        "email": row["email"],
        "name": row["name"],
        "is_demo": is_demo,
    }
    st.session_state.recent_scans = [] if is_demo else core.list_user_scans(row["id"], limit=20)
    st.session_state.last_scan = None
    st.session_state.scan_triage = None
    st.session_state.scan_diagnosis = None
    st.session_state.scan_audio_bytes = None


def is_admin(user):
    if not user or user.get("is_demo"):
        return False
    admin_email = setting("ADMIN_EMAIL").strip().lower()
    return bool(admin_email and user["email"].lower() == admin_email)


def tx(english, kannada):
    return kannada if st.session_state.get("language") == "ಕನ್ನಡ" else english


CROP_NAMES_KN = {
    "rice": "ಭತ್ತ",
    "maize": "ಮೆಕ್ಕೆಜೋಳ",
    "tomato": "ಟೊಮೇಟೊ",
    "arecanut": "ಅಡಿಕೆ",
    "ragi": "ರಾಗಿ",
}

CROP_GUIDES_KN = {
    "rice": ("ಖರೀಫ್ (ಜೂನ್–ಅಕ್ಟೋಬರ್)", "ಜೇಡಿ ಅಥವಾ ಜೇಡಿ ಮಣ್ಣು", "ಹೆಚ್ಚು; ಆರಂಭದಲ್ಲಿ ನೀರು ನಿಲ್ಲಬಹುದು"),
    "maize": ("ಖರೀಫ್ ಮತ್ತು ರಬಿ", "ನೀರು ಸರಿಯಾಗಿ ಹರಿಯುವ ಲೋಮಿ ಮಣ್ಣು", "ಮಧ್ಯಮ; ಹೂ ಬಿಡುವ ಸಮಯದಲ್ಲಿ ಮುಖ್ಯ"),
    "tomato": ("ರಬಿ ಮತ್ತು ಬೇಸಿಗೆ", "ನೀರು ಸರಿಯಾಗಿ ಹರಿಯುವ ಲೋಮಿ ಮಣ್ಣು", "ಮಧ್ಯಮ; ಎಲೆಗಳು ಒದ್ದೆಯಾಗದಂತೆ ನೋಡಿಕೊಳ್ಳಿ"),
    "arecanut": ("ವರ್ಷಪೂರ್ತಿ", "ಲ್ಯಾಟರೈಟ್ ಮತ್ತು ಕೆಂಪು ಲೋಮಿ ಮಣ್ಣು", "ಹೆಚ್ಚು; ನಿಯಮಿತ ನೀರಾವರಿ"),
    "ragi": ("ಖರೀಫ್ (ಜೂನ್–ಜುಲೈ)", "ಕೆಂಪು ಲೋಮಿ ಅಥವಾ ಹಗುರ ಮಣ್ಣು", "ಕಡಿಮೆ; ಬರವನ್ನು ತಡೆದುಕೊಳ್ಳುತ್ತದೆ"),
}

DISEASE_NAMES_KN = {
    "healthy foot": "ಆರೋಗ್ಯಕರ ಕಾಂಡದ ಬುಡ", "healthy leaf": "ಆರೋಗ್ಯಕರ ಎಲೆ", "healthy": "ಆರೋಗ್ಯಕರ",
    "koleroga": "ಕೊಳೆರೋಗ", "stem damage": "ಕಾಂಡ ಹಾನಿ", "yellow leaf": "ಹಳದಿ ಎಲೆ",
    "common rust": "ಸಾಮಾನ್ಯ ತುಕ್ಕು ರೋಗ", "gray leaf spot": "ಬೂದು ಎಲೆ ಮಚ್ಚೆ", "northern leaf blight": "ಉತ್ತರ ಎಲೆ ಅಂಗಮಾರಿ",
    "downy mildew": "ಡೌನಿ ಮಿಲ್ಡ್ಯೂ", "mottle": "ಮಚ್ಚೆ ಬಣ್ಣ", "smut": "ಕಾಡಿಗೆ ರೋಗ", "wilt": "ಬಾಡುವಿಕೆ",
    "bacterial leaf blight": "ಬ್ಯಾಕ್ಟೀರಿಯಾ ಎಲೆ ಅಂಗಮಾರಿ", "brown spot": "ಕಂದು ಮಚ್ಚೆ", "leaf blast": "ಎಲೆ ಸ್ಫೋಟ ರೋಗ",
    "leaf scald": "ಎಲೆ ಸುಡುವಿಕೆ", "sheath blight": "ಎಲೆಯ ಕವಚದ ಅಂಗಮಾರಿ", "bacterial spot": "ಬ್ಯಾಕ್ಟೀರಿಯಾ ಮಚ್ಚೆ",
    "early blight": "ಆರಂಭಿಕ ಅಂಗಮಾರಿ", "late blight": "ತಡ ಅಂಗಮಾರಿ", "leaf curl virus": "ಎಲೆ ಮುದುಡುವ ವೈರಸ್",
    "leaf mold": "ಎಲೆ ಬೂಷ್ಟು", "mosaic virus": "ಮೋಸಾಯಿಕ್ ವೈರಸ್", "septoria leaf spot": "ಸೆಪ್ಟೋರಿಯಾ ಎಲೆ ಮಚ್ಚೆ",
    "spider mites": "ಜೇಡ ಹುಳ", "target spot": "ಗುರಿ ಆಕಾರದ ಎಲೆ ಮಚ್ಚೆ",
    "gemini extended screening": "Gemini ವಿಸ್ತೃತ ಪರಿಶೀಲನೆ",
}


def crop_name(key):
    if key == "other":
        return tx("Other crop (Gemini vision)", "ಇತರ ಬೆಳೆ (Gemini ವಿಶ್ಲೇಷಣೆ)")
    return CROP_NAMES_KN.get(key, CROPS[key]["name"]) if st.session_state.get("language") == "ಕನ್ನಡ" else CROPS[key]["name"]


def crop_icon(key):
    return CROPS[key]["icon"] if key in CROPS else "🌱"


def disease_name(label):
    english = label.replace("_", " ").title()
    if st.session_state.get("language") != "ಕನ್ನಡ":
        return english
    for crop_key in CROPS:
        prefix = crop_key + "_"
        if label.startswith(prefix):
            detail = label[len(prefix):].replace("_", " ")
            return f"{crop_name(crop_key)} · {DISEASE_NAMES_KN.get(detail, detail)}"
    return DISEASE_NAMES_KN.get(label.replace("_", " "), english)


def scan_error_text(error):
    if st.session_state.get("language") != "ಕನ್ನಡ":
        return error
    translated = {
        "Choose an image smaller than 5 MB.": "5 MB ಗಿಂತ ಕಡಿಮೆ ಗಾತ್ರದ ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ.",
        "That file is not a valid image.": "ಈ ಫೈಲ್ ಮಾನ್ಯವಾದ ಚಿತ್ರವಲ್ಲ. JPG ಅಥವಾ PNG ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ.",
        "The server could not analyze this photo. Please try again later.": "ಚಿತ್ರವನ್ನು ವಿಶ್ಲೇಷಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.",
        "The model output does not match the configured disease labels.": "ಮಾದರಿಯ ಫಲಿತಾಂಶವು ರೋಗದ ಲೇಬಲ್‌ಗಳಿಗೆ ಹೊಂದಿಕೆಯಾಗಿಲ್ಲ.",
        "No disease labels are configured for this crop.": "ಈ ಬೆಳೆಗೆ ರೋಗದ ಲೇಬಲ್‌ಗಳು ಲಭ್ಯವಿಲ್ಲ.",
    }
    if error.startswith(("The crop could not be identified clearly.", "The supported crop could not be identified clearly.")):
        return "ಬೆಳೆಯನ್ನು ಸ್ಪಷ್ಟವಾಗಿ ಗುರುತಿಸಲಾಗಲಿಲ್ಲ. ಭತ್ತ, ಮೆಕ್ಕೆಜೋಳ, ಟೊಮೇಟೊ, ಅಡಿಕೆ ಅಥವಾ ರಾಗಿ ಎಲೆಯ ಹತ್ತಿರದ ಸ್ಪಷ್ಟ ಚಿತ್ರವನ್ನು ಬಳಸಿ."
    if error.startswith("The photo looks more like "):
        return "ಚಿತ್ರದಲ್ಲಿರುವ ಬೆಳೆ ಮತ್ತು ನೀವು ಆಯ್ಕೆ ಮಾಡಿದ ಬೆಳೆ ಒಂದೇ ಆಗಿಲ್ಲ. ಸರಿಯಾದ ಬೆಳೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ."
    return translated.get(error, error)


def apply_design_system():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Lora:wght@400;500;600;700&display=swap');
    :root{--paper:#f5f2eb;--forest:#233b2b;--sage:#626c5c;--pale:#ebede2;--lime:#dbed98}
    html{scroll-behavior:smooth}.stApp,[data-testid="stAppViewContainer"]{background:var(--paper);color:#1d2e22}
    [data-testid="stHeader"]{background:rgba(245,242,235,.9)}.block-container{max-width:1220px;padding-top:3.1rem;padding-bottom:4rem}
    h1,h2,h3,h4{color:var(--forest);font-family:Lora,Georgia,serif!important;letter-spacing:-.025em}
    p,label,span,li,input,textarea,button{font-family:'DM Sans',Arial,sans-serif}
    [data-testid="stSidebar"]{background:var(--forest)}[data-testid="stSidebar"] *{color:#f5f3eb}
    [data-testid="stSidebar"] h1{font-size:1.8rem;color:#fffefa!important}
    [data-testid="stSidebar"] [data-baseweb="select"] > div{background:#fffefa!important}
    [data-testid="stSidebar"] [data-baseweb="select"] *{color:var(--forest)!important}
    [data-testid="stSidebar"] button{background:#fffefa!important;color:var(--forest)!important;border-color:#fffefa!important}
    [data-testid="stSidebar"] button *{color:var(--forest)!important}
    [data-testid="stSidebar"] [role="combobox"]{background:#fffefa!important;color:var(--forest)!important}
    [data-testid="stSidebar"] [role="combobox"] *{color:var(--forest)!important}
    div[data-testid="stFormSubmitButton"] button,button[kind="primary"]{background:var(--forest);color:white;border:1px solid var(--forest);border-radius:999px;font-weight:700;min-height:2.8rem}
    button[kind="secondary"]{border-radius:999px;border-color:#b9c1b1;color:var(--forest)}
    [data-testid="stMetric"]{background:#fffefa;border:1px solid #e4e2d8;border-radius:16px;padding:1rem}
    [data-testid="stExpander"],[data-testid="stFileUploader"]{background:#fffefa;border-radius:16px}
    .terra-nav{display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:.4rem .15rem 1.1rem;color:var(--forest)}
    .terra-brand{font:700 1.55rem Lora,Georgia,serif;letter-spacing:-.04em;white-space:nowrap}.terra-nav-links{display:flex;gap:clamp(1rem,3vw,2.5rem);font-size:.92rem}
    .terra-nav a,.terra-footer a{color:inherit;text-decoration:none}.terra-pill{border:1px solid #aeb7a8;border-radius:999px;padding:.75rem 1.1rem;white-space:nowrap;font-weight:600}
    .terra-hero{min-height:500px;border-radius:24px;overflow:hidden;display:flex;align-items:flex-end;padding:clamp(2rem,6vw,5.5rem);color:white;background:linear-gradient(90deg,rgba(15,34,22,.76),rgba(15,34,22,.08)),url('/app/static/images/terra-golden-fields.jpg') center/cover}
    .terra-hero-copy{max-width:720px}.terra-eyebrow{text-transform:uppercase;letter-spacing:.15em;font-size:.76rem;font-weight:700;margin:0 0 1rem}
    .terra-hero h1{color:#fffefa;font-size:clamp(3rem,7.5vw,6.4rem);line-height:.98;margin:.2rem 0 1.25rem}.terra-hero p{color:#f5f3eb;max-width:490px;font-size:1.1rem;line-height:1.65}
    .terra-cta{display:inline-block;color:var(--forest);background:var(--lime);text-decoration:none;border-radius:999px;padding:.9rem 1.3rem;font-weight:700}
    .terra-intro{text-align:center;max-width:880px;margin:auto;padding:3.7rem 1rem 2.4rem}.terra-intro h2,.terra-section h2{font-size:clamp(2rem,4.5vw,3.4rem);line-height:1.1}
    .terra-intro p,.terra-section p{color:#5e685d;line-height:1.75}.terra-section{padding:3rem clamp(.5rem,3vw,2.6rem);margin:2rem 0}
    .terra-practices{background:var(--pale);border-radius:24px}.terra-grid3,.terra-notes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem}
    .terra-card,.terra-note{border:1px solid rgba(35,59,43,.12);background:#fffefa;border-radius:17px;overflow:hidden}.terra-card{padding:1.3rem;min-height:160px}
    .terra-card h3,.terra-note h3{font-size:1.2rem}.terra-card p,.terra-note p{color:#5d685c;line-height:1.6}.terra-farm{display:grid;grid-template-columns:1.1fr .9fr;min-height:380px;border-radius:24px;overflow:hidden;background:var(--forest);color:#f5f3eb}
    .terra-farm-image{min-height:300px;background:url('/app/static/images/terra-farm-life.jpg') center/cover}.terra-farm-copy{padding:clamp(1.6rem,4vw,4rem);align-self:center}
    .terra-farm-copy h2{color:#f5f3eb;font-size:clamp(2rem,4vw,3rem)}.terra-farm-copy p{color:#e1e6dc;line-height:1.75}
    .terra-crops{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.7rem}.terra-crop{border-top:1px solid #c9cbbf;padding:1rem .4rem;color:var(--forest)}.terra-crop span{display:block;color:#687364;font-size:.85rem;margin-top:.5rem}
    .terra-note img{width:100%;height:195px;object-fit:cover;display:block}.terra-note-copy{padding:1rem}.terra-cta-panel{border-radius:24px;background:var(--lime);padding:3rem;text-align:center;margin:2rem 0}.terra-cta-panel h2{font-size:clamp(2rem,4vw,3.4rem)}
    .terra-footer{display:flex;justify-content:space-between;gap:1rem;border-radius:20px;background:var(--forest);padding:1.5rem 2rem;color:#f5f3eb}.terra-footer .terra-brand{color:#f5f3eb}
    .app-welcome{border-radius:22px;min-height:285px;display:flex;align-items:flex-end;padding:clamp(1.5rem,4vw,3.2rem);color:white;margin-bottom:1.5rem;background:linear-gradient(90deg,rgba(19,42,27,.78),rgba(19,42,27,.1)),url('/app/static/images/terra-golden-fields.jpg') center 53%/cover}
    .app-welcome h1{color:#fffefa;font-size:clamp(2.4rem,5vw,4.4rem);margin:.25rem 0 .65rem}.app-welcome p{max-width:570px;color:#f5f3eb;line-height:1.65}
    @media(max-width:760px){.terra-nav{flex-wrap:wrap}.terra-nav-links{order:3;width:100%;overflow:auto}.terra-hero{min-height:420px;padding:1.6rem}.terra-grid3,.terra-notes,.terra-farm{grid-template-columns:1fr}.terra-crops{grid-template-columns:repeat(2,1fr)}.terra-footer{flex-direction:column}.block-container{padding-left:1rem;padding-right:1rem}}
    </style>""", unsafe_allow_html=True)


def render_landing():
    nav_col, lang_col = st.columns([4, 1.3])
    with lang_col:
        st.radio(
            "Language",
            ["English", "ಕನ್ನಡ"],
            horizontal=True,
            label_visibility="collapsed",
            key="language",
        )
    st.markdown(f"""
    <nav class="terra-nav"><div class="terra-brand">AgriAI<span style="color:#8b9a58">.</span></div>
    <div class="terra-nav-links"><a href="#our-story">{tx('Our story', 'ನಮ್ಮ ಕಥೆ')}</a><a href="#our-approach">{tx('Our approach', 'ನಮ್ಮ ವಿಧಾನ')}</a><a href="#supported-crops">{tx('What we grow', 'ಬೆಂಬಲಿತ ಬೆಳೆಗಳು')}</a><a href="#field-notes">{tx('Field notes', 'ಕ್ಷೇತ್ರ ಟಿಪ್ಪಣಿ')}</a></div>
    <a class="terra-pill" href="#auth">{tx('Sign in · ಕನ್ನಡ', 'ಸೈನ್ ಇನ್ · English')}</a></nav>
    <section class="terra-hero"><div class="terra-hero-copy"><div class="terra-eyebrow">{tx('Smart agriculture · English + ಕನ್ನಡ', 'ಸ್ಮಾರ್ಟ್ ಕೃಷಿ · English + ಕನ್ನಡ')}</div>
    <h1>{tx('Good food.<br>Better earth.', 'ಉತ್ತಮ ಆಹಾರ.<br>ಸಮೃದ್ಧ ಭೂಮಿ.')}</h1><p>{tx('Practical crop guidance for the people who grow our food. Check a crop photo, learn what to look for, and plan your next step.', 'ನಮ್ಮ ಆಹಾರವನ್ನು ಬೆಳೆಯುವ ರೈತರಿಗಾಗಿ ಪ್ರಾಯೋಗಿಕ ಬೆಳೆ ಮಾರ್ಗದರ್ಶನ. ಬೆಳೆಯ ಚಿತ್ರವನ್ನು ಪರಿಶೀಲಿಸಿ, ಲಕ್ಷಣಗಳನ್ನು ತಿಳಿಯಿರಿ ಮತ್ತು ಮುಂದಿನ ಕ್ರಮವನ್ನು ಯೋಜಿಸಿ.')}</p>
    <a class="terra-cta" href="#auth">{tx('Explore AgriAI ↘', 'AgriAI ನೋಡಿ ↘')}</a></div></section>
    <section class="terra-intro" id="our-story"><div class="terra-eyebrow" style="color:#75816d">{tx('Rooted in the field', 'ಕ್ಷೇತ್ರದ ಅನುಭವದಿಂದ')}</div>
    <h2>{tx('A healthier harvest starts with better information.', 'ಆರೋಗ್ಯಕರ ಬೆಳೆಗೆ ಸರಿಯಾದ ಮಾಹಿತಿಯೇ ಮೊದಲ ಹೆಜ್ಜೆ.')}</h2><p>{tx('AgriAI brings crop photo screening, growing guides, market-rate notes, voice Q&A, and everyday farm tools together in one simple place.', 'AgriAI ಬೆಳೆ ಚಿತ್ರ ಪರಿಶೀಲನೆ, ಕೃಷಿ ಮಾರ್ಗದರ್ಶಿಗಳು, ಮಾರುಕಟ್ಟೆ ದರಗಳು, ಧ್ವನಿ ಸಲಹೆ ಮತ್ತು ಕೃಷಿ ಸಾಧನಗಳನ್ನು ಒಂದೇ ಸುಲಭ ಸ್ಥಳದಲ್ಲಿ ತರುತ್ತದೆ.')}</p></section>
    """, unsafe_allow_html=True)
    st.markdown('<div id="auth"></div>', unsafe_allow_html=True)


def show_auth():
    render_landing()
    left, center, right = st.columns([1, 1.25, 1])
    with center:
        st.subheader(tx("Your AgriAI field desk", "ನಿಮ್ಮ AgriAI ಕೃಷಿ ಸಹಾಯಕ"))
        st.caption(tx("Sign in, create a free account, or try the live demo.", "ಸೈನ್ ಇನ್ ಮಾಡಿ, ಉಚಿತ ಖಾತೆ ತೆರೆಯಿರಿ ಅಥವಾ ಲೈವ್ ಡೆಮೊ ಪ್ರಯತ್ನಿಸಿ."))
        if st.button(tx("🌿 Try Live Demo (No Sign-Up)", "🌿 ಲೈವ್ ಡೆಮೊ ಪ್ರಯತ್ನಿಸಿ (ಖಾತೆ ಬೇಡ)"), key="demo_signin"):
            set_signed_in_user(
                {"id": 0, "email": "demo@agriai.local", "name": tx("Demo Grower", "ಪ್ರಾಯೋಗಿಕ ಕೃಷಿಕರು")},
                is_demo=True,
            )
            st.rerun()
        mode_labels = {"Sign in": tx("Sign in", "ಸೈನ್ ಇನ್"), "Create account": tx("Create account", "ಖಾತೆ ತೆರೆಯಿರಿ")}
        mode = st.radio(
            tx("Choose an option", "ಒಂದು ಆಯ್ಕೆಯನ್ನು ಆರಿಸಿ"),
            list(mode_labels.keys()),
            format_func=mode_labels.get,
            horizontal=True,
            label_visibility="collapsed",
        )
        if mode == "Sign in":
            with st.form("login_form", clear_on_submit=False):
                email = st.text_input(tx("Email", "ಇಮೇಲ್"), max_chars=120).strip().lower()
                password = st.text_input(tx("Password", "ಪಾಸ್‌ವರ್ಡ್"), type="password", max_chars=128)
                submitted = st.form_submit_button(tx("Sign in", "ಸೈನ್ ಇನ್"), type="primary")
            if submitted:
                now = time.time()
                attempts = [t for t in LOGIN_FAILURES.get(email, []) if now - t < RATE_LIMIT_SECONDS]
                if len(attempts) >= MAX_LOGIN_FAILURES:
                    st.error(tx("Too many attempts. Please wait 15 minutes and try again.", "ಹಲವು ವಿಫಲ ಪ್ರಯತ್ನಗಳಾಗಿವೆ. 15 ನಿಮಿಷ ಕಾಯ್ದು ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ."))
                else:
                    user = core.authenticate_user(email, password)
                    if user:
                        LOGIN_FAILURES.pop(email, None)
                        set_signed_in_user(user)
                        st.rerun()
                    else:
                        attempts.append(now)
                        LOGIN_FAILURES[email] = attempts
                        st.error(tx("Email or password is incorrect.", "ಇಮೇಲ್ ಅಥವಾ ಪಾಸ್‌ವರ್ಡ್ ತಪ್ಪಾಗಿದೆ."))
        else:
            with st.form("register_form", clear_on_submit=True):
                name = st.text_input(tx("Full name", "ಪೂರ್ಣ ಹೆಸರು"), max_chars=80).strip()
                email = st.text_input(tx("Email", "ಇಮೇಲ್"), max_chars=120).strip().lower()
                password = st.text_input(tx("Password", "ಪಾಸ್‌ವರ್ಡ್"), type="password", max_chars=128)
                submitted = st.form_submit_button(tx("Create account", "ಖಾತೆ ತೆರೆಯಿರಿ"), type="primary")
            if submitted:
                if not name:
                    st.error(tx("Enter your name.", "ನಿಮ್ಮ ಹೆಸರನ್ನು ನಮೂದಿಸಿ."))
                elif not core.EMAIL_RE.fullmatch(email):
                    st.error(tx("Enter a valid email address.", "ಮಾನ್ಯವಾದ ಇಮೇಲ್ ವಿಳಾಸವನ್ನು ನಮೂದಿಸಿ."))
                elif len(password) < 8 or not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
                    st.error(tx("Use at least 8 characters, including a letter and a number.", "ಕನಿಷ್ಠ 8 ಅಕ್ಷರಗಳು, ಒಂದು ಅಕ್ಷರ ಮತ್ತು ಒಂದು ಸಂಖ್ಯೆಯನ್ನು ಬಳಸಿ."))
                else:
                    try:
                        user = core.create_user(email, name, password)
                    except core.DuplicateEmailError:
                        user = None
                    if user:
                        set_signed_in_user(user)
                        st.success(tx("Your account is ready.", "ನಿಮ್ಮ ಖಾತೆ ಸಿದ್ಧವಾಗಿದೆ."))
                        st.rerun()
                    else:
                        st.error(tx("An account with that email already exists. Sign in instead.", "ಈ ಇಮೇಲ್‌ನಲ್ಲಿ ಈಗಾಗಲೇ ಖಾತೆ ಇದೆ. ಸೈನ್ ಇನ್ ಮಾಡಿ."))
    st.markdown(f"""
    <section class="terra-section terra-practices" id="our-approach"><div class="terra-eyebrow" style="color:#75816d">{tx('How AgriAI helps', 'AgriAI ಹೇಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ')}</div>
    <h2>{tx('Useful guidance, grounded in the growing season.', 'ಬೆಳೆಯ ಋತುವಿಗೆ ತಕ್ಕ ಉಪಯುಕ್ತ ಮಾರ್ಗದರ್ಶನ.')}</h2><div class="terra-grid3">
    <article class="terra-card"><h3>{tx('📷 Check a crop photo', '📷 ಬೆಳೆ ಚಿತ್ರ ಪರಿಶೀಲಿಸಿ')}</h3><p>{tx('Screen crop photos with calibrated triage and bilingual English + Kannada explanations.', 'ಕ್ಯಾಲಿಬ್ರೇಟೆಡ್ ತೀವ್ರತೆ ಪರೀಕ್ಷೆ ಮತ್ತು ದ್ವಿಭಾಷಾ ವಿವರಣೆಯೊಂದಿಗೆ ಬೆಳೆ ಚಿತ್ರಗಳನ್ನು ಪರಿಶೀಲಿಸಿ.')}</p></article>
    <article class="terra-card"><h3>{tx('🎙️ Ask by voice or text', '🎙️ ಧ್ವನಿ ಅಥವಾ ಪಠ್ಯದಲ್ಲಿ ಕೇಳಿ')}</h3><p>{tx('Use the bilingual Field Advisor with live Google Search grounding and spoken audio playback.', 'Google Search ಆಧಾರಿತ ದ್ವಿಭಾಷಾ ಕೃಷಿ ಸಲಹೆಗಾರ ಮತ್ತು ಧ್ವನಿ ಪ್ಲೇಬ್ಯಾಕ್ ಬಳಸಿ.')}</p></article>
    <article class="terra-card"><h3>{tx('📈 Plan with useful tools', '📈 ಕೃಷಿ ಸಾಧನಗಳಿಂದ ಯೋಜಿಸಿ')}</h3><p>{tx('View live and shared mandi rates, regional alerts, and everyday farm calculators.', 'ನೇರ ಮತ್ತು ಹಂಚಿದ ಮಾರುಕಟ್ಟೆ ದರಗಳು, ಪ್ರಾದೇಶಿಕ ಎಚ್ಚರಿಕೆಗಳು ಮತ್ತು ಕೃಷಿ ಲೆಕ್ಕಾಚಾರಗಳನ್ನು ನೋಡಿ.')}</p></article></div></section>
    <section class="terra-farm"><div class="terra-farm-image" role="img" aria-label="Farmer caring for crops"></div><div class="terra-farm-copy">
    <div class="terra-eyebrow" style="color:#d7e8ad">{tx('A field-first approach', 'ಕ್ಷೇತ್ರ-ಮೊದಲ ವಿಧಾನ')}</div><h2>{tx('Technology should make field knowledge easier to use.', 'ತಂತ್ರಜ್ಞಾನವು ಕೃಷಿ ಜ್ಞಾನವನ್ನು ಬಳಸಲು ಸುಲಭಗೊಳಿಸಬೇಕು.')}</h2>
    <p>{tx('AgriAI is a helpful starting point: take a clear photo, review the signs, and decide what to check next. A local agriculture expert can help confirm the cause.', 'AgriAI ಒಂದು ಸಹಾಯಕ ಆರಂಭಿಕ ಸಾಧನ: ಸ್ಪಷ್ಟ ಚಿತ್ರ ತೆಗೆದು, ಲಕ್ಷಣಗಳನ್ನು ಪರಿಶೀಲಿಸಿ, ಮುಂದಿನ ಕ್ರಮ ನಿರ್ಧರಿಸಿ. ಚಿಕಿತ್ಸೆಗೆ ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ.')}</p></div></section>
    <section class="terra-section" id="supported-crops"><div class="terra-eyebrow" style="color:#75816d">{tx('In season, in the field', 'ಋತುವಿನಲ್ಲಿ, ಹೊಲದಲ್ಲಿ')}</div><h2>{tx('Five core crops plus Gemini extended screening.', 'ಐದು ಮುಖ್ಯ ಬೆಳೆಗಳು ಮತ್ತು Gemini ವಿಸ್ತೃತ ಪರಿಶೀಲನೆ.')}</h2>
    <div class="terra-crops"><div class="terra-crop"><b>🌾 {crop_name('rice')}</b><span>{tx('Kharif · clay soil', 'ಖರೀಫ್ · ಜೇಡಿ ಮಣ್ಣು')}</span></div><div class="terra-crop"><b>🌽 {crop_name('maize')}</b><span>{tx('Kharif and rabi', 'ಖರೀಫ್ ಮತ್ತು ರಬಿ')}</span></div><div class="terra-crop"><b>🍅 {crop_name('tomato')}</b><span>{tx('Rabi and summer', 'ರಬಿ ಮತ್ತು ಬೇಸಿಗೆ')}</span></div><div class="terra-crop"><b>🌴 {crop_name('arecanut')}</b><span>{tx('Year-round', 'ವರ್ಷಪೂರ್ತಿ')}</span></div><div class="terra-crop"><b>🌿 {crop_name('ragi')}</b><span>{tx('Kharif · hardy crop', 'ಖರೀಫ್ · ಗಟ್ಟಿ ಬೆಳೆ')}</span></div></div></section>
    <section class="terra-section" id="field-notes"><div class="terra-eyebrow" style="color:#75816d">{tx('Field notes', 'ಕ್ಷೇತ್ರ ಟಿಪ್ಪಣಿಗಳು')}</div><h2>{tx('Look closely. Learn as you grow.', 'ಹತ್ತಿರದಿಂದ ಗಮನಿಸಿ. ಬೆಳೆದಂತೆ ಕಲಿಯಿರಿ.')}</h2><div class="terra-notes">
    <article class="terra-note"><img src="/app/static/images/terra-hands-soil.jpg" alt="Hands caring for living soil"><div class="terra-note-copy"><small>{tx('Soil & care', 'ಮಣ್ಣು ಮತ್ತು ಆರೈಕೆ')}</small><h3>{tx('Start with the ground beneath the crop.', 'ಬೆಳೆಯ ಕೆಳಗಿನ ಮಣ್ಣಿನಿಂದ ಪ್ರಾರಂಭಿಸಿ.')}</h3><p>{tx('Use soil testing and local recommendations to guide nutrient decisions.', 'ಪೋಷಕಾಂಶ ನಿರ್ಧಾರಗಳಿಗೆ ಮಣ್ಣಿನ ಪರೀಕ್ಷೆ ಮತ್ತು ಸ್ಥಳೀಯ ಶಿಫಾರಸುಗಳನ್ನು ಬಳಸಿ.')}</p></div></article>
    <article class="terra-note"><img src="/app/static/images/terra-seasonal-harvest.jpg" alt="Seasonal harvest"><div class="terra-note-copy"><small>{tx('Seasonal growing', 'ಋತುಮಾನದ ಕೃಷಿ')}</small><h3>{tx('Keep a steady eye on the season.', 'ಋತುವಿನ ಮೇಲೆ ನಿರಂತರ ನಿಗಾ ಇಡಿ.')}</h3><p>{tx('Track crop stage, water, and local conditions as you plan field work.', 'ಬೆಳೆ ಹಂತ, ನೀರು ಮತ್ತು ಸ್ಥಳೀಯ ಪರಿಸ್ಥಿತಿಗಳನ್ನು ಗಮನಿಸಿ ಕೆಲಸ ಯೋಜಿಸಿ.')}</p></div></article>
    <article class="terra-note"><img src="/app/static/images/terra-soil-life.jpg" alt="Healthy soil and green crops"><div class="terra-note-copy"><small>{tx('Plant health', 'ಸಸ್ಯ ಆರೋಗ್ಯ')}</small><h3>{tx('Notice changes before they spread.', 'ಹರಡುವ ಮುನ್ನವೇ ಬದಲಾವಣೆಗಳನ್ನು ಗಮನಿಸಿ.')}</h3><p>{tx('Photograph symptoms clearly and compare several plants over time.', 'ಲಕ್ಷಣಗಳ ಸ್ಪಷ್ಟ ಚಿತ್ರ ತೆಗೆದು ಹಲವು ಸಸ್ಯಗಳನ್ನು ಹೋಲಿಸಿ.')}</p></div></article></div></section>
    <section class="terra-cta-panel"><div class="terra-eyebrow">{tx('Your next field check', 'ನಿಮ್ಮ ಮುಂದಿನ ಪರಿಶೀಲನೆ')}</div><h2>{tx('Make your next growing decision with more confidence.', 'ನಿಮ್ಮ ಮುಂದಿನ ಕೃಷಿ ನಿರ್ಧಾರವನ್ನು ಹೆಚ್ಚು ವಿಶ್ವಾಸದಿಂದ ತೆಗೆದುಕೊಳ್ಳಿ.')}</h2><p>{tx('Open your field desk for crop scans, voice advisor, growing guides, live rates, and farm calculators.', 'ಬೆಳೆ ಪರಿಶೀಲನೆ, ಧ್ವನಿ ಸಲಹೆಗಾರ, ಮಾರ್ಗದರ್ಶಿ, ನೇರ ದರ ಮತ್ತು ಕೃಷಿ ಸಾಧನಗಳಿಗಾಗಿ ನಿಮ್ಮ ಡೆಸ್ಕ್ ತೆರೆಯಿರಿ.')}</p><a class="terra-cta" href="#auth" style="background:#233b2b;color:white">{tx('Get started ↗', 'ಪ್ರಾರಂಭಿಸಿ ↗')}</a></section>
    <footer class="terra-footer"><div><div class="terra-brand">AgriAI.</div><small>{tx('Practical crop guidance · English + ಕನ್ನಡ', 'ಪ್ರಾಯೋಗಿಕ ಬೆಳೆ ಮಾರ್ಗದರ್ಶನ · English + ಕನ್ನಡ')}</small></div><div>{tx('Rooted in the field. Growing together.', 'ಕ್ಷೇತ್ರದಲ್ಲಿ ಬೇರೂರಿದೆ. ಒಟ್ಟಾಗಿ ಬೆಳೆಯೋಣ.')}</div></footer>
    """, unsafe_allow_html=True)


def crop_for_label(label):
    return next((key for key in CROPS if label.startswith(key + "_")), None)


def disease_guidance(label):
    lower = label.lower()
    for key in ("healthy", "koleroga", "yellow", "stem", "mottle", "smut", "mildew", "wilt", "mold", "scald", "bacterial", "virus", "rust", "mites", "spot", "blight"):
        if key in lower:
            return DISEASE_GUIDANCE[key]
    return (
        "This screening label may have several possible causes. Compare symptoms across several plants and ask a local agriculture officer to confirm.",
        "ಈ ಪರಿಶೀಲನಾ ಫಲಿತಾಂಶಕ್ಕೆ ಹಲವು ಕಾರಣಗಳಿರಬಹುದು. ಹಲವು ಸಸ್ಯಗಳ ಲಕ್ಷಣಗಳನ್ನು ಹೋಲಿಸಿ, ಸ್ಥಳೀಯ ಕೃಷಿ ಅಧಿಕಾರಿಯಿಂದ ದೃಢಪಡಿಸಿಕೊಳ್ಳಿ.",
    )


def run_scan(photo_bytes, selected_crop="auto"):
    return core.run_crop_model(photo_bytes, selected_crop)


def _persist_scan_update(user, result, *, triage=None, diagnosis=None, notes=None):
    record_id = result.get("record_id")
    if user and not user.get("is_demo") and record_id:
        core.update_scan_record(record_id, user["id"], triage=triage, diagnosis=diagnosis, notes=notes)


def render_scan_result(result, user=None):
    is_extended = result.get("mode") == "gemini_extended"
    if is_extended:
        st.info(tx("Extended crop screening via Gemini Vision (outside the 5 local model crops).", "ವಿಸ್ತೃತ ಬೆಳೆ ಪರಿಶೀಲನೆ (ಸ್ಥಳೀಯ 5 ಬೆಳೆಗಳ ಹೊರತಾದ ಬೆಳೆಗೆ Gemini ದೃಷ್ಟಿ ವಿಶ್ಲೇಷಣೆ)."))
    else:
        st.success(f"{tx('Detected crop', 'ಪತ್ತೆಯಾದ ಬೆಳೆ')}: {crop_name(result['crop'])} · {result['crop_confidence']:.0%} {tx('confidence', 'ಖಚಿತತೆ')}")
        best = result["results"][0]
        label = best["label"]
        display_disease_name = disease_name(label)
        confidence = best["confidence"]
        if confidence < 0.30:
            st.warning(tx("The model is not confident about this photo. Try a clear close-up in good light.", "ಈ ಚಿತ್ರದ ಬಗ್ಗೆ ಮಾದರಿಗೆ ಖಚಿತತೆ ಕಡಿಮೆ. ಉತ್ತಮ ಬೆಳಕಿನಲ್ಲಿ ಹತ್ತಿರದಿಂದ ಸ್ಪಷ್ಟ ಚಿತ್ರ ತೆಗೆದುಕೊಳ್ಳಿ."))
        else:
            st.subheader(display_disease_name)
            st.progress(min(max(confidence, 0.0), 1.0), text=f"{tx('Model score', 'ಮಾದರಿಯ ಅಂಕ')}: {confidence:.0%}")
            english, kannada = disease_guidance(label)
            with st.expander(tx("Disease information", "ರೋಗದ ಮಾಹಿತಿ"), expanded=True):
                if st.session_state.get("language") == "ಕನ್ನಡ":
                    st.markdown(f"**ಸಂಭವ್ಯ ಲಕ್ಷಣಗಳು:** {kannada}")
                    st.markdown("**ಪರಿಶೀಲನೆ ಮತ್ತು ಮುಂದಿನ ಕ್ರಮ:** ಪೂರ್ಣ ಸಸ್ಯ ಮತ್ತು ಹಾನಿಗೊಂಡ ಎಲೆಗಳ ಚಿತ್ರ ತೆಗೆದು, ಲಕ್ಷಣ ಆರಂಭವಾದ ದಿನವನ್ನು ದಾಖಲಿಸಿ. ಚಿಕಿತ್ಸೆಗೂ ಮೊದಲು ಸ್ಥಳೀಯ ಕೃಷಿ ಅಧಿಕಾರಿಯಿಂದ ದೃಢಪಡಿಸಿಕೊಳ್ಳಿ.")
                else:
                    st.markdown(f"**Possible signs:** {english}")
                    st.markdown("**Check and next step:** Photograph the whole plant and affected leaves, note when symptoms began, and ask a local agriculture officer to confirm before treatment.")
        if len(result["results"]) > 1:
            with st.expander(tx("Other model results", "ಮಾದರಿಯ ಇತರ ಫಲಿತಾಂಶಗಳು")):
                for item in result["results"][1:]:
                    st.write(f"{disease_name(item['label'])} — {item['confidence']:.0%}")
        st.caption(tx("AI screening only. Confirm with a local agriculture expert before treatment.", "ಇದು AI ಪ್ರಾಥಮಿಕ ಪರಿಶೀಲನೆ ಮಾತ್ರ. ಚಿಕಿತ್ಸೆಗೂ ಮೊದಲು ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರಿಂದ ದೃಢಪಡಿಸಿಕೊಳ್ಳಿ."))

    key = setting("GEMINI_API_KEY")
    st.divider()
    st.subheader(tx("Gemini AI Assistant", "Gemini AI ಸಹಾಯಕ"))
    if not key:
        st.button(tx("🎯 Run calibrated photo triage", "🎯 ಫೋಟೋ ಗುಣಮಟ್ಟ ಮತ್ತು ತೀವ್ರತೆ ಪರೀಕ್ಷಿಸಿ"), key="triage_disabled", disabled=True)
        st.button(tx("✨ Generate bilingual diagnosis", "✨ ದ್ವಿಭಾಷಾ AI ವಿಶ್ಲೇಷಣೆ ಪಡೆಯಿರಿ"), key="explain_scan_disabled", disabled=True)
        render_gemini_missing_caption()
        return

    with st.expander(tx("Optional field notes or voice symptom description", "ಐಚ್ಛಿಕ ಕ್ಷೇತ್ರ ಟಿಪ್ಪಣಿ ಅಥವಾ ಧ್ವನಿ ವಿವರಣೆ"), expanded=False):
        render_voice_capture("scan_voice", key, "scan_field_notes")
        field_notes = st.text_area(
            tx("Field notes (symptoms, days since onset, soil moisture)", "ಕ್ಷೇತ್ರ ಟಿಪ್ಪಣಿ (ಲಕ್ಷಣಗಳು, ಎಷ್ಟು ದಿನಗಳಿಂದ, ಮಣ್ಣಿನ ತೇವಾಂಶ)"),
            key="scan_field_notes",
            max_chars=400,
            height=80,
        )

    col_triage, col_diag = st.columns(2)
    with col_triage:
        if st.button(tx("🎯 Calibrated photo triage", "🎯 ಫೋಟೋ ತೀವ್ರತೆ ಪರೀಕ್ಷಿಸಿ"), key="run_triage"):
            if check_gemini_rate_limit():
                try:
                    with st.spinner(tx("Evaluating photo quality and severity…", "ಚಿತ್ರದ ಗುಣಮಟ್ಟ ಮತ್ತು ತೀವ್ರತೆಯನ್ನು ಪರಿಶೀಲಿಸಲಾಗುತ್ತಿದೆ…")):
                        triage_data = gemini_features.triage_crop_photo(
                            key,
                            result["photo"],
                            expected_crop=None if is_extended else result["crop"],
                            notes=field_notes,
                        )
                    st.session_state.scan_triage = triage_data
                    _persist_scan_update(user, result, triage=triage_data, notes=field_notes)
                except Exception as exc:
                    st.error(f"{tx('Calibrated photo triage is currently unavailable.', 'ಫೋಟೋ ತೀವ್ರತೆ ಪರೀಕ್ಷೆ ಸದ್ಯಕ್ಕೆ ಲಭ್ಯವಿಲ್ಲ.')} ({gemini_features.format_user_error(exc)})")

    with col_diag:
        if st.button(tx("✨ AI diagnosis", "✨ AI ವಿಶ್ಲೇಷಣೆ ಪಡೆಯಿರಿ"), type="primary", key="explain_scan"):
            if check_gemini_rate_limit():
                try:
                    active_lang = st.session_state.get("language", "English")
                    with st.spinner(tx("Generating fast crop guidance…", "ವೇಗವಾಗಿ ಬೆಳೆ ಮಾರ್ಗದರ್ಶನ ಸಿದ್ಧಪಡಿಸಲಾಗುತ್ತಿದೆ…")):
                        if is_extended:
                            diag_dict = gemini_features.diagnose_crop_fast(
                                key,
                                result["photo"],
                                language=active_lang,
                                notes=field_notes,
                                triage=st.session_state.get("scan_triage"),
                                model_name=setting("GEMINI_MODEL", gemini_features.FAST_MODEL),
                                extended=True,
                            )
                        else:
                            crop_obj = CROPS[result["crop"]]
                            best_item = result["results"][0]
                            diag_dict = gemini_features.diagnose_crop_fast(
                                key,
                                result["photo"],
                                crop_name=crop_obj["name"],
                                scan_label=best_item["label"],
                                scan_confidence=best_item["confidence"],
                                language=active_lang,
                                notes=field_notes,
                                triage=st.session_state.get("scan_triage"),
                                model_name=setting("GEMINI_MODEL", gemini_features.FAST_MODEL),
                                extended=False,
                            )
                    st.session_state.scan_diagnosis = diag_dict
                    st.session_state.scan_audio_bytes = None
                    _persist_scan_update(user, result, diagnosis=diag_dict, notes=field_notes)
                except Exception as exc:
                    st.error(f"{tx('The AI diagnosis service is unavailable.', 'AI ವಿಶ್ಲೇಷಣೆ ಸೇವೆ ಈಗ ಲಭ್ಯವಿಲ್ಲ.')} ({gemini_features.format_user_error(exc)})")

    triage = st.session_state.get("scan_triage")
    if triage:
        st.markdown(f"**{tx('Calibrated triage (Gemini Decision 1)', 'ಕ್ಯಾಲಿಬ್ರೇಟೆಡ್ ಪರಿಶೀಲನೆ (Gemini Decision 1)')}**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(tx("Crop photo", "ಬೆಳೆ ಚಿತ್ರ"), f"{triage['is_crop_photo']:.0%}")
        m2.metric(tx("Photo clarity", "ಚಿತ್ರದ ಸ್ಪಷ್ಟತೆ"), f"{triage['photo_clear']:.0%}")
        m3.metric(tx("Visible signs", "ರೋಗ ಲಕ್ಷಣ"), f"{triage['disease_signs_visible']:.0%}")
        m4.metric(tx("Severity (0–3)", "ತೀವ್ರತೆ (0–3)"), f"{triage['severity_score']:.1f}", triage["severity_label"])
        if triage["photo_clear"] < 0.5:
            st.warning(tx("Photo clarity scored low. Consider retaking a sharper close-up in daylight.", "ಚಿತ್ರದ ಸ್ಪಷ್ಟತೆ ಕಡಿಮೆ ಇದೆ. ಹಗಲು ಬೆಳಕಿನಲ್ಲಿ ಹತ್ತಿರದ ಸ್ಪಷ್ಟ ಚಿತ್ರ ತೆಗೆದುಕೊಳ್ಳಿ."))
        if triage["escalate_recommended"]:
            st.warning(tx("Moderate-to-high visible severity detected. Share this scan with a local KVK or agriculture officer.", "ಮಧ್ಯಮದಿಂದ ಹೆಚ್ಚಿನ ತೀವ್ರತೆ ಕಂಡುಬಂದಿದೆ. ಸ್ಥಳೀಯ KVK ಅಥವಾ ಕೃಷಿ ಅಧಿಕಾರಿಗೆ ತೋರಿಸಿ."))

    diagnosis = st.session_state.get("scan_diagnosis")
    if diagnosis:
        is_kn = st.session_state.get("language") == "ಕನ್ನಡ"
        primary_suffix = "kn" if is_kn else "en"
        secondary_suffix = "en" if is_kn else "kn"
        secondary_lang = "English" if is_kn else "ಕನ್ನಡ"

        # If the user switched app language after generating, translate on the fly if missing
        if not diagnosis.get(f"summary_{primary_suffix}") and diagnosis.get(f"summary_{secondary_suffix}"):
            if check_gemini_rate_limit():
                try:
                    with st.spinner(tx("Translating guidance…", "ಮಾರ್ಗದರ್ಶನ ಅನುವಾದಿಸಲಾಗುತ್ತಿದೆ…")):
                        diagnosis = gemini_features.translate_diagnosis_fields(
                            key,
                            diagnosis,
                            to_language="ಕನ್ನಡ" if is_kn else "English",
                            model_name=setting("GEMINI_MODEL", gemini_features.FAST_MODEL),
                        )
                    st.session_state.scan_diagnosis = diagnosis
                    _persist_scan_update(user, result, diagnosis=diagnosis)
                except Exception:
                    pass

        primary_summary = diagnosis.get(f"summary_{primary_suffix}") or diagnosis.get(f"summary_{secondary_suffix}", "")
        primary_signs = diagnosis.get(f"visible_signs_{primary_suffix}") or diagnosis.get(f"visible_signs_{secondary_suffix}", [])
        primary_steps = diagnosis.get(f"safe_next_steps_{primary_suffix}") or diagnosis.get(f"safe_next_steps_{secondary_suffix}", [])
        primary_escalation = diagnosis.get(f"escalation_guidance_{primary_suffix}") or diagnosis.get(f"escalation_guidance_{secondary_suffix}", "")

        if diagnosis.get("consistent_with_scan"):
            st.success(tx("Visual signs look consistent with the screening label.", "ಕಾಣುವ ಲಕ್ಷಣಗಳು ಪ್ರಾಥಮಿಕ ಫಲಿತಾಂಶಕ್ಕೆ ಹೊಂದಿಕೆಯಾಗುತ್ತವೆ."))
        else:
            st.warning(tx("Visual signs may differ from the screening label—confirm with an expert.", "ಕಾಣುವ ಲಕ್ಷಣಗಳು ಲೇಬಲ್‌ಗಿಂತ ಭಿನ್ನವಾಗಿರಬಹುದು—ತಜ್ಞರಿಂದ ದೃಢಪಡಿಸಿಕೊಳ್ಳಿ."))

        st.info(primary_summary)
        st.markdown(f"**{tx('Visible signs', 'ಕಾಣುವ ಲಕ್ಷಣಗಳು')}**")
        for item in primary_signs:
            st.markdown(f"- {item}")
        st.markdown(f"**{tx('Safe next steps', 'ಸುರಕ್ಷಿತ ಮುಂದಿನ ಕ್ರಮಗಳು')}**")
        for item in primary_steps:
            st.markdown(f"- {item}")
        st.markdown(f"**{tx('When to consult an expert', 'ತಜ್ಞರನ್ನು ಯಾವಾಗ ಸಂಪರ್ಕಿಸಬೇಕು')}:** {primary_escalation}")

        secondary_label = tx("Read in ಕನ್ನಡ", "Read in English")
        with st.expander(secondary_label):
            sec_summary = diagnosis.get(f"summary_{secondary_suffix}", "")
            if not sec_summary:
                if st.button(tx("🌐 Translate to ಕನ್ನಡ", "🌐 Translate to English"), key="translate_diag_btn"):
                    if check_gemini_rate_limit():
                        try:
                            with st.spinner(tx("Translating…", "ಅನುವಾದಿಸಲಾಗುತ್ತಿದೆ…")):
                                updated = gemini_features.translate_diagnosis_fields(
                                    key,
                                    diagnosis,
                                    to_language=secondary_lang,
                                    model_name=setting("GEMINI_MODEL", gemini_features.FAST_MODEL),
                                )
                            st.session_state.scan_diagnosis = updated
                            _persist_scan_update(user, result, diagnosis=updated)
                            st.rerun()
                        except Exception:
                            st.error(tx("Translation is currently unavailable.", "ಅನುವಾದ ಸದ್ಯಕ್ಕೆ ಲಭ್ಯವಿಲ್ಲ."))
            else:
                st.write(sec_summary)
                for item in diagnosis.get(f"visible_signs_{secondary_suffix}", []):
                    st.markdown(f"- {item}")
                for item in diagnosis.get(f"safe_next_steps_{secondary_suffix}", []):
                    st.markdown(f"- {item}")
                st.write(diagnosis.get(f"escalation_guidance_{secondary_suffix}", ""))

        spoken_text = " ".join([primary_summary, *primary_steps, primary_escalation])
        render_tts_player(
            spoken_text,
            tx("🔊 Listen to guidance", "🔊 ಮಾರ್ಗದರ್ಶನವನ್ನು ಕೇಳಿ"),
            "scan_audio_bytes",
            key,
        )


def page_home(user):
    st.markdown(f"""
    <section class="app-welcome"><div><div class="terra-eyebrow">{tx('Your AgriAI field desk', 'ನಿಮ್ಮ AgriAI ಕೃಷಿ ಸಹಾಯಕ')}</div>
    <h1>{tx('Good day, grower.', 'ಶುಭ ದಿನ, ಕೃಷಿಕರೇ.')}</h1><p>{tx('Check crop photos, explore growing guides, and use practical tools for the work ahead.', 'ಬೆಳೆ ಚಿತ್ರಗಳನ್ನು ಪರಿಶೀಲಿಸಿ, ಬೆಳೆಯ ಮಾರ್ಗದರ್ಶಿಗಳನ್ನು ನೋಡಿ ಮತ್ತು ಕೃಷಿ ಸಾಧನಗಳನ್ನು ಬಳಸಿ.')}</p></div></section>
    """, unsafe_allow_html=True)
    st.caption(f"{tx('Welcome back', 'ಮತ್ತೆ ಸ್ವಾಗತ')}, {user['name']}.")
    st.warning(tx("AI results are screening guidance. Confirm crop problems with a local agriculture expert before treatment.", "AI ಫಲಿತಾಂಶಗಳು ಪ್ರಾಥಮಿಕ ಪರಿಶೀಲನೆ ಮಾತ್ರ. ಚಿಕಿತ್ಸೆಗೂ ಮೊದಲು ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರಿಂದ ದೃಢಪಡಿಸಿಕೊಳ್ಳಿ."))
    cols = st.columns(4)
    cards = [
        ("📷", tx("Scan a crop", "ಬೆಳೆ ಪರಿಶೀಲಿಸಿ"), tx("Upload a photo for calibrated triage and bilingual Gemini guidance.", "ಕ್ಯಾಲಿಬ್ರೇಟೆಡ್ ತೀವ್ರತೆ ಪರೀಕ್ಷೆ ಮತ್ತು ದ್ವಿಭಾಷಾ Gemini ಮಾರ್ಗದರ್ಶನಕ್ಕೆ ಚಿತ್ರ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.")),
        ("🎙️", tx("Field Advisor", "ಕೃಷಿ ಸಲಹೆಗಾರ"), tx("Ask crop, weather, or price questions by text or voice.", "ಬೆಳೆ, ಹವಾಮಾನ ಅಥವಾ ದರದ ಪ್ರಶ್ನೆಗಳನ್ನು ಪಠ್ಯ ಅಥವಾ ಧ್ವನಿಯಲ್ಲಿ ಕೇಳಿ.")),
        ("🌾", tx("Explore crops", "ಬೆಳೆಗಳ ಮಾಹಿತಿ"), tx("See growing conditions for five supported crops.", "ಬೆಂಬಲಿತ ಐದು ಬೆಳೆಗಳ ಬೆಳವಣಿಗೆ ಮಾಹಿತಿಯನ್ನು ನೋಡಿ.")),
        ("₹", tx("Market rates", "ಮಾರುಕಟ್ಟೆ ದರ"), tx("View shared rates and check live APMC prices via Search.", "ಹಂಚಿದ ದರಗಳು ಮತ್ತು ನೇರ APMC ಮಾರುಕಟ್ಟೆ ಬೆಲೆಗಳನ್ನು ನೋಡಿ.")),
    ]
    for col, (icon, title, text) in zip(cols, cards):
        with col:
            st.subheader(f"{icon} {title}")
            st.write(text)
    history_items = st.session_state.get("recent_scans", [])
    if not user.get("is_demo"):
        history_items = core.list_user_scans(user["id"], limit=5)
        st.session_state.recent_scans = history_items
    if history_items:
        st.subheader(tx("Recent checks", "ಇತ್ತೀಚಿನ ಪರಿಶೀಲನೆಗಳು"))
        for item in history_items[:5]:
            sev = ""
            if item.get("triage"):
                sev = f" · {tx('Severity', 'ತೀವ್ರತೆ')} {item['triage'].get('severity_score', 0):.1f}/3"
            st.write(f"{crop_icon(item['crop'])} {crop_name(item['crop'])} · {disease_name(item['label'])}{sev} · {item['date']}")


def page_scan(user):
    st.title(tx("Crop health scan", "ಬೆಳೆ ಆರೋಗ್ಯ ಪರಿಶೀಲನೆ"))
    st.write(tx("Upload a clear crop photo. AgriAI will screen for plant clarity, supported crops, and visible symptoms.", "ಬೆಳೆಯ ಸ್ಪಷ್ಟ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ. AgriAI ಚಿತ್ರದ ಸ್ಪಷ್ಟತೆ, ಬೆಂಬಲಿತ ಬೆಳೆ ಮತ್ತು ಲಕ್ಷಣಗಳನ್ನು ಪರಿಶೀಲಿಸುತ್ತದೆ."))
    crop_options = ["auto", *CROPS]
    selected = st.selectbox(
        tx("Crop selection (optional)", "ಬೆಳೆ ಆಯ್ಕೆ (ಐಚ್ಛಿಕ)"),
        crop_options,
        format_func=lambda key: tx("🤖 Auto-detect crop", "🤖 ಬೆಳೆಯನ್ನು ಸ್ವಯಂಚಾಲಿತವಾಗಿ ಪತ್ತೆಮಾಡಿ") if key == "auto" else f"{CROPS[key]['icon']} {crop_name(key)}",
    )
    api_key = setting("GEMINI_API_KEY")
    use_guardrail = False
    if api_key:
        use_guardrail = st.checkbox(
            tx("Run Gemini non-plant & clarity guardrail automatically (recommended)", "Gemini ಅಸಂಬದ್ಧ ಚಿತ್ರ ಮತ್ತು ಸ್ಪಷ್ಟತೆ ತಪಾಸಣೆಯನ್ನು ಸ್ವಯಂಚಾಲಿತವಾಗಿ ನಡೆಸಿ (ಶಿಫಾರಸು)"),
            value=True,
            key="scan_guardrail_enabled",
        )

    photo = st.file_uploader(tx("Photo of the affected part", "ಹಾನಿಗೊಂಡ ಭಾಗದ ಚಿತ್ರ"), type=["jpg", "jpeg", "png", "webp"], max_upload_size=5)
    if photo:
        valid_image = True
        try:
            preview = Image.open(io.BytesIO(photo.getvalue())).convert("RGB")
            st.image(preview, caption=tx("Selected crop photo", "ಆಯ್ಕೆಮಾಡಿದ ಬೆಳೆ ಚಿತ್ರ"), width="stretch")
        except Exception:
            valid_image = False
            st.error(scan_error_text("That file is not a valid image."))
        if valid_image and st.button(tx("Detect disease", "ರೋಗ ಪತ್ತೆಮಾಡಿ"), type="primary", key="detect_disease"):
            photo_bytes = photo.getvalue()
            triage_data = None
            blocked_non_plant = False
            if use_guardrail and api_key and check_gemini_rate_limit():
                try:
                    with st.spinner(tx("Running Gemini non-plant & clarity guardrail…", "Gemini ಚಿತ್ರ ಸ್ಪಷ್ಟತೆ ಮತ್ತು ಸಸ್ಯ ತಪಾಸಣೆ ನಡೆಯುತ್ತಿದೆ…")):
                        triage_data = gemini_features.triage_crop_photo(
                            api_key,
                            photo_bytes,
                            expected_crop=None if selected == "auto" else selected,
                        )
                    if triage_data["is_crop_photo"] < 0.45:
                        blocked_non_plant = True
                        st.error(tx(
                            f"This image does not look like a crop leaf, stem, or fruit (crop photo score: {triage_data['is_crop_photo']:.0%}). Please upload a clear plant photo.",
                            f"ಈ ಚಿತ್ರವು ಬೆಳೆಯ ಎಲೆ, ಕಾಂಡ ಅಥವಾ ಹಣ್ಣಿನಂತೆ ಕಾಣುತ್ತಿಲ್ಲ (ಬೆಳೆ ಚಿತ್ರ ಅಂಕ: {triage_data['is_crop_photo']:.0%}). ದಯವಿಟ್ಟು ಸ್ಪಷ್ಟ ಸಸ್ಯದ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
                        ))
                        st.session_state.last_scan = None
                    elif triage_data["photo_clear"] < 0.45:
                        st.warning(tx("Photo clarity scored low—results may be less reliable. Try a sharper close-up in daylight.", "ಚಿತ್ರದ ಸ್ಪಷ್ಟತೆ ಕಡಿಮೆ ಇದೆ—ಫಲಿತಾಂಶ ಕಡಿಮೆ ನಿಖರವಾಗಿರಬಹುದು. ಹಗಲು ಬೆಳಕಿನಲ್ಲಿ ಸ್ಪಷ್ಟ ಚಿತ್ರ ಬಳಸಿ."))
                except Exception:
                    triage_data = None

            if not blocked_non_plant:
                with st.spinner(tx("Checking the photo and analyzing the crop…", "ಚಿತ್ರವನ್ನು ಪರಿಶೀಲಿಸಿ ಬೆಳೆಯನ್ನು ವಿಶ್ಲೇಷಿಸಲಾಗುತ್ತಿದೆ…")):
                    result = run_scan(photo_bytes, selected)

                # Fall back to Gemini extended crop screening if photo is a valid plant outside the 5 Keras classes
                if (
                    "error" in result
                    and api_key
                    and selected == "auto"
                    and result.get("stage") == "crop_identification"
                    and (triage_data is None or triage_data["is_crop_photo"] >= 0.45)
                    and check_gemini_rate_limit()
                ):
                    try:
                        with st.spinner(tx("Crop outside the 5 local classes—running Gemini extended screening…", "ಸ್ಥಳೀಯ 5 ಬೆಳೆಗಳ ಹೊರಗಿನ ಬೆಳೆ—Gemini ವಿಸ್ತೃತ ಪರಿಶೀಲನೆ ನಡೆಯುತ್ತಿದೆ…")):
                            diag_dict = gemini_features.diagnose_crop_fast(
                                api_key,
                                photo_bytes,
                                language=st.session_state.get("language", "English"),
                                triage=triage_data,
                                model_name=setting("GEMINI_MODEL", gemini_features.FAST_MODEL),
                                extended=True,
                            )
                        result = {
                            "mode": "gemini_extended",
                            "crop": "other",
                            "crop_confidence": triage_data["crop_match_confidence"] if triage_data else 0.75,
                            "results": [{"label": "gemini_extended_screening", "confidence": 1.0}],
                            "photo": photo_bytes,
                            "date": date.today().isoformat(),
                        }
                        if not user.get("is_demo"):
                            result["record_id"] = core.save_scan_record(
                                user["id"],
                                crop="other",
                                label="gemini_extended_screening",
                                confidence=result["crop_confidence"],
                                triage=triage_data,
                                diagnosis=diag_dict,
                            )
                        st.session_state.last_scan = result
                        st.session_state.scan_triage = triage_data
                        st.session_state.scan_diagnosis = diag_dict
                        st.session_state.scan_audio_bytes = None
                        st.session_state.recent_scans.insert(0, {
                            "crop": "other",
                            "label": "gemini_extended_screening",
                            "date": result["date"],
                            "triage": triage_data,
                        })
                    except Exception:
                        st.error(scan_error_text(result["error"]))
                        st.session_state.last_scan = None
                elif "error" in result:
                    st.error(scan_error_text(result["error"]))
                    st.session_state.last_scan = None
                else:
                    if not user.get("is_demo"):
                        result["record_id"] = core.save_scan_record(
                            user["id"],
                            crop=result["crop"],
                            label=result["results"][0]["label"],
                            confidence=result["results"][0]["confidence"],
                            triage=triage_data,
                        )
                    st.session_state.last_scan = result
                    st.session_state.scan_triage = triage_data
                    st.session_state.scan_diagnosis = None
                    st.session_state.scan_audio_bytes = None
                    st.session_state.recent_scans.insert(0, {
                        "crop": result["crop"],
                        "label": result["results"][0]["label"],
                        "date": result["date"],
                        "triage": triage_data,
                    })
    result = st.session_state.get("last_scan")
    if result:
        render_scan_result(result, user=user)

    if not user.get("is_demo"):
        saved_scans = core.list_user_scans(user["id"], limit=10)
        if saved_scans:
            with st.expander(tx("Saved scan history", "ಉಳಿಸಿದ ಪರಿಶೀಲನೆಗಳ ಇತಿಹಾಸ")):
                for entry in saved_scans:
                    sev = f" · {tx('Severity', 'ತೀವ್ರತೆ')} {entry['triage']['severity_score']:.1f}/3" if entry.get("triage") else ""
                    st.markdown(f"- {crop_icon(entry['crop'])} **{crop_name(entry['crop'])}** · {disease_name(entry['label'])}{sev} · `{entry['date']}`")
                    if entry.get("diagnosis"):
                        diag = entry["diagnosis"]
                        summary = diag.get("summary_kn") if st.session_state.get("language") == "ಕನ್ನಡ" else diag.get("summary_en")
                        if summary:
                            st.caption(summary)


def page_crops():
    st.title(tx("Crop information", "ಬೆಳೆಗಳ ಮಾಹಿತಿ"))
    columns = st.columns(2)
    for index, (key, crop) in enumerate(CROPS.items()):
        with columns[index % 2]:
            st.subheader(f"{crop['icon']} {crop_name(key)}")
            season, soil, water = CROP_GUIDES_KN[key] if st.session_state.get("language") == "ಕನ್ನಡ" else (crop["season"], crop["soil"], crop["water"])
            st.caption(season)
            st.write(f"**{tx('Soil', 'ಮಣ್ಣು')}:** {soil}")
            st.write(f"**{tx('Water', 'ನೀರು')}:** {water}")
            st.write("**" + tx("Model labels", "ಮಾದರಿಯ ರೋಗ ವರ್ಗಗಳು") + ":** " + ", ".join(disease_name(label) for label in MODEL_LABELS if label.startswith(key + "_")))


def get_market_rates():
    data = core.get_market_rates_record()
    if not data or not isinstance(data.get("prices"), dict):
        return {"prices": SAMPLE_RATES.copy(), "date": "Sample", "source": "Example rates"}
    return data


def page_market(user):
    st.title(tx("Market rates", "ಮಾರುಕಟ್ಟೆ ದರ"))
    st.caption(tx("Indicative rates per quintal. Check the date and source; these values may not match your local market.", "ಪ್ರತಿ ಕ್ವಿಂಟಾಲ್‌ಗೆ ಸೂಚಕ ದರಗಳು. ದಿನಾಂಕ ಮತ್ತು ಮೂಲವನ್ನು ಪರಿಶೀಲಿಸಿ; ಸ್ಥಳೀಯ ಮಾರುಕಟ್ಟೆ ದರ ಬೇರೆಯಾಗಿರಬಹುದು."))
    rates = get_market_rates()
    cols = st.columns(3)
    for index, (key, crop) in enumerate(CROPS.items()):
        with cols[index % 3]:
            price = rates["prices"].get(key, SAMPLE_RATES[key])
            st.metric(f"{crop['icon']} {crop_name(key)}", f"₹{price:,.0f}")
            st.caption(tx("per quintal", "ಪ್ರತಿ ಕ್ವಿಂಟಾಲ್‌ಗೆ"))
    st.caption(f"{tx('As of', 'ದಿನಾಂಕ')}: {rates.get('date', 'Sample')} · {tx('Source', 'ಮೂಲ')}: {rates.get('source') or tx('Not provided', 'ನಮೂದಿಸಿಲ್ಲ')}")

    st.divider()
    st.subheader(tx("🔍 Live mandi price lookup (Google Search)", "🔍 ನೇರ ಮಾರುಕಟ್ಟೆ ದರ ಹುಡುಕಾಟ (Google Search)"))
    key = setting("GEMINI_API_KEY")
    if not key:
        render_gemini_missing_caption()
    else:
        col_c, col_m = st.columns(2)
        with col_c:
            market_crop = st.selectbox(
                tx("Crop", "ಬೆಳೆ"),
                list(CROPS.keys()),
                format_func=lambda k: f"{CROPS[k]['icon']} {crop_name(k)}",
                key="live_market_crop",
            )
        with col_m:
            market_place = st.text_input(
                tx("APMC / District / State", "APMC / ಜಿಲ್ಲೆ / ರಾಜ್ಯ"),
                value="Karnataka",
                max_chars=80,
                key="live_market_place",
            )
        if st.button(tx("Check live mandi rates", "ನೇರ ಮಾರುಕಟ್ಟೆ ದರ ಪರಿಶೀಲಿಸಿ"), key="check_live_market"):
            if check_gemini_rate_limit():
                try:
                    with st.spinner(tx("Searching recent mandi prices…", "ಇತ್ತೀಚಿನ ಮಾರುಕಟ್ಟೆ ದರಗಳನ್ನು ಹುಡುಕಲಾಗುತ್ತಿದೆ…")):
                        query = (
                            f"Find the latest APMC / mandi market price range per quintal for {CROPS[market_crop]['name']} "
                            f"in or near {market_place or 'Karnataka'}. Summarize modal, min, and max prices if available and note the reporting date."
                        )
                        st.session_state.market_live_brief = gemini_features.ask_field_advisor(
                            key,
                            query,
                            language=st.session_state.get("language", "English"),
                            location=market_place,
                            crop=CROPS[market_crop]["name"],
                            model_name=setting("GEMINI_MODEL", gemini_features.FAST_MODEL),
                            use_search=True,
                        )
                        st.session_state.market_live_audio = None
                except Exception as exc:
                    st.error(f"{tx('Live market search is currently unavailable.', 'ನೇರ ಮಾರುಕಟ್ಟೆ ಹುಡುಕಾಟ ಸದ್ಯಕ್ಕೆ ಲಭ್ಯವಿಲ್ಲ.')} ({gemini_features.format_user_error(exc)})")
        live_brief = st.session_state.get("market_live_brief")
        if live_brief:
            st.info(live_brief["text"])
            render_citations(live_brief.get("citations"), live_brief.get("search_queries"))
            render_tts_player(
                live_brief["text"],
                tx("🔊 Listen to market summary", "🔊 ಮಾರುಕಟ್ಟೆ ಸಾರಾಂಶ ಕೇಳಿ"),
                "market_live_audio",
                key,
            )

    admin = is_admin(user)
    if not admin:
        st.info(tx("Rates are read-only for this account. The project owner maintains the shared rates.", "ಈ ಖಾತೆಯಲ್ಲಿ ದರಗಳನ್ನು ನೋಡಬಹುದು, ಬದಲಾಯಿಸಲಾಗುವುದಿಲ್ಲ. ಯೋಜನೆಯ ಮಾಲೀಕರು ದರಗಳನ್ನು ನಿರ್ವಹಿಸುತ್ತಾರೆ."))
        return

    st.subheader(tx("Update shared rates", "ಹಂಚಿದ ದರಗಳನ್ನು ನವೀಕರಿಸಿ"))
    with st.form("market_rates_form"):
        values = {}
        columns = st.columns(2)
        for index, (key, crop) in enumerate(CROPS.items()):
            with columns[index % 2]:
                values[key] = st.number_input(f"{crop_name(key)} · ₹ {tx('per quintal', 'ಪ್ರತಿ ಕ್ವಿಂಟಾಲ್‌ಗೆ')}", min_value=0.0, max_value=10000000.0, value=float(rates["prices"].get(key, SAMPLE_RATES[key])), step=10.0, key=f"rate_{key}")
        rate_day = st.date_input(tx("Rates as of", "ದರಗಳ ದಿನಾಂಕ"), value=date.today())
        source = st.text_input(tx("Source or market", "ದರದ ಮೂಲ ಅಥವಾ ಮಾರುಕಟ್ಟೆ"), value=rates.get("source", ""), max_chars=120, placeholder="Example: Hubballi APMC")
        save = st.form_submit_button(tx("Save shared rates", "ಹಂಚಿದ ದರಗಳನ್ನು ಉಳಿಸಿ"), type="primary")
    if save:
        data = {"prices": values, "date": rate_day.isoformat(), "source": source.strip()}
        core.save_market_rates_record(data)
        st.success(tx("Shared market rates saved.", "ಹಂಚಿದ ಮಾರುಕಟ್ಟೆ ದರಗಳನ್ನು ಉಳಿಸಲಾಗಿದೆ."))
        st.rerun()
    if st.button(tx("Reset to sample rates", "ಮಾದರಿ ದರಗಳಿಗೆ ಮರುಹೊಂದಿಸಿ")):
        core.reset_market_rates_record()
        st.success(tx("Rates reset to sample values.", "ದರಗಳನ್ನು ಮಾದರಿ ಮೌಲ್ಯಗಳಿಗೆ ಮರುಹೊಂದಿಸಲಾಗಿದೆ."))
        st.rerun()


def page_tools():
    st.title(tx("Farming tools", "ಕೃಷಿ ಸಾಧನಗಳು"))
    tab_fertilizer, tab_spray, tab_area = st.tabs([tx("Fertilizer", "ಗೊಬ್ಬರ"), tx("Pesticide label dose", "ಲೇಬಲ್ ಪ್ರಮಾಣ"), tx("Area converter", "ವಿಸ್ತೀರ್ಣ ಪರಿವರ್ತಕ")])
    with tab_fertilizer:
        st.subheader(tx("Fertilizer calculator", "ಗೊಬ್ಬರ ಲೆಕ್ಕಾಚಾರ"))
        st.caption(tx("Estimate product quantity from a recommended nutrient dose. Confirm recommendations with a soil test or agriculture officer.", "ಶಿಫಾರಸು ಮಾಡಿದ ಪೋಷಕಾಂಶದ ಪ್ರಮಾಣದಿಂದ ಗೊಬ್ಬರದ ಅಂದಾಜು ಪ್ರಮಾಣ ಲೆಕ್ಕಿಸಿ. ಮಣ್ಣಿನ ಪರೀಕ್ಷೆ ಅಥವಾ ಕೃಷಿ ಅಧಿಕಾರಿಯಿಂದ ದೃಢಪಡಿಸಿಕೊಳ್ಳಿ."))
        area = st.number_input(tx("Area (acres)", "ವಿಸ್ತೀರ್ಣ (ಎಕರೆ)"), min_value=0.01, value=1.0, step=0.25, key="fert_area")
        dose = st.number_input(tx("Recommended product dose (kg/acre)", "ಶಿಫಾರಸು ಮಾಡಿದ ಪ್ರಮಾಣ (ಕೆಜಿ/ಎಕರೆ)"), min_value=0.0, value=50.0, step=1.0, key="fert_dose")
        st.metric(tx("Estimated product quantity", "ಅಂದಾಜು ಗೊಬ್ಬರದ ಪ್ರಮಾಣ"), f"{area * dose:,.2f} kg")
    with tab_spray:
        st.subheader(tx("Pesticide calculator", "ಸಿಂಪಡಣೆ ಪ್ರಮಾಣದ ಲೆಕ್ಕ"))
        st.caption(tx("This only multiplies a dose printed on a registered product label. It does not recommend a chemical.", "ನೋಂದಾಯಿತ ಉತ್ಪನ್ನದ ಲೇಬಲ್‌ನಲ್ಲಿರುವ ಪ್ರಮಾಣವನ್ನು ಮಾತ್ರ ಲೆಕ್ಕಿಸುತ್ತದೆ. ಇದು ರಾಸಾಯನಿಕವನ್ನು ಶಿಫಾರಸು ಮಾಡುವುದಿಲ್ಲ."))
        litres = st.number_input(tx("Spray volume (litres)", "ಸಿಂಪಡಣೆ ದ್ರವದ ಪ್ರಮಾಣ (ಲೀಟರ್)"), min_value=0.0, value=15.0, step=1.0, key="spray_litres")
        label_dose = st.number_input(tx("Label dose (ml per litre)", "ಲೇಬಲ್ ಪ್ರಮಾಣ (ಮಿಲಿ/ಲೀಟರ್)"), min_value=0.0, value=1.0, step=0.1, key="spray_dose")
        st.metric(tx("Calculated label quantity", "ಲೆಕ್ಕಿಸಿದ ಪ್ರಮಾಣ"), f"{litres * label_dose:,.2f} ml")
    with tab_area:
        st.subheader(tx("Farm area converter", "ಕೃಷಿ ವಿಸ್ತೀರ್ಣ ಪರಿವರ್ತಕ"))
        acres = st.number_input(tx("Area in acres", "ವಿಸ್ತೀರ್ಣ (ಎಕರೆ)"), min_value=0.0, value=1.0, step=0.25, key="area_acres")
        st.metric(tx("Hectares", "ಹೆಕ್ಟೇರ್"), f"{acres * 0.404686:,.4f} ha")
        st.metric(tx("Square metres", "ಚದರ ಮೀಟರ್"), f"{acres * 4046.86:,.0f} m²")


def page_learn():
    st.title(tx("Learn and support", "ಕಲಿಕೆ ಮತ್ತು ಸಹಾಯ"))
    with st.expander(tx("Cultivation tips", "ಕೃಷಿ ಸಲಹೆಗಳು"), expanded=True):
        st.markdown(tx("- Use certified seed suited to your region and season.\n- Test soil before deciding fertilizer quantity.\n- Use proper spacing, drainage, and timely weeding.\n- Monitor crops weekly and photograph suspicious symptoms.", "- ನಿಮ್ಮ ಪ್ರದೇಶ ಮತ್ತು ಋತುವಿಗೆ ಹೊಂದುವ ಪ್ರಮಾಣಿತ ಬೀಜ ಬಳಸಿ.\n- ಗೊಬ್ಬರ ನಿರ್ಧರಿಸುವ ಮೊದಲು ಮಣ್ಣಿನ ಪರೀಕ್ಷೆ ಮಾಡಿ.\n- ಸರಿಯಾದ ಅಂತರ, ನೀರಿನ ಹರಿವು ಮತ್ತು ಸಮಯಕ್ಕೆ ಕಳೆ ತೆಗೆಯುವಿಕೆಯನ್ನು ಪಾಲಿಸಿ.\n- ವಾರಕ್ಕೊಮ್ಮೆ ಬೆಳೆ ಪರಿಶೀಲಿಸಿ, ಅನುಮಾನಾಸ್ಪದ ಲಕ್ಷಣಗಳ ಚಿತ್ರ ತೆಗೆದುಕೊಳ್ಳಿ."))
    with st.expander(tx("Pest and disease library", "ಕೀಟ ಮತ್ತು ರೋಗಗಳ ಮಾಹಿತಿ")):
        st.write(tx("Common warning signs include leaf spots, yellowing, wilting, powdery growth, holes, webbing, or fruit rot. Photograph both sides of the leaf and the whole plant.", "ಎಲೆ ಮಚ್ಚೆ, ಹಳದಿ ಬಣ್ಣ, ಬಾಡುವಿಕೆ, ಪುಡಿಯಂತಹ ಬೆಳವಣಿಗೆ, ರಂಧ್ರ, ಜಾಲ ಅಥವಾ ಹಣ್ಣಿನ ಕೊಳೆ ಸಾಮಾನ್ಯ ಎಚ್ಚರಿಕೆಯ ಲಕ್ಷಣಗಳು. ಎಲೆಯ ಎರಡೂ ಬದಿಗಳು ಮತ್ತು ಪೂರ್ಣ ಸಸ್ಯದ ಚಿತ್ರ ತೆಗೆದುಕೊಳ್ಳಿ."))
        st.caption(tx("AI output is a screening aid, not a confirmed diagnosis. Seek local extension advice before treatment.", "AI ಫಲಿತಾಂಶವು ಪ್ರಾಥಮಿಕ ಪರಿಶೀಲನೆ ಮಾತ್ರ; ದೃಢ ರೋಗನಿರ್ಣಯವಲ್ಲ. ಚಿಕಿತ್ಸೆಗೂ ಮೊದಲು ಸ್ಥಳೀಯ ಕೃಷಿ ಸಲಹೆ ಪಡೆಯಿರಿ."))
    with st.expander(tx("Pest and disease alerts", "ಕೀಟ ಮತ್ತು ರೋಗ ಎಚ್ಚರಿಕೆಗಳು")):
        st.write(tx("Check live agricultural advisories below or verify notices from your state agriculture department, KVK, or local extension office.", "ಕೆಳಗಿನ ನೇರ ಕೃಷಿ ಸಲಹೆಗಳನ್ನು ಪರಿಶೀಲಿಸಿ ಅಥವಾ ರಾಜ್ಯ ಕೃಷಿ ಇಲಾಖೆ, KVK ಅಥವಾ ಸ್ಥಳೀಯ ಕೃಷಿ ಕಚೇರಿಯ ಸೂಚನೆಗಳನ್ನು ನೋಡಿ."))
        key = setting("GEMINI_API_KEY")
        if not key:
            render_gemini_missing_caption()
        else:
            alert_col1, alert_col2 = st.columns(2)
            with alert_col1:
                alert_region = st.text_input(tx("District / Region", "ಜಿಲ್ಲೆ / ಪ್ರದೇಶ"), value="Karnataka", key="alert_region")
            with alert_col2:
                alert_crop = st.selectbox(
                    tx("Crop", "ಬೆಳೆ"),
                    ["All", *CROPS.keys()],
                    format_func=lambda k: tx("All supported crops", "ಎಲ್ಲಾ ಬೆಂಬಲಿತ ಬೆಳೆಗಳು") if k == "All" else crop_name(k),
                    key="alert_crop",
                )
            if st.button(tx("🛰️ Check live regional alerts", "🛰️ ಪ್ರಾದೇಶಿಕ ಎಚ್ಚರಿಕೆಗಳನ್ನು ಪರಿಶೀಲಿಸಿ"), key="check_alerts"):
                if check_gemini_rate_limit():
                    try:
                        crop_label = "Rice, Maize, Tomato, Arecanut, Ragi" if alert_crop == "All" else CROPS[alert_crop]["name"]
                        with st.spinner(tx("Searching regional crop & weather advisories…", "ಪ್ರಾದೇಶಿಕ ಬೆಳೆ ಮತ್ತು ಹವಾಮಾನ ಸಲಹೆಗಳನ್ನು ಹುಡುಕಲಾಗುತ್ತಿದೆ…")):
                            st.session_state.learn_live_alerts = gemini_features.ask_field_advisor(
                                key,
                                f"Find recent seasonal weather, pest, or disease advisories for {crop_label} farmers in {alert_region or 'Karnataka'}. Keep it concise and actionable.",
                                language=st.session_state.get("language", "English"),
                                location=alert_region,
                                crop=crop_label,
                                model_name=setting("GEMINI_MODEL", gemini_features.FAST_MODEL),
                                use_search=True,
                            )
                    except Exception as exc:
                        st.error(f"{tx('Live alert search is currently unavailable.', 'ನೇರ ಎಚ್ಚರಿಕೆ ಹುಡುಕಾಟ ಸದ್ಯಕ್ಕೆ ಲಭ್ಯವಿಲ್ಲ.')} ({gemini_features.format_user_error(exc)})")
            alerts_res = st.session_state.get("learn_live_alerts")
            if alerts_res:
                st.info(alerts_res["text"])
                render_citations(alerts_res.get("citations"), alerts_res.get("search_queries"))
    with st.expander(tx("Location and nearby services", "ಸ್ಥಳ ಮತ್ತು ಹತ್ತಿರದ ಸೇವೆಗಳು")):
        location = st.text_input(tx("Village / taluk / PIN code", "ಗ್ರಾಮ / ತಾಲೂಕು / ಪಿನ್ ಕೋಡ್"), key="manual_location")
        if location:
            st.link_button(tx("Open this location in Google Maps", "ಈ ಸ್ಥಳವನ್ನು Google Maps‌ನಲ್ಲಿ ತೆರೆಯಿರಿ"), f"https://maps.google.com/?q={location}")
        else:
            st.link_button(tx("Open Google Maps", "Google Maps ತೆರೆಯಿರಿ"), "https://maps.google.com")
    st.subheader(tx("Help and contact", "ಸಹಾಯ ಮತ್ತು ಸಂಪರ್ಕ"))
    st.write(tx("For urgent crop issues, contact your nearest Krishi Vigyan Kendra (KVK), agriculture department, or university extension service.", "ತುರ್ತು ಬೆಳೆ ಸಮಸ್ಯೆಗೆ ಹತ್ತಿರದ ಕೃಷಿ ವಿಜ್ಞಾನ ಕೇಂದ್ರ (KVK), ಕೃಷಿ ಇಲಾಖೆ ಅಥವಾ ವಿಶ್ವವಿದ್ಯಾಲಯದ ಕೃಷಿ ವಿಸ್ತರಣಾ ಸೇವೆಯನ್ನು ಸಂಪರ್ಕಿಸಿ."))


def page_advisor():
    st.title(tx("AgriAI Field Advisor", "AgriAI ಕೃಷಿ ಸಲಹೆಗಾರ"))
    st.caption(tx(
        "Ask questions by text or voice in English or ಕನ್ನಡ—backed by stateful memory and live Google Search grounding.",
        "English ಅಥವಾ ಕನ್ನಡದಲ್ಲಿ ಪಠ್ಯ ಅಥವಾ ಧ್ವನಿಯ ಮೂಲಕ ಪ್ರಶ್ನೆ ಕೇಳಿ—ನೇರ Google Search ಆಧಾರಿತ ಮಾರ್ಗದರ್ಶನ.",
    ))
    key = setting("GEMINI_API_KEY")
    if not key:
        render_gemini_missing_caption()
        return

    c1, c2, c3 = st.columns([1.2, 1.2, 0.8])
    with c1:
        advisor_crop = st.selectbox(
            tx("Crop focus", "ಬೆಳೆ ಆಯ್ಕೆ"),
            ["All", *CROPS.keys()],
            format_func=lambda k: tx("All crops", "ಎಲ್ಲಾ ಬೆಳೆಗಳು") if k == "All" else f"{CROPS[k]['icon']} {crop_name(k)}",
            key="advisor_crop",
        )
    with c2:
        advisor_location = st.text_input(
            tx("District / Taluk / Market", "ಜಿಲ್ಲೆ / ತಾಲೂಕು / ಮಾರುಕಟ್ಟೆ"),
            placeholder="e.g., Shivamogga, Hubballi, Mysuru",
            key="advisor_location",
        )
    with c3:
        st.write("")
        if st.button(tx("🔄 New chat", "🔄 ಹೊಸ ಚಾಟ್"), key="advisor_reset"):
            st.session_state.advisor_messages = []
            st.session_state.advisor_interaction_id = None
            st.session_state.advisor_latest_audio = None
            st.session_state.advisor_voice_draft = ""
            st.rerun()

    force_search = st.checkbox(
        tx("Always search live web (auto-enabled for prices & weather)", "ಪ್ರತಿ ಪ್ರಶ್ನೆಗೆ Google Search ಬಳಸಿ (ದರ ಮತ್ತು ಹವಾಮಾನಕ್ಕೆ ಸ್ವಯಂಚಾಲಿತ)"),
        value=False,
        key="advisor_force_search",
    )

    starters = [
        tx("Today's mandi rates in Karnataka", "ಕರ್ನಾಟಕದ ಇಂದಿನ ಮಾರುಕಟ್ಟೆ ದರ"),
        tx("Arecanut Koleroga monsoon precautions", "ಅಡಿಕೆ ಕೊಳೆರೋಗ ಮುಂಜಾಗ್ರತಾ ಕ್ರಮಗಳು"),
        tx("Tomato leaf curl early checks", "ಟೊಮೇಟೊ ಎಲೆ ಮುದುಡುವಿಕೆ ಪ್ರಾಥಮಿಕ ತಪಾಸಣೆ"),
        tx("Rice nursery water & weed tips", "ಭತ್ತದ ಸಸಿಮಡಿ ನೀರು ಮತ್ತು ಕಳೆ ಸಲಹೆ"),
    ]
    starter_cols = st.columns(len(starters))
    chosen_prompt = None
    for idx, (col, prompt_text) in enumerate(zip(starter_cols, starters)):
        with col:
            if st.button(prompt_text, key=f"advisor_starter_{idx}"):
                chosen_prompt = prompt_text

    with st.expander(tx("🎙️ Ask by voice (English / ಕನ್ನಡ)", "🎙️ ಧ್ವನಿಯ ಮೂಲಕ ಕೇಳಿ (English / ಕನ್ನಡ)"), expanded=False):
        render_voice_capture("advisor_voice", key, "advisor_voice_draft")
        if st.session_state.get("advisor_voice_draft"):
            edited_voice = st.text_area(
                tx("Transcribed question", "ಪಠ್ಯವಾದ ಪ್ರಶ್ನೆ"),
                value=st.session_state["advisor_voice_draft"],
                key="advisor_voice_editor",
                height=70,
            )
            if st.button(tx("Send voice question", "ಧ್ವನಿ ಪ್ರಶ್ನೆ ಕಳುಹಿಸಿ"), type="primary", key="advisor_send_voice"):
                chosen_prompt = edited_voice
                st.session_state.advisor_voice_draft = ""

    for msg in st.session_state.get("advisor_messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_citations(msg.get("citations"), msg.get("search_queries"))

    typed_prompt = st.chat_input(tx("Ask about crops, weather, pests, or mandi prices…", "ಬೆಳೆ, ಹವಾಮಾನ, ಕೀಟ ಅಥವಾ ಮಾರುಕಟ್ಟೆ ದರದ ಬಗ್ಗೆ ಕೇಳಿ…"))
    active_prompt = chosen_prompt or typed_prompt

    if active_prompt and check_gemini_rate_limit():
        with st.chat_message("user"):
            st.markdown(active_prompt)
        try:
            crop_label = "All" if advisor_crop == "All" else CROPS[advisor_crop]["name"]
            stream_meta = {}
            with st.chat_message("assistant"):
                streamed_text = st.write_stream(
                    gemini_features.stream_field_advisor(
                        key,
                        active_prompt,
                        language=st.session_state.get("language", "English"),
                        location=advisor_location,
                        crop=crop_label,
                        previous_interaction_id=st.session_state.get("advisor_interaction_id"),
                        model_name=setting("GEMINI_MODEL", gemini_features.FAST_MODEL),
                        use_search=True if force_search else None,
                        meta_out=stream_meta,
                    )
                )
                final_text = (stream_meta.get("text") or (streamed_text if isinstance(streamed_text, str) else "")).strip()
                render_citations(stream_meta.get("citations"), stream_meta.get("search_queries"))

            if not final_text:
                raise ValueError("Empty streamed advisor response.")

            st.session_state.advisor_interaction_id = stream_meta.get("interaction_id")
            st.session_state.advisor_latest_audio = None
            st.session_state.advisor_messages.append({"role": "user", "content": active_prompt})
            st.session_state.advisor_messages.append({
                "role": "assistant",
                "content": final_text,
                "citations": stream_meta.get("citations", []),
                "search_queries": stream_meta.get("search_queries", []),
            })
        except Exception as exc:
            st.error(f"{tx('The Field Advisor is unavailable right now.', 'ಕೃಷಿ ಸಲಹೆಗಾರ ಸದ್ಯಕ್ಕೆ ಲಭ್ಯವಿಲ್ಲ.')} ({gemini_features.format_user_error(exc)})")

    messages = st.session_state.get("advisor_messages", [])
    if messages and messages[-1]["role"] == "assistant":
        render_tts_player(
            messages[-1]["content"],
            tx("🔊 Listen to latest reply", "🔊 ಕೊನೆಯ ಉತ್ತರವನ್ನು ಕೇಳಿ"),
            "advisor_latest_audio",
            key,
        )


def page_settings(user):
    st.title(tx("Settings", "ಸೆಟ್ಟಿಂಗ್‌ಗಳು"))
    st.caption(tx("Manage your language, profile, and account security.", "ನಿಮ್ಮ ಭಾಷೆ, ಪ್ರೊಫೈಲ್ ಮತ್ತು ಖಾತೆ ಭದ್ರತೆಯನ್ನು ನಿರ್ವಹಿಸಿ."))

    st.subheader(tx("Language", "ಭಾಷೆ"))
    st.selectbox(tx("Choose your app language", "ಆ್ಯಪ್ ಭಾಷೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ"), ["English", "ಕನ್ನಡ"], key="language")
    st.caption(tx("This setting changes the labels and guidance shown in the app.", "ಈ ಸೆಟ್ಟಿಂಗ್ ಆ್ಯಪ್‌ನಲ್ಲಿನ ಹೆಸರುಗಳು ಮತ್ತು ಮಾರ್ಗದರ್ಶನದ ಭಾಷೆಯನ್ನು ಬದಲಾಯಿಸುತ್ತದೆ."))

    storage_label = "PostgreSQL (persistent)" if core.is_postgres() else "SQLite (local file)"
    st.caption(f"{tx('Storage backend', 'ಡೇಟಾ ಸಂಗ್ರಹ')}: `{storage_label}`")

    gemini_key = setting("GEMINI_API_KEY")
    if gemini_key:
        if st.button(tx("🔌 Test Gemini API connection", "🔌 Gemini API ಸಂಪರ್ಕ ಪರೀಕ್ಷಿಸಿ"), key="test_gemini_btn"):
            try:
                res = gemini_features.check_gemini_connection(gemini_key)
                model_used = res.get("model", "Gemini")
                reply_txt = res.get("reply", "OK")
                st.success(tx(f"Gemini API connected ({model_used} -> {reply_txt}).", f"Gemini API ಸಂಪರ್ಕಗೊಂಡಿದೆ ({model_used} -> {reply_txt})."))
            except Exception as exc:
                st.error(gemini_features.format_user_error(exc))
    else:
        render_gemini_missing_caption()

    if user.get("is_demo"):
        st.info(tx("You are viewing Demo mode. Create a free account to save scan history and profile settings.", "ನೀವು ಡೆಮೊ ಮೋಡ್‌ನಲ್ಲಿದ್ದೀರಿ. ಪರಿಶೀಲನೆ ಇತಿಹಾಸ ಮತ್ತು ಪ್ರೊಫೈಲ್ ಉಳಿಸಲು ಉಚಿತ ಖಾತೆ ತೆರೆಯಿರಿ."))
        return

    st.subheader(tx("Profile", "ಪ್ರೊಫೈಲ್"))
    if st.session_state.pop("profile_saved", False):
        st.success(tx("Profile updated.", "ಪ್ರೊಫೈಲ್ ನವೀಕರಿಸಲಾಗಿದೆ."))
    with st.form("profile_form"):
        name = st.text_input(tx("Full name", "ಪೂರ್ಣ ಹೆಸರು"), value=user["name"], max_chars=80)
        st.text_input(tx("Email address", "ಇಮೇಲ್ ವಿಳಾಸ"), value=user["email"], disabled=True)
        save = st.form_submit_button(tx("Save profile", "ಪ್ರೊಫೈಲ್ ಉಳಿಸಿ"), type="primary")
    if save:
        name = name.strip()
        if len(name) < 2:
            st.error(tx("Enter a name with at least 2 characters.", "ಕನಿಷ್ಠ 2 ಅಕ್ಷರಗಳಿರುವ ಹೆಸರನ್ನು ನಮೂದಿಸಿ."))
        else:
            core.update_user_name(user["id"], name)
            st.session_state.profile_saved = True
            st.rerun()

    st.subheader(tx("Change password", "ಪಾಸ್‌ವರ್ಡ್ ಬದಲಾಯಿಸಿ"))
    with st.form("password_form", clear_on_submit=True):
        current_pw = st.text_input(tx("Current password", "ಪ್ರಸ್ತುತ ಪಾಸ್‌ವರ್ಡ್"), type="password", max_chars=128)
        new_pw = st.text_input(tx("New password", "ಹೊಸ ಪಾಸ್‌ವರ್ಡ್"), type="password", max_chars=128)
        confirm_pw = st.text_input(tx("Confirm new password", "ಹೊಸ ಪಾಸ್‌ವರ್ಡ್ ದೃಢಪಡಿಸಿ"), type="password", max_chars=128)
        change_pw = st.form_submit_button(tx("Update password", "ಪಾಸ್‌ವರ್ಡ್ ನವೀಕರಿಸಿ"))
    if change_pw:
        if new_pw != confirm_pw:
            st.error(tx("New passwords do not match.", "ಹೊಸ ಪಾಸ್‌ವರ್ಡ್‌ಗಳು ಹೊಂದಾಣಿಕೆಯಾಗುತ್ತಿಲ್ಲ."))
        elif len(new_pw) < 8 or not re.search(r"[A-Za-z]", new_pw) or not re.search(r"\d", new_pw):
            st.error(tx("Use at least 8 characters, including a letter and a number.", "ಕನಿಷ್ಠ 8 ಅಕ್ಷರಗಳು, ಒಂದು ಅಕ್ಷರ ಮತ್ತು ಒಂದು ಸಂಖ್ಯೆಯನ್ನು ಬಳಸಿ."))
        elif not core.update_user_password(user["id"], current_pw, new_pw):
            st.error(tx("Current password is incorrect.", "ಪ್ರಸ್ತುತ ಪಾಸ್‌ವರ್ಡ್ ತಪ್ಪಾಗಿದೆ."))
        else:
            st.success(tx("Password updated.", "ಪಾಸ್‌ವರ್ಡ್ ನವೀಕರಿಸಲಾಗಿದೆ."))


def main():
    apply_design_system()
    if "user" not in st.session_state:
        st.session_state.user = None
    if "recent_scans" not in st.session_state:
        st.session_state.recent_scans = []
    if "last_scan" not in st.session_state:
        st.session_state.last_scan = None
    if "language" not in st.session_state:
        st.session_state.language = "English"
    if "advisor_messages" not in st.session_state:
        st.session_state.advisor_messages = []
    if "advisor_interaction_id" not in st.session_state:
        st.session_state.advisor_interaction_id = None

    user = st.session_state.user
    if user and not user.get("is_demo"):
        refreshed = get_user_by_id(user["id"])
        if not refreshed:
            st.session_state.user = None
            user = None
        else:
            refreshed["is_demo"] = False
            st.session_state.user = refreshed
            user = refreshed
    if not user:
        show_auth()
        return

    with st.sidebar:
        st.title("🌱 AgriAI")
        st.caption(f"{tx('Signed in as', 'ಲಾಗಿನ್ ಆಗಿರುವವರು')}: {user['name']}")
        page_names = {
            "Home": tx("Home", "ಮುಖಪುಟ"),
            "Scan": tx("Scan", "ಬೆಳೆ ಪರಿಶೀಲನೆ"),
            "Field Advisor": tx("Field Advisor", "ಕೃಷಿ ಸಲಹೆಗಾರ"),
            "Crops": tx("Crops", "ಬೆಳೆಗಳು"),
            "Market": tx("Market", "ಮಾರುಕಟ್ಟೆ ದರ"),
            "Tools": tx("Tools", "ಕೃಷಿ ಸಾಧನಗಳು"),
            "Learn & support": tx("Learn & support", "ಕಲಿಕೆ ಮತ್ತು ಸಹಾಯ"),
            "Settings": tx("Settings", "ಸೆಟ್ಟಿಂಗ್‌ಗಳು"),
        }
        page = st.radio(tx("Go to", "ಪುಟಕ್ಕೆ ಹೋಗಿ"), list(page_names.keys()), format_func=page_names.get, label_visibility="collapsed", key="page_navigation")
        if st.button(tx("Log out", "ಲಾಗ್ ಔಟ್")):
            st.session_state.user = None
            st.session_state.last_scan = None
            st.session_state.scan_triage = None
            st.session_state.scan_diagnosis = None
            st.session_state.scan_audio_bytes = None
            st.session_state.scan_field_notes = ""
            st.session_state.advisor_messages = []
            st.session_state.advisor_interaction_id = None
            st.session_state.advisor_latest_audio = None
            st.session_state.market_live_brief = None
            st.session_state.learn_live_alerts = None
            st.rerun()

    if page == "Home":
        page_home(user)
    elif page == "Scan":
        page_scan(user)
    elif page == "Field Advisor":
        page_advisor()
    elif page == "Crops":
        page_crops()
    elif page == "Market":
        page_market(user)
    elif page == "Tools":
        page_tools()
    elif page == "Learn & support":
        page_learn()
    else:
        page_settings(user)


main()
