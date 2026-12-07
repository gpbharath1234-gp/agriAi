"""Streamlit entry point for AgriAI.

The existing Flask app remains available for the current Render deployment.
This app reuses its model, image checks, labels, and SQLite schema while
providing Streamlit pages for sign-in, scans, rates, crop guides, and tools.
"""

import base64
import io
import json
import os
import re
import sqlite3
import time
from datetime import date

import numpy as np
import streamlit as st
from PIL import Image
from werkzeug.security import check_password_hash, generate_password_hash


st.set_page_config(page_title="AgriAI · Smart Agriculture", page_icon="🌱", layout="wide")


def setting(name, default=""):
    try:
        value = st.secrets.get(name)
        if value is not None:
            return str(value)
    except Exception:
        pass
    return os.environ.get(name, default)


# Streamlit Community Cloud provides secrets through st.secrets. Set any
# database path before loading the shared backend module.
db_override = setting("CROPGUARD_DB")
if db_override:
    os.environ["CROPGUARD_DB"] = db_override
# The Flask app is imported for its shared model and inference helpers only.
os.environ["PRODUCTION"] = "0"


@st.cache_resource
def load_shared_backend():
    import app as shared_backend
    return shared_backend


backend = load_shared_backend()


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


def get_user_by_id(user_id):
    conn = backend.get_db()
    try:
        row = conn.execute("SELECT id, email, name FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def set_signed_in_user(row):
    st.session_state.user = {"id": row["id"], "email": row["email"], "name": row["name"]}
    st.session_state.recent_scans = []
    st.session_state.last_scan = None


def is_admin(user):
    admin_email = setting("ADMIN_EMAIL").strip().lower()
    return bool(admin_email and user and user["email"].lower() == admin_email)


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
}


def crop_name(key):
    return CROP_NAMES_KN.get(key, CROPS[key]["name"]) if st.session_state.get("language") == "ಕನ್ನಡ" else CROPS[key]["name"]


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
    if error.startswith("The crop could not be identified clearly."):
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
    [data-testid="stHeader"]{background:rgba(245,242,235,.9)}.block-container{max-width:1220px;padding-top:1.4rem;padding-bottom:4rem}
    h1,h2,h3,h4{color:var(--forest);font-family:Lora,Georgia,serif!important;letter-spacing:-.025em}
    p,label,span,li,input,textarea,button{font-family:'DM Sans',Arial,sans-serif}
    [data-testid="stSidebar"]{background:var(--forest)}[data-testid="stSidebar"] *{color:#f5f3eb}
    [data-testid="stSidebar"] h1{font-size:1.8rem;color:#fffefa!important}
    [data-testid="stSidebar"] [data-baseweb="select"] > div{background:#fffefa!important}
    [data-testid="stSidebar"] [data-baseweb="select"] *{color:var(--forest)!important}
    [data-testid="stSidebar"] button{background:#fffefa!important;color:var(--forest)!important;border-color:#fffefa!important}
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
    st.markdown("""
    <nav class="terra-nav"><div class="terra-brand">AgriAI<span style="color:#8b9a58">.</span></div>
    <div class="terra-nav-links"><a href="#our-story">Our story</a><a href="#our-approach">Our approach</a><a href="#supported-crops">What we grow</a><a href="#field-notes">Field notes</a></div>
    <a class="terra-pill" href="#auth">Sign in · ಕನ್ನಡ</a></nav>
    <section class="terra-hero"><div class="terra-hero-copy"><div class="terra-eyebrow">Smart agriculture · English + ಕನ್ನಡ</div>
    <h1>Good food.<br>Better earth.</h1><p>Practical crop guidance for the people who grow our food. Check a crop photo, learn what to look for, and plan your next step.</p>
    <a class="terra-cta" href="#auth">Explore AgriAI ↘</a></div></section>
    <section class="terra-intro" id="our-story"><div class="terra-eyebrow" style="color:#75816d">Rooted in the field</div>
    <h2>A healthier harvest starts with better information.</h2><p>AgriAI brings crop photo screening, growing guides, market-rate notes, and everyday farm tools together in one simple place. Built to support good decisions, one field at a time.</p></section>
    """, unsafe_allow_html=True)
    st.markdown('<div id="auth"></div>', unsafe_allow_html=True)


def show_auth():
    render_landing()
    left, center, right = st.columns([1, 1.25, 1])
    with center:
        st.subheader("Your AgriAI field desk")
        st.caption("Sign in or create your free project account.")
        mode = st.radio("Choose an option", ["Sign in", "Create account"], horizontal=True, label_visibility="collapsed")
        if mode == "Sign in":
            with st.form("login_form", clear_on_submit=False):
                email = st.text_input("Email", max_chars=120).strip().lower()
                password = st.text_input("Password", type="password", max_chars=128)
                submitted = st.form_submit_button("Sign in", type="primary")
            if submitted:
                now = time.time()
                attempts = [t for t in LOGIN_FAILURES.get(email, []) if now - t < RATE_LIMIT_SECONDS]
                if len(attempts) >= MAX_LOGIN_FAILURES:
                    st.error("Too many attempts. Please wait 15 minutes and try again.")
                else:
                    conn = backend.get_db()
                    try:
                        row = conn.execute("SELECT id, email, name, pw_hash FROM users WHERE email = ?", (email,)).fetchone()
                    finally:
                        conn.close()
                    stored_hash = row["pw_hash"] if row else backend.DUMMY_HASH
                    valid = bool(check_password_hash(stored_hash, password) and row)
                    if valid:
                        LOGIN_FAILURES.pop(email, None)
                        set_signed_in_user(row)
                        st.rerun()
                    else:
                        attempts.append(now)
                        LOGIN_FAILURES[email] = attempts
                        st.error("Email or password is incorrect.")
        else:
            with st.form("register_form", clear_on_submit=True):
                name = st.text_input("Full name", max_chars=80).strip()
                email = st.text_input("Email", max_chars=120).strip().lower()
                password = st.text_input("Password", type="password", max_chars=128)
                submitted = st.form_submit_button("Create account", type="primary")
            if submitted:
                if not name:
                    st.error("Enter your name.")
                elif not backend.EMAIL_RE.fullmatch(email):
                    st.error("Enter a valid email address.")
                elif len(password) < 8 or not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
                    st.error("Use at least 8 characters, including a letter and a number.")
                else:
                    conn = backend.get_db()
                    try:
                        cursor = conn.execute(
                            "INSERT INTO users (email, name, pw_hash) VALUES (?, ?, ?)",
                            (email, name, generate_password_hash(password)),
                        )
                        conn.commit()
                        user = {"id": cursor.lastrowid, "email": email, "name": name}
                    except sqlite3.IntegrityError:
                        user = None
                    finally:
                        conn.close()
                    if user:
                        set_signed_in_user(user)
                        st.success("Your account is ready.")
                        st.rerun()
                    else:
                        st.error("An account with that email already exists. Sign in instead.")
    st.markdown("""
    <section class="terra-section terra-practices" id="our-approach"><div class="terra-eyebrow" style="color:#75816d">How AgriAI helps</div>
    <h2>Useful guidance, grounded in the growing season.</h2><div class="terra-grid3">
    <article class="terra-card"><h3>📷 Check a crop photo</h3><p>Screen supported crop images for familiar patterns and see possible signs in plain language.</p></article>
    <article class="terra-card"><h3>🌱 Learn what to look for</h3><p>Explore crop notes, practical growing tips, and bilingual guidance for your next field check.</p></article>
    <article class="terra-card"><h3>📈 Plan with useful tools</h3><p>View dated indicative rates and calculate basic input quantities and land-area conversions.</p></article></div></section>
    <section class="terra-farm"><div class="terra-farm-image" role="img" aria-label="Farmer caring for crops"></div><div class="terra-farm-copy">
    <div class="terra-eyebrow" style="color:#d7e8ad">A field-first approach</div><h2>Technology should make field knowledge easier to use.</h2>
    <p>AgriAI is a helpful starting point: take a clear photo, review the signs, and decide what to check next. A local agriculture expert can help confirm the cause.</p></div></section>
    <section class="terra-section" id="supported-crops"><div class="terra-eyebrow" style="color:#75816d">In season, in the field</div><h2>Five supported crops. One place to start.</h2>
    <div class="terra-crops"><div class="terra-crop"><b>🌾 Rice</b><span>Kharif · clay soil</span></div><div class="terra-crop"><b>🌽 Maize</b><span>Kharif and rabi</span></div><div class="terra-crop"><b>🍅 Tomato</b><span>Rabi and summer</span></div><div class="terra-crop"><b>🌴 Arecanut</b><span>Year-round</span></div><div class="terra-crop"><b>🌿 Ragi</b><span>Kharif · hardy crop</span></div></div></section>
    <section class="terra-section" id="field-notes"><div class="terra-eyebrow" style="color:#75816d">Field notes</div><h2>Look closely. Learn as you grow.</h2><div class="terra-notes">
    <article class="terra-note"><img src="/app/static/images/terra-hands-soil.jpg" alt="Hands caring for living soil"><div class="terra-note-copy"><small>Soil &amp; care</small><h3>Start with the ground beneath the crop.</h3><p>Use soil testing and local recommendations to guide nutrient decisions.</p></div></article>
    <article class="terra-note"><img src="/app/static/images/terra-seasonal-harvest.jpg" alt="Seasonal harvest"><div class="terra-note-copy"><small>Seasonal growing</small><h3>Keep a steady eye on the season.</h3><p>Track crop stage, water, and local conditions as you plan field work.</p></div></article>
    <article class="terra-note"><img src="/app/static/images/terra-soil-life.jpg" alt="Healthy soil and green crops"><div class="terra-note-copy"><small>Plant health</small><h3>Notice changes before they spread.</h3><p>Photograph symptoms clearly and compare several plants over time.</p></div></article></div></section>
    <section class="terra-cta-panel"><div class="terra-eyebrow">Your next field check</div><h2>Make your next growing decision with more confidence.</h2><p>Open your field desk for crop scans, growing guides, indicative rates, and farm calculators.</p><a class="terra-cta" href="#auth" style="background:#233b2b;color:white">Get started ↗</a></section>
    <footer class="terra-footer"><div><div class="terra-brand">AgriAI.</div><small>Practical crop guidance · English + ಕನ್ನಡ</small></div><div>Rooted in the field. Growing together.</div></footer>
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


def run_scan(photo_bytes, selected_crop=None):
    if len(photo_bytes) > 5 * 1024 * 1024:
        return {"error": "Choose an image smaller than 5 MB."}
    try:
        Image.open(io.BytesIO(photo_bytes)).verify()
        image = Image.open(io.BytesIO(photo_bytes)).convert("RGB")
    except Exception:
        return {"error": "That file is not a valid image."}

    x = np.expand_dims(np.asarray(image.resize((backend.IMG, backend.IMG)), dtype=np.float32), 0)
    try:
        probs = np.asarray(backend.model(x, training=False)[0], dtype=np.float64)
    except Exception:
        return {"error": "The server could not analyze this photo. Please try again later."}
    if probs.ndim != 1 or len(probs) != len(backend.labels) or not np.all(np.isfinite(probs)):
        return {"error": "The model output does not match the configured disease labels."}

    crop_scores = {
        key: float(sum(probs[i] for i, label in enumerate(backend.labels) if label.startswith(key + "_")))
        for key in backend.CROP_NAMES
    }
    detected_crop = max(crop_scores, key=crop_scores.get)
    crop_confidence = crop_scores[detected_crop]
    if crop_confidence < 0.35:
        return {"error": "The supported crop could not be identified clearly. Try a close, well-lit photo of a rice, maize, tomato, arecanut, or ragi leaf."}
    if selected_crop and selected_crop != "auto" and detected_crop != selected_crop:
        return {"error": f"The photo looks more like {CROPS[detected_crop]['name']} than {CROPS[selected_crop]['name']}. Check the crop selection and try again."}

    crop_indices = [i for i, label in enumerate(backend.labels) if label.startswith(detected_crop + "_")]
    best = sorted(crop_indices, key=lambda i: probs[i], reverse=True)[:3]
    if not best:
        return {"error": "No disease labels are configured for this crop."}
    return {
        "crop": detected_crop,
        "crop_confidence": crop_confidence,
        "results": [{"label": backend.labels[i], "confidence": float(probs[i])} for i in best],
        "photo": photo_bytes,
        "date": date.today().isoformat(),
    }


def render_scan_result(result):
    crop = CROPS[result["crop"]]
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
    explain_label = tx("✨ Explain this scan", "✨ ಈ ಪರಿಶೀಲನೆಯನ್ನು ವಿವರಿಸಿ")
    if not key:
        st.button(explain_label, key="explain_scan_disabled", disabled=True)
        st.caption(tx("To enable explanations locally, add GEMINI_API_KEY to .streamlit/secrets.toml. A key saved in Render is not available to this local app.", "ಸ್ಥಳೀಯವಾಗಿ ವಿವರಣೆ ಪಡೆಯಲು .streamlit/secrets.toml ಫೈಲ್‌ನಲ್ಲಿ GEMINI_API_KEY ಸೇರಿಸಿ. Render‌ನಲ್ಲಿ ಉಳಿಸಿದ ಕೀ ಈ ಸ್ಥಳೀಯ ಆ್ಯಪ್‌ಗೆ ಸಿಗುವುದಿಲ್ಲ."))
    elif st.button(explain_label, key="explain_scan"):
        now = time.time()
        recent = [t for t in st.session_state.get("explain_times", []) if now - t < RATE_LIMIT_SECONDS]
        if len(recent) >= 8:
            st.warning(tx("You have requested several explanations. Please wait 15 minutes and try again.", "ನೀವು ಹಲವು ವಿವರಣೆಗಳನ್ನು ಕೇಳಿದ್ದೀರಿ. 15 ನಿಮಿಷ ಕಾಯ್ದು ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ."))
        else:
            try:
                image = Image.open(io.BytesIO(result["photo"])).convert("RGB")
                image.thumbnail((768, 768))
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=82, optimize=True)
                language = "Kannada" if st.session_state.get("language") == "ಕನ್ನಡ" else "English"
                prompt = (
                    "You are AgriAI, a careful agricultural education assistant. Look at the attached crop photo and explain this screening result "
                    f"in {language}, using short, simple sentences. Crop: {crop['name']}. Model result: {label}. "
                    f"Model confidence: {round(confidence * 100)}%. Briefly say whether visible signs seem consistent. "
                    "Treat this as screening, not a confirmed diagnosis. Give a brief plain-language meaning, two safe non-chemical checks or care steps, "
                    "and when to consult a local agricultural officer. Do not name pesticides or fungicides, give chemical doses, or invent weather, location, or causes. Keep under 70 words."
                )
                client = backend.genai.Client(api_key=key)
                response = client.interactions.create(
                    model=setting("GEMINI_MODEL", "gemini-3.8-flash"),
                    input=[
                        {"type": "text", "text": prompt},
                        {"type": "image", "data": base64.b64encode(buffer.getvalue()).decode("ascii"), "mime_type": "image/jpeg"},
                    ],
                    generation_config={"thinking_level": "low"},
                )
                explanation = (response.output_text or "").strip()
                if explanation:
                    recent.append(now)
                    st.session_state.explain_times = recent
                    st.session_state.scan_explanation = explanation
                else:
                    st.error(tx("The AI could not create an explanation. Please try again.", "AI ವಿವರಣೆಯನ್ನು ರಚಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ."))
            except Exception:
                st.error(tx("The AI explanation service is unavailable. Please try again later.", "AI ವಿವರಣೆ ಸೇವೆ ಈಗ ಲಭ್ಯವಿಲ್ಲ. ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ."))
    if st.session_state.get("scan_explanation"):
        st.info(st.session_state.scan_explanation)


def page_home(user):
    st.markdown(f"""
    <section class="app-welcome"><div><div class="terra-eyebrow">{tx('Your AgriAI field desk', 'ನಿಮ್ಮ AgriAI ಕೃಷಿ ಸಹಾಯಕ')}</div>
    <h1>{tx('Good day, grower.', 'ಶುಭ ದಿನ, ಕೃಷಿಕರೇ.')}</h1><p>{tx('Check crop photos, explore growing guides, and use practical tools for the work ahead.', 'ಬೆಳೆ ಚಿತ್ರಗಳನ್ನು ಪರಿಶೀಲಿಸಿ, ಬೆಳೆಯ ಮಾರ್ಗದರ್ಶಿಗಳನ್ನು ನೋಡಿ ಮತ್ತು ಕೃಷಿ ಸಾಧನಗಳನ್ನು ಬಳಸಿ.')}</p></div></section>
    """, unsafe_allow_html=True)
    st.caption(f"{tx('Welcome back', 'ಮತ್ತೆ ಸ್ವಾಗತ')}, {user['name']}.")
    st.warning(tx("AI results are screening guidance. Confirm crop problems with a local agriculture expert before treatment.", "AI ಫಲಿತಾಂಶಗಳು ಪ್ರಾಥಮಿಕ ಪರಿಶೀಲನೆ ಮಾತ್ರ. ಚಿಕಿತ್ಸೆಗೂ ಮೊದಲು ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರಿಂದ ದೃಢಪಡಿಸಿಕೊಳ್ಳಿ."))
    cols = st.columns(3)
    cards = [
        ("📷", tx("Scan a crop", "ಬೆಳೆ ಪರಿಶೀಲಿಸಿ"), tx("Upload a clear leaf or stem photo for an AI screening.", "AI ಪರಿಶೀಲನೆಗೆ ಎಲೆ ಅಥವಾ ಕಾಂಡದ ಸ್ಪಷ್ಟ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.")),
        ("🌾", tx("Explore crops", "ಬೆಳೆಗಳ ಮಾಹಿತಿ"), tx("See growing conditions for five supported crops.", "ಬೆಂಬಲಿತ ಐದು ಬೆಳೆಗಳ ಬೆಳವಣಿಗೆ ಮಾಹಿತಿಯನ್ನು ನೋಡಿ.")),
        ("₹", tx("Market rates", "ಮಾರುಕಟ್ಟೆ ದರ"), tx("View shared indicative rates and their date and source.", "ದರಗಳ ದಿನಾಂಕ ಮತ್ತು ಮೂಲದೊಂದಿಗೆ ಸೂಚಕ ಮಾರುಕಟ್ಟೆ ಬೆಲೆಗಳನ್ನು ನೋಡಿ.")),
    ]
    for col, (icon, title, text) in zip(cols, cards):
        with col:
            st.subheader(f"{icon} {title}")
            st.write(text)
    if st.session_state.get("recent_scans"):
        st.subheader(tx("Recent checks", "ಇತ್ತೀಚಿನ ಪರಿಶೀಲನೆಗಳು"))
        for item in st.session_state.recent_scans[:5]:
            st.write(f"{CROPS[item['crop']]['icon']} {crop_name(item['crop'])} · {disease_name(item['label'])} · {item['date']}")


def page_scan():
    st.title(tx("Crop health scan", "ಬೆಳೆ ಆರೋಗ್ಯ ಪರಿಶೀಲನೆ"))
    st.write(tx("Upload a clear crop photo. AgriAI will identify the supported crop automatically.", "ಬೆಳೆಯ ಸ್ಪಷ್ಟ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ. AgriAI ಬೆಂಬಲಿತ ಬೆಳೆಯನ್ನು ಸ್ವಯಂಚಾಲಿತವಾಗಿ ಗುರುತಿಸುತ್ತದೆ."))
    crop_options = ["auto", *CROPS]
    selected = st.selectbox(
        tx("Crop selection (optional)", "ಬೆಳೆ ಆಯ್ಕೆ (ಐಚ್ಛಿಕ)"),
        crop_options,
        format_func=lambda key: tx("🤖 Auto-detect crop", "🤖 ಬೆಳೆಯನ್ನು ಸ್ವಯಂಚಾಲಿತವಾಗಿ ಪತ್ತೆಮಾಡಿ") if key == "auto" else f"{CROPS[key]['icon']} {crop_name(key)}",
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
            with st.spinner(tx("Checking the photo and analyzing the crop…", "ಚಿತ್ರವನ್ನು ಪರಿಶೀಲಿಸಿ ಬೆಳೆಯನ್ನು ವಿಶ್ಲೇಷಿಸಲಾಗುತ್ತಿದೆ…")):
                result = run_scan(photo.getvalue(), selected)
            if "error" in result:
                st.error(scan_error_text(result["error"]))
                st.session_state.last_scan = None
            else:
                st.session_state.last_scan = result
                st.session_state.scan_explanation = ""
                st.session_state.recent_scans.insert(0, {"crop": result["crop"], "label": result["results"][0]["label"], "date": result["date"]})
    result = st.session_state.get("last_scan")
    if result:
        render_scan_result(result)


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
            st.write("**" + tx("Model labels", "ಮಾದರಿಯ ರೋಗ ವರ್ಗಗಳು") + ":** " + ", ".join(disease_name(label) for label in backend.labels if label.startswith(key + "_")))


def get_market_rates():
    conn = backend.get_db()
    try:
        row = conn.execute("SELECT data FROM market_rates WHERE id = 1").fetchone()
    finally:
        conn.close()
    if not row:
        return {"prices": SAMPLE_RATES.copy(), "date": "Sample", "source": "Example rates"}
    try:
        data = json.loads(row["data"])
        return data if isinstance(data, dict) and isinstance(data.get("prices"), dict) else {"prices": SAMPLE_RATES.copy(), "date": "Sample", "source": "Example rates"}
    except (TypeError, ValueError):
        return {"prices": SAMPLE_RATES.copy(), "date": "Sample", "source": "Example rates"}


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
        conn = backend.get_db()
        try:
            conn.execute(
                "INSERT INTO market_rates (id, data) VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET data = excluded.data",
                (json.dumps(data),),
            )
            conn.commit()
        finally:
            conn.close()
        st.success(tx("Shared market rates saved.", "ಹಂಚಿದ ಮಾರುಕಟ್ಟೆ ದರಗಳನ್ನು ಉಳಿಸಲಾಗಿದೆ."))
        st.rerun()
    if st.button(tx("Reset to sample rates", "ಮಾದರಿ ದರಗಳಿಗೆ ಮರುಹೊಂದಿಸಿ")):
        conn = backend.get_db()
        try:
            conn.execute("DELETE FROM market_rates WHERE id = 1")
            conn.commit()
        finally:
            conn.close()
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
        st.write(tx("No live regional alert feed is connected yet. Check notices from your state agriculture department, KVK, or local extension office.", "ಪ್ರಸ್ತುತ ಸ್ಥಳೀಯ ಎಚ್ಚರಿಕೆಗಳ ನೇರ ಮಾಹಿತಿ ಸಂಪರ್ಕಗೊಂಡಿಲ್ಲ. ರಾಜ್ಯ ಕೃಷಿ ಇಲಾಖೆ, KVK ಅಥವಾ ಸ್ಥಳೀಯ ಕೃಷಿ ಕಚೇರಿಯ ಸೂಚನೆಗಳನ್ನು ಪರಿಶೀಲಿಸಿ."))
    with st.expander(tx("Location and nearby services", "ಸ್ಥಳ ಮತ್ತು ಹತ್ತಿರದ ಸೇವೆಗಳು")):
        location = st.text_input(tx("Village / taluk / PIN code", "ಗ್ರಾಮ / ತಾಲೂಕು / ಪಿನ್ ಕೋಡ್"), key="manual_location")
        if location:
            st.link_button(tx("Open this location in Google Maps", "ಈ ಸ್ಥಳವನ್ನು Google Maps‌ನಲ್ಲಿ ತೆರೆಯಿರಿ"), f"https://maps.google.com/?q={location}")
        else:
            st.link_button(tx("Open Google Maps", "Google Maps ತೆರೆಯಿರಿ"), "https://maps.google.com")
    st.subheader(tx("Help and contact", "ಸಹಾಯ ಮತ್ತು ಸಂಪರ್ಕ"))
    st.write(tx("For urgent crop issues, contact your nearest Krishi Vigyan Kendra (KVK), agriculture department, or university extension service.", "ತುರ್ತು ಬೆಳೆ ಸಮಸ್ಯೆಗೆ ಹತ್ತಿರದ ಕೃಷಿ ವಿಜ್ಞಾನ ಕೇಂದ್ರ (KVK), ಕೃಷಿ ಇಲಾಖೆ ಅಥವಾ ವಿಶ್ವವಿದ್ಯಾಲಯದ ಕೃಷಿ ವಿಸ್ತರಣಾ ಸೇವೆಯನ್ನು ಸಂಪರ್ಕಿಸಿ."))
    st.markdown(tx("Project contact", "ಯೋಜನೆಯ ಸಂಪರ್ಕ") + ": [+91 89712 70160](tel:+918971270160)")


def page_settings(user):
    st.title(tx("Settings", "ಸೆಟ್ಟಿಂಗ್‌ಗಳು"))
    st.caption(tx("Manage your language and profile.", "ನಿಮ್ಮ ಭಾಷೆ ಮತ್ತು ಪ್ರೊಫೈಲ್ ವಿವರಗಳನ್ನು ನಿರ್ವಹಿಸಿ."))

    st.subheader(tx("Language", "ಭಾಷೆ"))
    st.selectbox(tx("Choose your app language", "ಆ್ಯಪ್ ಭಾಷೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ"), ["English", "ಕನ್ನಡ"], key="language")
    st.caption(tx("This setting changes the labels and guidance shown in the app.", "ಈ ಸೆಟ್ಟಿಂಗ್ ಆ್ಯಪ್‌ನಲ್ಲಿನ ಹೆಸರುಗಳು ಮತ್ತು ಮಾರ್ಗದರ್ಶನದ ಭಾಷೆಯನ್ನು ಬದಲಾಯಿಸುತ್ತದೆ."))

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
            conn = backend.get_db()
            try:
                conn.execute("UPDATE users SET name = ? WHERE id = ?", (name, user["id"]))
                conn.commit()
            finally:
                conn.close()
            st.session_state.profile_saved = True
            st.rerun()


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

    user = st.session_state.user
    if user:
        refreshed = get_user_by_id(user["id"])
        if not refreshed:
            st.session_state.user = None
            user = None
        else:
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
            st.session_state.scan_explanation = ""
            st.rerun()

    if page == "Home":
        page_home(user)
    elif page == "Scan":
        page_scan()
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
