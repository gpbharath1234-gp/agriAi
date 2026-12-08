"""Flask entry point for AgriAI (Render deployment)."""

from __future__ import annotations

import os
import secrets
import time
from collections import defaultdict
from datetime import date

import numpy as np
from flask import Flask, Response, jsonify, redirect, request, session

import core
import gemini_features

BASE = core.BASE
PRODUCTION = os.environ.get("PRODUCTION") == "1"
IMG = core.IMG
EMAIL_RE = core.EMAIL_RE
WINDOW_SECONDS, MAX_FAILS = 900, 8
CROP_NAMES = core.CROP_NAMES

SECRET = os.environ.get("SECRET_KEY")
if PRODUCTION and not SECRET:
    raise RuntimeError("Set the SECRET_KEY environment variable before running in production.")

app = Flask(__name__)
app.config.update(
    SECRET_KEY=SECRET or secrets.token_hex(32),
    SESSION_COOKIE_NAME="cg_session",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=PRODUCTION,
    PERMANENT_SESSION_LIFETIME=60 * 60 * 8,
    MAX_CONTENT_LENGTH=5 * 1024 * 1024,
)

core.init_db()
model, labels = core.load_crop_model_and_labels()

FAILS = defaultdict(list)
EXPLAIN_CALLS = defaultdict(list)
EXPLAIN_WINDOW_SECONDS, EXPLAIN_MAX_CALLS = 900, 8


def client_ip():
    forwarded = request.headers.get("X-Forwarded-For", "")
    return forwarded.split(",")[0].strip() or request.remote_addr


def locked(ip):
    now = time.time()
    FAILS[ip] = [t for t in FAILS[ip] if now - t < WINDOW_SECONDS]
    return len(FAILS[ip]) >= MAX_FAILS


def current_user():
    uid = session.get("uid")
    if not uid:
        return None
    return core.get_user_by_id(uid)


def can_update_market(user):
    admin_email = os.environ.get("ADMIN_EMAIL", "").strip().lower()
    return bool(user and admin_email and user["email"].lower() == admin_email)


def start_session(uid):
    session.clear()
    session.permanent = True
    session["uid"] = uid


def read_file(name):
    with open(os.path.join(BASE, name), encoding="utf-8") as f:
        return f.read()


LOGOUT_SNIPPET = (
    '<script>(function(){var b=document.createElement("button");b.textContent="Log out";'
    'b.style.cssText="border:0;border-radius:999px;padding:7px 12px;background:rgba(255,255,255,.22);'
    'color:inherit;font-weight:600;cursor:pointer;font-size:.8rem;align-self:flex-start";'
    'b.onclick=function(){fetch("/api/logout",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"})'
    '.then(function(){location.href="/login"})};document.querySelector(".top").appendChild(b)})();</script>'
)


@app.after_request
def security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "same-origin"
    resp.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' blob: data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    )
    if PRODUCTION:
        resp.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return resp


@app.route("/")
def home():
    if not current_user():
        return redirect("/login")
    html = read_file("CropGuard_v4.html").replace("</body>", LOGOUT_SNIPPET + "</body>", 1)
    return Response(html, mimetype="text/html")


@app.route("/login")
def login_page():
    if current_user():
        return redirect("/")
    return Response(read_file("login.html"), mimetype="text/html")


@app.route("/api/register", methods=["POST"])
def register():
    if not request.is_json:
        return jsonify(error="Bad request."), 415
    body = request.get_json(silent=True) or {}
    name = (body.get("name") or "").strip()[:80]
    email = (body.get("email") or "").strip().lower()[:120]
    pw = body.get("password") or ""
    if len(name) < 2:
        return jsonify(error="Please enter your name."), 400
    if not EMAIL_RE.match(email):
        return jsonify(error="Please enter a valid email address."), 400
    if len(pw) < 8 or len(pw) > 128:
        return jsonify(error="Password must be 8 to 128 characters."), 400
    if not (any(c.isalpha() for c in pw) and any(c.isdigit() for c in pw)):
        return jsonify(error="Use at least one letter and one number in your password."), 400

    try:
        user = core.create_user(email, name, pw)
    except core.DuplicateEmailError:
        return jsonify(error="An account with this email already exists. Try signing in."), 409

    start_session(user["id"])
    return jsonify(ok=True, name=name)


@app.route("/api/login", methods=["POST"])
def login():
    if not request.is_json:
        return jsonify(error="Bad request."), 415
    ip = client_ip()
    if locked(ip):
        return jsonify(error="Too many attempts. Please wait 15 minutes and try again."), 429

    body = request.get_json(silent=True) or {}
    email = (body.get("email") or "").strip().lower()[:120]
    pw = body.get("password") or ""

    user = core.authenticate_user(email, pw)
    if not user:
        FAILS[ip].append(time.time())
        return jsonify(error="Email or password is incorrect."), 401

    FAILS.pop(ip, None)
    start_session(user["id"])
    return jsonify(ok=True, name=user["name"])


@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify(ok=True)


@app.route("/api/me")
def me():
    user = current_user()
    return jsonify(user=None if not user else {"name": user["name"], "email": user["email"]})


@app.route("/api/market-rates", methods=["GET", "POST", "DELETE"])
def market_rates():
    user = current_user()
    if not user:
        return jsonify(error="Please sign in."), 401

    if request.method == "GET":
        data = core.get_market_rates_record()
        return jsonify(rates=data, can_update=can_update_market(user))

    if not can_update_market(user):
        return jsonify(error="Only the project owner can update market rates."), 403

    if request.method == "DELETE":
        core.reset_market_rates_record()
        return jsonify(ok=True)

    if not request.is_json:
        return jsonify(error="Bad request."), 415
    body = request.get_json(silent=True) or {}
    prices = body.get("prices")
    allowed_crops = set(CROP_NAMES)
    if not isinstance(prices, dict) or set(prices) != allowed_crops:
        return jsonify(error="Enter a rate for each listed crop."), 400
    try:
        clean_prices = {key: float(value) for key, value in prices.items()}
    except (TypeError, ValueError):
        return jsonify(error="Rates must be valid numbers."), 400
    if any(not np.isfinite(value) or value < 0 or value > 10000000 for value in clean_prices.values()):
        return jsonify(error="Rates must be between 0 and 10,000,000."), 400
    rate_date = body.get("date", "")
    source = body.get("source", "")
    try:
        date.fromisoformat(rate_date)
    except (TypeError, ValueError):
        return jsonify(error="Choose a valid rate date."), 400
    if not isinstance(source, str) or len(source.strip()) > 120:
        return jsonify(error="The source must be 120 characters or fewer."), 400

    data = {"prices": clean_prices, "date": rate_date, "source": source.strip()}
    core.save_market_rates_record(data)
    return jsonify(ok=True, rates=data)


@app.route("/predict", methods=["POST"])
def predict():
    if not current_user():
        return jsonify(error="Please sign in."), 401
    crop_key = request.form.get("crop", "")
    if crop_key not in CROP_NAMES and crop_key != "auto":
        return jsonify(error="Choose one of the supported crops: rice, maize, tomato, arecanut, or ragi."), 400
    file = request.files.get("photo")
    if file is None:
        return jsonify(error="No photo uploaded."), 400
    raw = file.read()
    result = core.run_crop_model(raw, crop_key)
    if "error" in result:
        stage = result.get("stage")
        if stage == "crop_identification":
            return jsonify(error=result["error"], stage=stage), 422
        if stage == "crop_validation":
            return jsonify(
                error=result["error"],
                stage=stage,
                detected_crop=result["detected_crop"],
                crop_confidence=result["crop_confidence"],
            ), 409
        status = 400 if "valid image" in result["error"] or "5 MB" in result["error"] else 500
        return jsonify(error=result["error"]), status

    return jsonify(
        crop_identification={"crop": result["crop"], "confidence": round(result["crop_confidence"], 3)},
        results=[{"label": item["label"], "confidence": round(item["confidence"], 3)} for item in result["results"]],
    )


@app.route("/api/explain", methods=["POST"])
def explain_scan():
    user = current_user()
    if not user:
        return jsonify(error="Please sign in."), 401

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return jsonify(error="AI explanations are not configured yet. Add GEMINI_API_KEY in the app's environment settings."), 503

    now = time.time()
    user_id = user["id"]
    EXPLAIN_CALLS[user_id] = [t for t in EXPLAIN_CALLS[user_id] if now - t < EXPLAIN_WINDOW_SECONDS]
    if len(EXPLAIN_CALLS[user_id]) >= EXPLAIN_MAX_CALLS:
        return jsonify(error="You've requested several explanations. Please wait 15 minutes and try again."), 429

    body = request.form
    crop_key = body.get("crop")
    label = body.get("label")
    try:
        confidence = float(body.get("confidence", ""))
    except (TypeError, ValueError):
        confidence = None
    if crop_key not in CROP_NAMES or not isinstance(label, str) or label not in labels:
        return jsonify(error="The crop or scan result is not recognized."), 400
    if confidence is None or not np.isfinite(confidence) or not 0 <= confidence <= 1:
        return jsonify(error="The scan confidence is invalid."), 400

    photo = request.files.get("photo")
    if photo is None:
        return jsonify(error="Choose a crop photo before requesting an explanation."), 400
    raw = photo.read()

    try:
        report = gemini_features.diagnose_crop_photo(
            api_key,
            raw,
            crop_name=CROP_NAMES[crop_key],
            scan_label=label,
            scan_confidence=confidence,
            model_name=os.environ.get("GEMINI_MODEL", gemini_features.DEFAULT_MODEL),
        )
    except Exception:
        app.logger.exception("AI scan explanation request failed")
        return jsonify(error="The AI explanation service is unavailable. Please try again later."), 502

    EXPLAIN_CALLS[user_id].append(now)
    is_kn = body.get("language") == "kn"
    summary = report.summary_kn if is_kn else report.summary_en
    steps = report.safe_next_steps_kn if is_kn else report.safe_next_steps_en
    explanation = " ".join([summary, *steps]).strip()
    return jsonify(explanation=explanation, report=report.model_dump())


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5001)))
