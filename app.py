import base64, io, os, re, json, time, secrets, sqlite3
from datetime import date
from collections import defaultdict

import numpy as np
from PIL import Image
import tensorflow as tf
from flask import Flask, request, jsonify, session, redirect, Response
from werkzeug.security import generate_password_hash, check_password_hash
from google import genai

BASE = os.path.dirname(os.path.abspath(__file__))
PRODUCTION = os.environ.get("PRODUCTION") == "1"
IMG = 224
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[^@\s]{2,}$")
WINDOW_SECONDS, MAX_FAILS = 900, 8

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

DB_PATH = os.environ.get("CROPGUARD_DB", os.path.join(BASE, "users.db"))

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

conn = get_db()
conn.execute("""CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    pw_hash TEXT NOT NULL,
    created TEXT DEFAULT CURRENT_TIMESTAMP)""")
conn.execute("""CREATE TABLE IF NOT EXISTS market_rates (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    data TEXT NOT NULL)""")
conn.commit()
conn.close()

# Render's free instance has very limited CPU and memory. Keep TensorFlow's
# thread pools small so inference does not compete with Flask's worker threads.
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
model = tf.keras.models.load_model(os.path.join(BASE, "cropguard_full.keras"))
with open(os.path.join(BASE, "cropguard_labels.json")) as f:
    labels = json.load(f)
if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
    raise RuntimeError("cropguard_labels.json must be a non-empty JSON list of class names.")
try:
    output_count = int(model.output_shape[-1])
except Exception:
    output_count = len(labels)
if output_count != len(labels):
    raise RuntimeError(f"Model outputs {output_count} classes but labels file has {len(labels)} entries.")

DUMMY_HASH = generate_password_hash("not-a-real-password")
FAILS = defaultdict(list)
EXPLAIN_CALLS = defaultdict(list)
EXPLAIN_WINDOW_SECONDS, EXPLAIN_MAX_CALLS = 900, 8
CROP_NAMES = {
    "rice": "Rice", "maize": "Maize", "tomato": "Tomato",
    "arecanut": "Arecanut", "ragi": "Ragi",
}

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
    conn = get_db()
    row = conn.execute("SELECT id, email, name FROM users WHERE id = ?", (uid,)).fetchone()
    conn.close()
    return row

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

    conn = get_db()
    try:
        cur = conn.execute("INSERT INTO users (email, name, pw_hash) VALUES (?, ?, ?)",
                           (email, name, generate_password_hash(pw)))
        conn.commit()
        uid = cur.lastrowid
    except sqlite3.IntegrityError:
        return jsonify(error="An account with this email already exists. Try signing in."), 409
    finally:
        conn.close()

    start_session(uid)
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

    conn = get_db()
    row = conn.execute("SELECT id, name, pw_hash FROM users WHERE email = ?", (email,)).fetchone()
    conn.close()

    if row is None:
        check_password_hash(DUMMY_HASH, pw)  # same work as a real check, so timing doesn't reveal accounts
    if row is None or not check_password_hash(row["pw_hash"], pw):
        FAILS[ip].append(time.time())
        return jsonify(error="Email or password is incorrect."), 401

    FAILS.pop(ip, None)
    start_session(row["id"])
    return jsonify(ok=True, name=row["name"])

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
        conn = get_db()
        row = conn.execute("SELECT data FROM market_rates WHERE id = 1").fetchone()
        conn.close()
        data = json.loads(row["data"]) if row else None
        return jsonify(rates=data, can_update=can_update_market(user))

    if not can_update_market(user):
        return jsonify(error="Only the project owner can update market rates."), 403

    conn = get_db()
    if request.method == "DELETE":
        conn.execute("DELETE FROM market_rates WHERE id = 1")
        conn.commit()
        conn.close()
        return jsonify(ok=True)

    if not request.is_json:
        conn.close()
        return jsonify(error="Bad request."), 415
    body = request.get_json(silent=True) or {}
    prices = body.get("prices")
    allowed_crops = {"rice", "maize", "tomato", "arecanut", "ragi"}
    if not isinstance(prices, dict) or set(prices) != allowed_crops:
        conn.close()
        return jsonify(error="Enter a rate for each listed crop."), 400
    try:
        clean_prices = {key: float(value) for key, value in prices.items()}
    except (TypeError, ValueError):
        conn.close()
        return jsonify(error="Rates must be valid numbers."), 400
    if any(not np.isfinite(value) or value < 0 or value > 10000000 for value in clean_prices.values()):
        conn.close()
        return jsonify(error="Rates must be between 0 and 10,000,000."), 400
    rate_date = body.get("date", "")
    source = body.get("source", "")
    try:
        date.fromisoformat(rate_date)
    except (TypeError, ValueError):
        conn.close()
        return jsonify(error="Choose a valid rate date."), 400
    if not isinstance(source, str) or len(source.strip()) > 120:
        conn.close()
        return jsonify(error="The source must be 120 characters or fewer."), 400

    data = {"prices": clean_prices, "date": rate_date, "source": source.strip()}
    conn.execute(
        "INSERT INTO market_rates (id, data) VALUES (1, ?) "
        "ON CONFLICT(id) DO UPDATE SET data = excluded.data",
        (json.dumps(data),),
    )
    conn.commit()
    conn.close()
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
    try:
        Image.open(io.BytesIO(raw)).verify()  # rejects files that are not real images
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return jsonify(error="That file is not a valid image."), 400

    # The disease model's class scores identify the crop automatically.
    img = image.resize((IMG, IMG))
    x = np.expand_dims(np.asarray(img, dtype=np.float32), 0)
    try:
        # Calling the model directly avoids the tf.data adapter overhead of
        # model.predict(), which is costly on small hosted instances.
        probs = np.asarray(model(x, training=False)[0], dtype=np.float64)
    except Exception:
        app.logger.exception("Crop disease prediction failed")
        return jsonify(error="The server could not analyze this photo. Please try again later."), 500
    if probs.ndim != 1 or len(probs) != len(labels) or not np.all(np.isfinite(probs)):
        return jsonify(error="The model output does not match the configured disease labels."), 500
    # Identify a supported crop by aggregating the model's class probabilities
    # by crop prefix, then only return disease classes for that crop.
    crop_scores = {
        key: float(sum(probs[i] for i, label in enumerate(labels) if label.startswith(key + "_")))
        for key in CROP_NAMES
    }
    detected_crop = max(crop_scores, key=crop_scores.get)
    crop_confidence = crop_scores[detected_crop]
    if crop_confidence < 0.35:
        return jsonify(
            error="The supported crop could not be identified clearly. Try a close, well-lit photo of rice, maize, tomato, arecanut, or ragi.",
            stage="crop_identification",
        ), 422
    if crop_key != "auto" and detected_crop != crop_key:
        return jsonify(
            error=f"The photo looks more like {CROP_NAMES[detected_crop]} than {CROP_NAMES[crop_key]}. Check the crop selection and try again.",
            stage="crop_validation",
            detected_crop=detected_crop,
            crop_confidence=round(crop_confidence, 3),
        ), 409
    crop_indices = [i for i, label in enumerate(labels) if label.startswith(detected_crop + "_")]
    top = sorted(crop_indices, key=lambda i: probs[i], reverse=True)[:3]
    if not top:
        return jsonify(error="No disease labels are configured for this crop."), 500
    return jsonify(
        crop_identification={"crop": detected_crop, "confidence": round(crop_confidence, 3)},
        results=[{"label": labels[i], "confidence": round(float(probs[i]), 3)} for i in top],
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
        Image.open(io.BytesIO(raw)).verify()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        image.thumbnail((768, 768))
        image_buffer = io.BytesIO()
        image.save(image_buffer, format="JPEG", quality=82, optimize=True)
    except Exception:
        return jsonify(error="That file is not a valid image."), 400

    language = "Kannada" if body.get("language") == "kn" else "English"
    prompt = (
        "You are AgriAI, a careful agricultural education assistant. Look at the attached crop photo and explain this screening result "
        f"in {language}, using short, simple sentences. Crop: {CROP_NAMES[crop_key]}. "
        f"Model result: {label}. Model confidence: {round(float(confidence) * 100)}%. "
        "Briefly say whether visible signs in the photo seem consistent with the model result. "
        "Treat this as screening, not a confirmed diagnosis. Give a brief plain-language meaning, "
        "two safe non-chemical checks or care steps, and when to consult a local agricultural officer. "
        "Do not name pesticides or fungicides, give chemical doses, or invent weather, location, or causes. "
        "Keep the answer under 70 words."
    )

    try:
        client = genai.Client(api_key=api_key)
        result = client.interactions.create(
            model=os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
            input=[
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "data": base64.b64encode(image_buffer.getvalue()).decode("ascii"),
                    "mime_type": "image/jpeg",
                },
            ],
            generation_config={"thinking_level": "low"},
        )
        explanation = (result.output_text or "").strip()
        if not explanation:
            return jsonify(error="The AI could not create an explanation. Please try again."), 502
    except Exception:
        app.logger.exception("AI scan explanation request failed")
        return jsonify(error="The AI explanation service is unavailable. Please try again later."), 502

    EXPLAIN_CALLS[user_id].append(now)
    return jsonify(explanation=explanation)

if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5001)))
