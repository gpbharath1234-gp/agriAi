"""Shared core backend for AgriAI (database persistence, auth helpers, and crop model)."""

from __future__ import annotations

import functools
import io
import json
import os
import re
import sqlite3
from datetime import date
from typing import Any

import numpy as np
from PIL import Image
from werkzeug.security import check_password_hash, generate_password_hash

BASE = os.path.dirname(os.path.abspath(__file__))
IMG = 224
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[^@\s]{2,}$")
DUMMY_HASH = generate_password_hash("not-a-real-password")

CROP_NAMES = {
    "rice": "Rice",
    "maize": "Maize",
    "tomato": "Tomato",
    "arecanut": "Arecanut",
    "ragi": "Ragi",
}


class DuplicateEmailError(Exception):
    """Raised when registering an email address that already exists."""


def _database_url() -> str:
    return (os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL") or "").strip()


def is_postgres() -> bool:
    url = _database_url().lower()
    return url.startswith("postgres://") or url.startswith("postgresql://")


def sqlite_db_path() -> str:
    return os.environ.get("CROPGUARD_DB", os.path.join(BASE, "users.db"))


def _connect():
    """Open a DB connection for PostgreSQL (if DATABASE_URL is set) or SQLite."""
    if is_postgres():
        import psycopg
        from psycopg.rows import dict_row

        url = _database_url()
        if url.startswith("postgres://"):
            url = "postgresql://" + url[len("postgres://") :]
        return psycopg.connect(url, row_factory=dict_row), True

    conn = sqlite3.connect(sqlite_db_path())
    conn.row_factory = sqlite3.Row
    return conn, False


def _ph(pg: bool, count: int = 1) -> str:
    token = "%s" if pg else "?"
    return ", ".join(token for _ in range(count))


_INITIALIZED_DBS: set[str] = set()


def _db_cache_key() -> str:
    return f"pg:{_database_url()}" if is_postgres() else f"sqlite:{sqlite_db_path()}"


def init_db(*, force: bool = False) -> None:
    """Create required tables once per database target if they do not already exist."""
    cache_key = _db_cache_key()
    if not force and cache_key in _INITIALIZED_DBS:
        return
    conn, pg = _connect()
    try:
        pk = "SERIAL PRIMARY KEY" if pg else "INTEGER PRIMARY KEY"
        ts = "TIMESTAMP DEFAULT CURRENT_TIMESTAMP" if pg else "TEXT DEFAULT CURRENT_TIMESTAMP"
        float_col = "DOUBLE PRECISION" if pg else "REAL"
        cur = conn.cursor()
        cur.execute(
            f"""CREATE TABLE IF NOT EXISTS users (
                id {pk},
                email TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                pw_hash TEXT NOT NULL,
                created {ts}
            )"""
        )
        cur.execute(
            """CREATE TABLE IF NOT EXISTS market_rates (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                data TEXT NOT NULL
            )"""
        )
        cur.execute(
            f"""CREATE TABLE IF NOT EXISTS scan_history (
                id {pk},
                user_id INTEGER NOT NULL,
                crop TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence {float_col} NOT NULL,
                triage_json TEXT,
                diagnosis_json TEXT,
                notes TEXT,
                created_at {ts}
            )"""
        )
        conn.commit()
        _INITIALIZED_DBS.add(cache_key)
    finally:
        conn.close()


def create_user(email: str, name: str, password: str) -> dict[str, Any]:
    """Register a new user and return their public record."""
    init_db()
    clean_email = email.strip().lower()
    clean_name = name.strip()
    pw_hash = generate_password_hash(password)
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        if pg:
            try:
                cur.execute(
                    "INSERT INTO users (email, name, pw_hash) VALUES (%s, %s, %s) RETURNING id",
                    (clean_email, clean_name, pw_hash),
                )
                uid = cur.fetchone()["id"]
                conn.commit()
            except Exception as exc:
                conn.rollback()
                if "unique" in str(exc).lower() or getattr(exc, "sqlstate", None) == "23505":
                    raise DuplicateEmailError(clean_email) from exc
                raise
        else:
            try:
                cur.execute(
                    "INSERT INTO users (email, name, pw_hash) VALUES (?, ?, ?)",
                    (clean_email, clean_name, pw_hash),
                )
                conn.commit()
                uid = cur.lastrowid
            except sqlite3.IntegrityError as exc:
                raise DuplicateEmailError(clean_email) from exc
        return {"id": uid, "email": clean_email, "name": clean_name}
    finally:
        conn.close()


def authenticate_user(email: str, password: str) -> dict[str, Any] | None:
    """Verify credentials using constant-work hashing when user is missing."""
    init_db()
    clean_email = email.strip().lower()
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        p = "%s" if pg else "?"
        cur.execute(f"SELECT id, email, name, pw_hash FROM users WHERE email = {p}", (clean_email,))
        row = cur.fetchone()
    finally:
        conn.close()

    if row is None:
        check_password_hash(DUMMY_HASH, password)
        return None
    if not check_password_hash(row["pw_hash"], password):
        return None
    return {"id": row["id"], "email": row["email"], "name": row["name"]}


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    """Fetch a user's public profile by ID."""
    init_db()
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        p = "%s" if pg else "?"
        cur.execute(f"SELECT id, email, name FROM users WHERE id = {p}", (user_id,))
        row = cur.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def update_user_name(user_id: int, name: str) -> None:
    """Update a user's display name."""
    init_db()
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        p = "%s" if pg else "?"
        cur.execute(f"UPDATE users SET name = {p} WHERE id = {p}", (name.strip(), user_id))
        conn.commit()
    finally:
        conn.close()


def update_user_password(user_id: int, current_password: str, new_password: str) -> bool:
    """Verify current_password and update password hash. Returns False if current password fails."""
    init_db()
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        p = "%s" if pg else "?"
        cur.execute(f"SELECT pw_hash FROM users WHERE id = {p}", (user_id,))
        row = cur.fetchone()
        if not row or not check_password_hash(row["pw_hash"], current_password):
            return False
        new_hash = generate_password_hash(new_password)
        cur.execute(f"UPDATE users SET pw_hash = {p} WHERE id = {p}", (new_hash, user_id))
        conn.commit()
        return True
    finally:
        conn.close()


def get_market_rates_record() -> dict[str, Any] | None:
    """Read stored shared market rates JSON or return None."""
    init_db()
    conn, _ = _connect()
    try:
        cur = conn.cursor()
        cur.execute("SELECT data FROM market_rates WHERE id = 1")
        row = cur.fetchone()
        if not row:
            return None
        try:
            data = json.loads(row["data"])
            return data if isinstance(data, dict) else None
        except (TypeError, ValueError):
            return None
    finally:
        conn.close()


def save_market_rates_record(data: dict[str, Any]) -> None:
    """Upsert shared market rates JSON."""
    init_db()
    payload = json.dumps(data)
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        p = "%s" if pg else "?"
        cur.execute(
            f"INSERT INTO market_rates (id, data) VALUES (1, {p}) "
            "ON CONFLICT(id) DO UPDATE SET data = excluded.data",
            (payload,),
        )
        conn.commit()
    finally:
        conn.close()


def reset_market_rates_record() -> None:
    """Clear stored shared market rates."""
    init_db()
    conn, _ = _connect()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM market_rates WHERE id = 1")
        conn.commit()
    finally:
        conn.close()


def save_scan_record(
    user_id: int,
    *,
    crop: str,
    label: str,
    confidence: float,
    triage: dict[str, Any] | None = None,
    diagnosis: dict[str, Any] | None = None,
    notes: str = "",
) -> int:
    """Persist a completed crop scan to scan_history and return its ID."""
    init_db()
    conn, pg = _connect()
    triage_str = json.dumps(triage) if triage else None
    diag_str = json.dumps(diagnosis) if diagnosis else None
    clean_notes = (notes or "").strip()[:400]
    try:
        cur = conn.cursor()
        if pg:
            cur.execute(
                "INSERT INTO scan_history (user_id, crop, label, confidence, triage_json, diagnosis_json, notes) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (user_id, crop, label, float(confidence), triage_str, diag_str, clean_notes),
            )
            scan_id = cur.fetchone()["id"]
        else:
            cur.execute(
                "INSERT INTO scan_history (user_id, crop, label, confidence, triage_json, diagnosis_json, notes) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (user_id, crop, label, float(confidence), triage_str, diag_str, clean_notes),
            )
            scan_id = cur.lastrowid
        conn.commit()
        return int(scan_id)
    finally:
        conn.close()


def update_scan_record(
    scan_id: int,
    user_id: int,
    *,
    triage: dict[str, Any] | None = None,
    diagnosis: dict[str, Any] | None = None,
    notes: str | None = None,
) -> None:
    """Attach updated triage, diagnosis, or notes to a saved scan record."""
    init_db()
    conn, pg = _connect()
    p = "%s" if pg else "?"
    updates: list[str] = []
    params: list[Any] = []
    if triage is not None:
        updates.append(f"triage_json = {p}")
        params.append(json.dumps(triage))
    if diagnosis is not None:
        updates.append(f"diagnosis_json = {p}")
        params.append(json.dumps(diagnosis))
    if notes is not None:
        updates.append(f"notes = {p}")
        params.append(notes.strip()[:400])
    if not updates:
        conn.close()
        return
    params.extend([scan_id, user_id])
    try:
        cur = conn.cursor()
        cur.execute(
            f"UPDATE scan_history SET {', '.join(updates)} WHERE id = {p} AND user_id = {p}",
            tuple(params),
        )
        conn.commit()
    finally:
        conn.close()


def list_user_scans(user_id: int, limit: int = 20) -> list[dict[str, Any]]:
    """Return recent persisted scans for a user, newest first."""
    init_db()
    conn, pg = _connect()
    p = "%s" if pg else "?"
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT id, crop, label, confidence, triage_json, diagnosis_json, notes, created_at "
            f"FROM scan_history WHERE user_id = {p} ORDER BY id DESC LIMIT {p}",
            (user_id, int(limit)),
        )
        rows = cur.fetchall()
    finally:
        conn.close()

    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        for src, dst in (("triage_json", "triage"), ("diagnosis_json", "diagnosis")):
            raw = item.pop(src, None)
            try:
                item[dst] = json.loads(raw) if raw else None
            except (TypeError, ValueError):
                item[dst] = None
        created = item.get("created_at")
        item["date"] = str(created)[:10] if created else date.today().isoformat()
        results.append(item)
    return results


@functools.lru_cache(maxsize=1)
def load_crop_labels() -> list[str]:
    """Load ordered disease labels quickly without importing TensorFlow."""
    with open(os.path.join(BASE, "cropguard_labels.json"), encoding="utf-8") as f:
        labels = json.load(f)
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
        raise RuntimeError("cropguard_labels.json must be a non-empty JSON list of class names.")
    return labels


@functools.lru_cache(maxsize=1)
def load_crop_model_and_labels():
    """Load the TensorFlow disease model and ordered class labels once per process."""
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    model = tf.keras.models.load_model(os.path.join(BASE, "cropguard_full.keras"))
    labels = load_crop_labels()
    try:
        output_count = int(model.output_shape[-1])
    except Exception:
        output_count = len(labels)
    if output_count != len(labels):
        raise RuntimeError(f"Model outputs {output_count} classes but labels file has {len(labels)} entries.")
    return model, labels


def run_crop_model(photo_bytes: bytes, selected_crop: str = "auto") -> dict[str, Any]:
    """Validate an image and run local Keras crop + disease screening."""
    if len(photo_bytes) > 5 * 1024 * 1024:
        return {"error": "Choose an image smaller than 5 MB."}
    try:
        Image.open(io.BytesIO(photo_bytes)).verify()
        image = Image.open(io.BytesIO(photo_bytes)).convert("RGB")
    except Exception:
        return {"error": "That file is not a valid image."}

    model, labels = load_crop_model_and_labels()
    x = np.expand_dims(np.asarray(image.resize((IMG, IMG)), dtype=np.float32), 0)
    try:
        probs = np.asarray(model(x, training=False)[0], dtype=np.float64)
    except Exception:
        return {"error": "The server could not analyze this photo. Please try again later."}
    if probs.ndim != 1 or len(probs) != len(labels) or not np.all(np.isfinite(probs)):
        return {"error": "The model output does not match the configured disease labels."}

    crop_scores = {
        key: float(sum(probs[i] for i, label in enumerate(labels) if label.startswith(key + "_")))
        for key in CROP_NAMES
    }
    detected_crop = max(crop_scores, key=crop_scores.get)
    crop_confidence = crop_scores[detected_crop]
    if crop_confidence < 0.35:
        return {
            "error": "The supported crop could not be identified clearly. Try a close, well-lit photo of a rice, maize, tomato, arecanut, or ragi leaf.",
            "stage": "crop_identification",
        }
    if selected_crop and selected_crop != "auto" and detected_crop != selected_crop:
        return {
            "error": f"The photo looks more like {CROP_NAMES[detected_crop]} than {CROP_NAMES[selected_crop]}. Check the crop selection and try again.",
            "stage": "crop_validation",
            "detected_crop": detected_crop,
            "crop_confidence": round(crop_confidence, 3),
        }

    crop_indices = [i for i, label in enumerate(labels) if label.startswith(detected_crop + "_")]
    best = sorted(crop_indices, key=lambda i: probs[i], reverse=True)[:3]
    if not best:
        return {"error": "No disease labels are configured for this crop."}
    return {
        "crop": detected_crop,
        "crop_confidence": crop_confidence,
        "results": [{"label": labels[i], "confidence": float(probs[i])} for i in best],
        "photo": photo_bytes,
        "date": date.today().isoformat(),
    }
