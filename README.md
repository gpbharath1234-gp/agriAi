# AgriAI – Smart Agriculture Project

## Contents
- `core.py`: Shared persistence layer (PostgreSQL via `DATABASE_URL` or local SQLite fallback), authentication/password helpers, scan history storage, and cached Keras model inference.
- `app.py`: Flask backend, registration/login, protected dashboard, `/predict` endpoint, and structured `/api/explain` endpoint backed by `core.py` and `gemini_features.py`.
- `streamlit_app.py`: Streamlit version with a bilingual (`English` + `ಕನ್ನಡ`) landing page, live demo mode, sign-in/account creation, non-plant guardrail & crop scanning, persistent scan history, calibrated photo triage, bilingual AI diagnosis, voice-enabled Field Advisor, crop information, live & shared market rates, calculators, learning/support, and password/profile settings.
- `gemini_features.py`: Gemini API integrations using the `google-genai` Interactions and Decisions APIs (`gemini-4-hydrogen`, `gemini-decision-1`, `gemini-3.5-transcribe`, `gemini-3.8-flash-tts`, and `google_search` grounding).
- `eval_pipeline.py`: Benchmark CLI script for evaluating crop/disease accuracy and non-crop rejection rate on labeled image folders.
- `.github/workflows/ci.yml`: GitHub Actions CI compiling Python modules and running unit tests in `tests/`.
- `static/images/`: locally hosted, optimized Figma photo assets used by the Streamlit design.
- `login.html`: sign-in and registration page for the existing Flask deployment.
- `CropGuard_v4.html`: upgraded AgriAI dashboard (five crops, scan flow, calculators, library, alerts, location and support panels).
- `cropguard_full.keras`: supplied trained Keras model.
- `cropguard_labels.json`: 30 class labels in the supplied model order.

## Run locally (macOS)
1. Use Python 3.11 on Intel Macs. On Apple Silicon, Python 3.13 is supported by current TensorFlow wheels.
2. Open this folder in VS Code.
3. In Terminal run:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   python app.py
   ```
4. Open http://127.0.0.1:5001/login

## Run the Streamlit version locally

Use the same virtual environment and dependencies, then run:

```bash
streamlit run streamlit_app.py
```

Create an account from the sign-in screen on first use. For local Gemini scan explanations, create `.streamlit/secrets.toml` with `GEMINI_API_KEY = "your key"`; this file is ignored by Git. A key in Render's environment is not available to a local Streamlit process. Set `ADMIN_EMAIL` to the account that is allowed to edit shared market rates.

## Deploy the Streamlit version

1. Push the project to GitHub.
2. In Streamlit Community Cloud, create an app and select this repository, the `main` branch, and `streamlit_app.py` as the entry file.
3. In advanced settings, keep Python 3.12 and add `ADMIN_EMAIL` under Secrets. Add `GEMINI_API_KEY` there too if you want scan explanations. Never put API keys in GitHub.
4. Keep the Render deployment running until the Streamlit version has been checked.

The app automatically uses **PostgreSQL** (`users`, `market_rates`, and `scan_history` tables) when `DATABASE_URL` (or `POSTGRES_URL`) is set in Streamlit Secrets or environment variables (e.g., Supabase or Neon), and falls back to local SQLite (`users.db`) when unset. Community Cloud does not guarantee local file persistence, so configure `DATABASE_URL` for long-term account, market-rate, and scan-history storage. Existing Render accounts are not copied automatically.

If TensorFlow installation fails on Apple Silicon, use a supported TensorFlow build for your Python/macOS version (often `tensorflow` rather than `tensorflow-cpu`) and update requirements accordingly.

## Existing Flask deployment on Render

The Flask app stores accounts in SQLite. Render's default service filesystem is temporary, so the database can be lost when the service restarts, spins down, or redeploys. For a Render web service that supports persistent disks:

1. In the Render service dashboard, add a persistent disk mounted at `/var/data`.
2. Add these environment variables to the web service:
   - `CROPGUARD_DB=/var/data/users.db`
   - `PRODUCTION=1`
   - `SECRET_KEY` set to a long, random secret value (keep it out of GitHub).
   - `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/app/apikey) to enable AI scan explanations (optional; keep it out of GitHub).
   - `ADMIN_EMAIL` set to the AgriAI sign-in email allowed to update shared market rates.
3. Set the service start command to `gunicorn app:app`.

Only files written under the disk's mount path persist. Free web services cannot attach persistent disks. Render Postgres is an alternative for relational data, but its free databases expire after 30 days; choose a paid database for long-term account storage. See [Render's storage guide](https://render.com/docs/disks) and [free plan limits](https://render.com/docs/free).

Crop identification is automatic: the disease model's class probabilities are grouped by crop to select rice, maize, tomato, arecanut, or ragi. The app no longer uses a separate plant-photo rejection model. Clear photos of a single supported crop leaf or stem produce the most useful screening results; unrelated images may still receive a model guess.

Disease results include local English and Kannada descriptions, possible signs, and safe checks. They are general screening guidance, not a confirmed diagnosis or treatment prescription. Ask a local agriculture officer to confirm before treatment.

When `GEMINI_API_KEY` is set, the Streamlit app enables four Gemini API capabilities via `gemini_features.py`:
- **Calibrated Photo Triage (`gemini-decision-1`)**: Evaluates crop match, photo clarity, symptom presence, and severity (0–3) with zero output tokens.
- **Structured Bilingual Diagnosis (`gemini-4-hydrogen`)**: Produces a JSON-validated English and ಕನ್ನಡ screening summary, visible signs, safe non-chemical next steps, and escalation guidance from the resized crop photo (max 768 px) plus optional farmer notes.
- **Bilingual Voice Notes & Audio Playback (`gemini-3.5-transcribe` & `gemini-3.8-flash-tts`)**: Transcribes English/Kannada voice notes and reads crop guidance or advisor replies aloud as WAV audio.
- **Grounded Field Advisor & Live Market/Alert Lookup (`gemini-4-hydrogen` + `google_search`)**: Stateful multi-turn Q&A (`previous_interaction_id`) with verifiable web citations for live mandi prices and regional pest/weather advisories. The optional text model can be changed with `GEMINI_MODEL` (defaults to `gemini-4-hydrogen`).

## Important notes
- Keep `app.py`, `CropGuard_v4.html`, `login.html`, `cropguard_full.keras`, and `cropguard_labels.json` in the same folder.
- The app checks that the model output count matches the 30 labels. The model's preprocessing was not changed; verify that its training pipeline expects 224x224 RGB pixel values in the same scale used by the app.
- The dashboard's default mandi prices are placeholders. Enter sourced prices manually; no live market API is connected.
- Shared market rates can be edited only by the account matching `ADMIN_EMAIL`; all signed-in users can view them. On a free Render service, SQLite data is temporary and can reset after a restart or deploy.
- Google Maps opens externally; this package does not include a Google Maps API key or geocoding/billing setup. Location is requested only after the user presses the location button.
- Disease guidance is general educational guidance. Confirm diagnosis and all pesticide/fungicide use with local agricultural experts and registered product labels.
- Do not claim 99% accuracy. Evaluate on an independent, representative test set before reporting accuracy.
- Before public deployment set `SECRET_KEY` and `PRODUCTION=1`; use HTTPS and a production WSGI server such as Gunicorn.
