# AgriAI – Smart Agriculture Project

## Contents
- `app.py`: Flask backend, SQLite registration/login, protected dashboard, `/predict` endpoint and optional AI scan explanations.
- `login.html`: sign-in and registration page.
- `CropGuard_v4.html`: upgraded AgriAI dashboard (five crops, scan flow, calculators, library, alerts, location and support panels).
- `cropguard_full.keras`: supplied trained Keras model.
- `cropguard_labels.json`: 30 class labels in the supplied model order.

## Run locally (macOS)
1. Install Python 3.10 or 3.11 (TensorFlow compatibility varies by platform).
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

If TensorFlow installation fails on Apple Silicon, use a supported TensorFlow build for your Python/macOS version (often `tensorflow` rather than `tensorflow-cpu`) and update requirements accordingly.

## Deploy on Render with persistent accounts

The app stores accounts in SQLite. Render's default service filesystem is temporary, so the database can be lost when the service restarts, spins down, or redeploys. For a Render web service that supports persistent disks:

1. In the Render service dashboard, add a persistent disk mounted at `/var/data`.
2. Add these environment variables to the web service:
   - `CROPGUARD_DB=/var/data/users.db`
   - `PRODUCTION=1`
   - `SECRET_KEY` set to a long, random secret value (keep it out of GitHub).
   - `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/app/apikey) to enable AI scan explanations (optional; keep it out of GitHub).
   - `ADMIN_EMAIL` set to the AgriAI sign-in email allowed to update shared market rates.
3. Set the service start command to `gunicorn app:app`.

Only files written under the disk's mount path persist. Free web services cannot attach persistent disks. Render Postgres is an alternative for relational data, but its free databases expire after 30 days; choose a paid database for long-term account storage. See [Render's storage guide](https://render.com/docs/disks) and [free plan limits](https://render.com/docs/free).

The app uses the existing disease model for predictions. When `GEMINI_API_KEY` is set, the **Explain this scan** button sends the crop name, predicted label, confidence, and a resized JPEG of the crop photo to Gemini for an image-based explanation. The photo is resized to at most 768 pixels before it is sent. The request uses low thinking and a short response to reduce latency; actual response time depends on the Gemini service and network. The optional model name can be changed with `GEMINI_MODEL` (defaults to `gemini-3.8-flash`).

## Important notes
- Keep `app.py`, `CropGuard_v4.html`, `login.html`, `cropguard_full.keras`, and `cropguard_labels.json` in the same folder.
- The app checks that the model output count matches the 30 labels. The model's preprocessing was not changed; verify that its training pipeline expects 224x224 RGB pixel values in the same scale used by the app.
- The dashboard's default mandi prices are placeholders. Enter sourced prices manually; no live market API is connected.
- Shared market rates can be edited only by the account matching `ADMIN_EMAIL`; all signed-in users can view them. On a free Render service, SQLite data is temporary and can reset after a restart or deploy.
- Google Maps opens externally; this package does not include a Google Maps API key or geocoding/billing setup. Location is requested only after the user presses the location button.
- Disease guidance is general educational guidance. Confirm diagnosis and all pesticide/fungicide use with local agricultural experts and registered product labels.
- Do not claim 99% accuracy. Evaluate on an independent, representative test set before reporting accuracy.
- Before public deployment set `SECRET_KEY` and `PRODUCTION=1`; use HTTPS and a production WSGI server such as Gunicorn.
