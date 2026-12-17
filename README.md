# Prompt Injection Detection

A local supervised ML application to screen prompts for potential prompt injection attempts using a calibrated `LinearSVC` classifier with a Word + Character `FeatureUnion` (`TF-IDF`), served via **FastAPI** and **Streamlit**.

## Project Structure

- `main.py` — FastAPI backend (`/predict` endpoint returning label and probabilities)
- `app.py` — Streamlit frontend (Prompt detection, Dataset info, and Charts)
- `models/` — Saved vectorizer (`compact_vec.joblib`) and calibrated classifier (`caliberated_svc.joblib`)
- `data/` — Assigned `train.csv`, `validation.csv`, and `test_inputs.csv`
- `Dockerfile` — Minimal container running both FastAPI (`8000`) and Streamlit (`8501`)

---

## Option 1: Run Locally

1. **Create and activate a virtual environment** (Python 3.13+):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Regenerate charts:**
   ```bash
   python generate_charts.py
   ```

4. **Start the FastAPI backend** (Terminal 1):
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

5. **Start the Streamlit frontend** (Terminal 2):
   ```bash
   streamlit run app.py
   ```

6. Open **http://localhost:8501** for the app (and **http://localhost:8000/docs** for the API docs).

---

## Option 2: Run with Docker

1. **Build the image:**
   ```bash
   docker build -t prompt-injection-detector .
   ```

2. **Run the container:**
   ```bash
   docker run -p 8501:8501 -p 8000:8000 prompt-injection-detector
   ```

3. Open **http://localhost:8501** for the app (and **http://localhost:8000/docs** for the API docs).
