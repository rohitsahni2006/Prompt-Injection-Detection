import re
from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("models/caliberated_svc.joblib")
vectorizer = joblib.load("models/compact_vec.joblib")


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


@app.get("/predict")
def predict(prompt: str):
    text = vectorizer.transform([clean_text(prompt)])
    probs = model.predict_proba(text)[0]
    pred = int(probs[1] >= 0.5)
    return {
        "label": pred,
        "benign_prob": float(probs[0]),
        "injection_prob": float(probs[1]),
    }
