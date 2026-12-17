import re
from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("models/linear_svc_c010.joblib")
vectorizer = joblib.load("models/compact_vec.joblib")


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


@app.get("/predict")
def predict(prompt: str):
    text = vectorizer.transform([clean_text(prompt)])
    pred = model.predict(text)
    return int(pred[0])
