from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("models/linear_svc_c010.joblib")
vectorizer = joblib.load("models/compact_vec.joblib")

@app.get("/predict")
def predict(prompt :str):
    text = vectorizer.transform([prompt])
    pred = model.predict(text)
    return int(pred[0])