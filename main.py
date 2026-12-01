from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "roman-urdu-sentiment"
FRONTEND_DIR = BASE_DIR / "frontend"

LABEL_MAP = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}

if not MODEL_DIR.exists():
    raise RuntimeError(
        f"Model folder not found at {MODEL_DIR}. Place 'roman-urdu-sentiment' inside 'roman-urdu-sentiment-app'."
    )

# Load model and tokenizer once at startup
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

app = FastAPI(title="Roman Urdu Sentiment Analyzer")


class PredictRequest(BaseModel):
    text: str


@app.post("/predict")
def predict_sentiment(payload: PredictRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    inputs = tokenizer(
        text,
        truncation=True,
        max_length=128,
        padding=True,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        pred_id = int(torch.argmax(probs).item())
        confidence = float(probs[pred_id].item())

    return {
        "label": LABEL_MAP[pred_id],
        "score": round(confidence, 4),
    }


if FRONTEND_DIR.exists():
    app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")


@app.get("/")
def serve_home():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "API is running. POST /predict or visit /docs"}


