"""Vercel function: classify one GitHub issue with the trained model."""
from __future__ import annotations

import json
import os
import re
import string
from http.server import BaseHTTPRequestHandler

import joblib
import numpy as np

HERE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(HERE, os.pardir, "github_issue_classifier.pkl")
STOPWORDS = set(open(os.path.join(HERE, "stopwords.txt"), encoding="utf-8").read().split())

_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def preprocess(text: str) -> str:
    """Same steps as big_train.py, which made the features the model learned."""
    text = str(text or "").lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"`.*?`", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    words = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(words)


def classify(title: str, body: str) -> dict:
    data = get_model()
    model, vectorizer, encoder = data["best_model"], data["vectorizer"], data["label_encoder"]

    title_clean, body_clean = preprocess(title), preprocess(body)
    combined = f"{title_clean} {title_clean} {body_clean}"
    features = vectorizer.transform([combined])
    if getattr(model, "n_features_in_", features.shape[1]) == features.shape[1] + 3:
        numeric = np.array([[len(title or ""), len(body or ""), len(combined.split())]])
        features = np.hstack([features.toarray(), numeric])

    index = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    return {
        "priority": encoder.inverse_transform([index])[0],
        "model": data.get("best_model_name", "unknown"),
        "probabilities": {
            name: round(float(p), 4) for name, p in zip(encoder.classes_, probabilities)
        },
    }


class handler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 100_000:
            self._send(413, {"error": "Issue text is too long"})
            return
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "Body must be JSON"})
            return
        title = payload.get("title", "")
        body = payload.get("body", "")
        if not str(title).strip() and not str(body).strip():
            self._send(400, {"error": "Give a title or a body"})
            return
        self._send(200, classify(str(title), str(body)))

    def do_GET(self) -> None:
        if self.path.rstrip("/").endswith("/api/predict"):
            self._send(200, {"status": "ok", "model": get_model().get("best_model_name")})
            return
        page = os.path.join(HERE, os.pardir, "index.html")
        if not os.path.exists(page):
            self._send(200, {"status": "ok", "model": get_model().get("best_model_name")})
            return
        body = open(page, "rb").read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
