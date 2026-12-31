import argparse
import os
from pathlib import Path
import joblib
import numpy as np

LABELS = ["INFO", "WARN", "ERROR", "SECURITY"]

def _gemini_fallback(message: str) -> tuple[str, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        lowered = message.lower()
        if any(k in lowered for k in ("ssh", "token", "privilege", "unauthorized", "breach")):
            return "SECURITY", "fallback-rules"
        if any(k in lowered for k in ("timeout", "exception", "failed", "crash")):
            return "ERROR", "fallback-rules"
        if any(k in lowered for k in ("retry", "elevated", "usage", "slow")):
            return "WARN", "fallback-rules"
        return "INFO", "fallback-rules"

    # Optional live Gemini call if GEMINI_API_KEY is configured
    try:
        import urllib.request
        import json

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={api_key}"
        )
        prompt = (
            "Classify this log into exactly one label (INFO, WARN, ERROR, SECURITY). "
            f"Reply with only the label word.\nLog: {message}"
        )
        payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = (
            data["candidates"][0]["content"]["parts"][0]["text"].strip().upper()
        )
        for lbl in LABELS:
            if lbl in text:
                return lbl, "gemini"
    except Exception:
        pass
    return "WARN", "fallback-error"

class HybridLogRouter:
    def __init__(self, model_path: str = "artifacts/baseline_model.joblib", threshold: float = 0.70):
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.model = joblib.load(self.model_path)

    def classify(self, message: str) -> dict:
        probs = self.model.predict_proba([message])[0]
        classes = list(self.model.classes_)
        best_idx = int(np.argmax(probs))
        best_label = str(classes[best_idx])
        confidence = float(probs[best_idx])

        if confidence >= self.threshold:
            return {
                "label": best_label,
                "confidence": round(confidence, 4),
                "source": "baseline",
            }

        llm_label, source = _gemini_fallback(message)
        return {
            "label": llm_label,
            "confidence": round(confidence, 4),
            "source": source,
        }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.70)
    args = parser.parse_args()

    router = HybridLogRouter(threshold=args.threshold)
    samples = [
        "Health check passed in 22ms",
        "Unknown anomalous packet burst with no signature",
    ]
    for msg in samples:
        print(msg, "->", router.classify(msg))

if __name__ == "__main__":
    main()
