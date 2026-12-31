import time
from fastapi import FastAPI
from pydantic import BaseModel
from src.router import HybridLogRouter

app = FastAPI(title="Hybrid Log Classifier", version="1.0.0")
router = HybridLogRouter(threshold=0.70)

metrics = {
    "requests_total": 0,
    "baseline_total": 0,
    "llm_or_fallback_total": 0,
    "latency_sum_seconds": 0.0,
}

class ClassifyRequest(BaseModel):
    message: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/classify")
def classify(req: ClassifyRequest):
    start = time.perf_counter()
    result = router.classify(req.message)
    elapsed = time.perf_counter() - start

    metrics["requests_total"] += 1
    metrics["latency_sum_seconds"] += elapsed
    if result["source"] == "baseline":
        metrics["baseline_total"] += 1
    else:
        metrics["llm_or_fallback_total"] += 1

    return {**result, "latency_ms": round(elapsed * 1000, 2)}

@app.get("/metrics")
def get_metrics():
    lines = [
        "# HELP log_classifier_requests_total Total classification requests",
        "# TYPE log_classifier_requests_total counter",
        f"log_classifier_requests_total {metrics['requests_total']}",
        "# HELP log_classifier_baseline_total Requests served by baseline model",
        "# TYPE log_classifier_baseline_total counter",
        f"log_classifier_baseline_total {metrics['baseline_total']}",
        "# HELP log_classifier_fallback_total Requests escalated to LLM or fallback",
        "# TYPE log_classifier_fallback_total counter",
        f"log_classifier_fallback_total {metrics['llm_or_fallback_total']}",
        "# HELP log_classifier_latency_seconds_sum Cumulative request latency",
        "# TYPE log_classifier_latency_seconds_sum counter",
        f"log_classifier_latency_seconds_sum {metrics['latency_sum_seconds']:.6f}",
    ]
    return "\n".join(lines) + "\n"
