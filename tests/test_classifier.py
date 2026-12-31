from fastapi.testclient import TestClient
from src.app import app
from src.router import HybridLogRouter

client = TestClient(app)

def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

def test_classify_high_confidence():
    res = client.post("/classify", json={"message": "Health check passed in 22ms"})
    assert res.status_code == 200
    data = res.json()
    assert data["label"] == "INFO"
    assert data["source"] == "baseline"

def test_router_fallback():
    router = HybridLogRouter(threshold=0.70)
    result = router.classify("Unknown anomalous packet burst with no signature")
    assert result["source"] in {"llm", "fallback-rules", "fallback-error", "gemini"}
