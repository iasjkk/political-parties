from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_predict():
    response = client.post("/predict", json=[5.1, 3.5, 1.4, 0.2])
    assert response.status_code == 200
    assert "prediction" in response.json()
