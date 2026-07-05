import pytest
from fastapi.testclient import TestClient

from hemovision.api import main
from hemovision.pipeline import MAX_FRAMES
from hemovision.synthetic.generator import SyntheticConfig, generate_dataset

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    main.reset_rate_limiter()
    yield


def _vial(label_index):
    return generate_dataset(SyntheticConfig(n_vials_per_class=1, seed=3))[label_index]


def _single_vial_csv(label_index):
    vial = _vial(label_index)
    header = "frame,turbidity,variance,glcm_contrast,hue_delta"
    rows = [
        f"{int(f)},{t},{v},{g},{h}"
        for f, t, v, g, h in zip(
            vial.frames, vial.turbidity, vial.variance, vial.glcm_contrast, vial.hue_delta
        )
    ]
    return "\n".join([header, *rows])


def _series_payload(label_index):
    vial = _vial(label_index)
    points = [
        {
            "frame": float(f),
            "turbidity": float(t),
            "variance": float(v),
            "glcm_contrast": float(g),
            "hue_delta": float(h),
        }
        for f, t, v, g, h in zip(
            vial.frames, vial.turbidity, vial.variance, vial.glcm_contrast, vial.hue_delta
        )
    ]
    return {"points": points}


class TestHealth:
    def test_health_ok(self):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestAnalyzeJson:
    def test_growth_series_classified(self):
        response = client.post("/analyze", json=_series_payload(0))
        assert response.status_code == 200
        body = response.json()
        assert body["classification"] == "growth"
        assert 0.0 <= body["confidence"] <= 1.0
        assert body["onset_frame"] is not None

    def test_control_series_classified(self):
        response = client.post("/analyze", json=_series_payload(-1))
        assert response.status_code == 200
        assert response.json()["classification"] == "control"

    def test_too_few_points_rejected(self):
        response = client.post("/analyze", json={"points": _series_payload(0)["points"][:1]})
        assert response.status_code == 422

    def test_too_many_points_rejected(self):
        point = _series_payload(0)["points"][0]
        response = client.post("/analyze", json={"points": [point] * (MAX_FRAMES + 1)})
        assert response.status_code == 422


class TestAnalyzeCsv:
    def test_valid_csv(self):
        response = client.post(
            "/analyze/csv", files={"file": ("series.csv", _single_vial_csv(0), "text/csv")}
        )
        assert response.status_code == 200
        assert response.json()["classification"] == "growth"

    def test_wrong_extension_rejected(self):
        response = client.post(
            "/analyze/csv", files={"file": ("series.txt", "a,b\n1,2", "text/plain")}
        )
        assert response.status_code == 415

    def test_malformed_csv_rejected(self):
        response = client.post(
            "/analyze/csv",
            files={"file": ("series.csv", "wrong,columns\n1,2", "text/csv")},
        )
        assert response.status_code == 422

    def test_oversized_upload_rejected(self, monkeypatch):
        monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 50)
        response = client.post(
            "/analyze/csv", files={"file": ("series.csv", _single_vial_csv(0), "text/csv")}
        )
        assert response.status_code == 413


class TestSecurity:
    def test_security_headers_present(self):
        response = client.get("/health")
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "no-referrer"

    def test_rate_limit_returns_429(self):
        payload = _series_payload(0)
        for _ in range(main.RATE_LIMIT):
            assert client.post("/analyze", json=payload).status_code == 200
        assert client.post("/analyze", json=payload).status_code == 429
