from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from hemovision.classification.classifier import GrowthClassifier
from hemovision.pipeline import (
    DEFAULT_CONTROL_STD,
    MAX_FRAMES,
    AnalysisResult,
    analyze_record,
    load_default_model,
    parse_series_csv,
    record_from_columns,
)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024

# Rate limiting: the analysis endpoints are CPU bound (feature aggregation plus
# model inference), so a single client is capped at 30 requests per 60 seconds.
# That comfortably covers interactive and scripted batch use while preventing one
# IP from saturating CPU. Storage is in-process; a multi-worker deployment should
# use a shared store (for example Redis) behind a reverse proxy.
RATE_LIMIT = 30
RATE_WINDOW_SECONDS = 60.0

ALLOWED_ORIGINS = [
    "http://localhost",
    "http://localhost:8501",
    "http://127.0.0.1:8501",
]

app = FastAPI(title="HemoVision API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

_request_log: dict[str, deque[float]] = defaultdict(deque)


def reset_rate_limiter() -> None:
    """Clear the in-memory rate-limit state (used by tests)."""
    _request_log.clear()


def rate_limit(request: Request) -> None:
    """Reject a client that exceeds the per-IP request budget in the window."""
    client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = _request_log[client]
    while window and now - window[0] > RATE_WINDOW_SECONDS:
        window.popleft()
    if len(window) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    window.append(now)


@app.middleware("http")
async def security_headers(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Attach conservative security headers to every response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


class SeriesPoint(BaseModel):
    """One frame of optical features for a single vial."""

    frame: float
    turbidity: float
    variance: float
    glcm_contrast: float
    hue_delta: float

    @model_validator(mode="after")
    def _finite(self) -> SeriesPoint:
        values = (self.frame, self.turbidity, self.variance, self.glcm_contrast, self.hue_delta)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("series values must be finite")
        return self


class SeriesRequest(BaseModel):
    """A single-vial time series to analyze."""

    points: list[SeriesPoint] = Field(min_length=2, max_length=MAX_FRAMES)
    control_std: float = Field(default=DEFAULT_CONTROL_STD, gt=0.0, le=1.0)


class AnalysisResponse(BaseModel):
    """Onset and classification result for one series."""

    classification: str
    confidence: float
    onset_frame: int | None
    onset_minutes: float | None
    n_frames: int


@lru_cache
def _model() -> GrowthClassifier:
    return load_default_model()


def _to_response(result: AnalysisResult) -> AnalysisResponse:
    return AnalysisResponse(
        classification=result.classification,
        confidence=result.confidence,
        onset_frame=result.onset_frame,
        onset_minutes=result.onset_minutes,
        n_frames=result.n_frames,
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalysisResponse, dependencies=[Depends(rate_limit)])
def analyze(request: SeriesRequest) -> AnalysisResponse:
    """Analyze a time series supplied as JSON."""
    record = record_from_columns(
        [point.frame for point in request.points],
        [point.turbidity for point in request.points],
        [point.variance for point in request.points],
        [point.glcm_contrast for point in request.points],
        [point.hue_delta for point in request.points],
    )
    return _to_response(analyze_record(record, _model(), control_std=request.control_std))


@app.post("/analyze/csv", response_model=AnalysisResponse, dependencies=[Depends(rate_limit)])
async def analyze_csv(file: UploadFile = File(...)) -> AnalysisResponse:
    """Analyze a time series supplied as a CSV upload."""
    if file.filename is None or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Only .csv uploads are accepted")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV upload exceeds the size limit")
    try:
        record = parse_series_csv(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _to_response(analyze_record(record, _model(), control_std=DEFAULT_CONTROL_STD))
