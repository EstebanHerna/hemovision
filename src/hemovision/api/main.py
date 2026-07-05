from __future__ import annotations

import math
from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, UploadFile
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

app = FastAPI(title="HemoVision API", version="0.1.0")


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


@app.post("/analyze", response_model=AnalysisResponse)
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


@app.post("/analyze/csv", response_model=AnalysisResponse)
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
