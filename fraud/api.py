"""Stateless payment scoring with one process-local, immutable scoring model."""

import json
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

from .schema import FEATURES, ROOT
from .scoring import Scorer

# Defining the V columns individually in OpenAPI makes unknown/missing features errors.
Payment = create_model(
    "Payment",
    __config__=ConfigDict(extra="forbid", strict=True, allow_inf_nan=False),
    **{
        key: (float, Field(ge=0 if key == "Amount" else -1e9, le=1e9))
        for key in FEATURES
    },
)


class Prediction(BaseModel):
    score: float = Field(ge=0, le=1, description="Uncalibrated ranking score")
    threshold: float
    decision: Literal["review", "pass"]
    model: str
    version: str


@lru_cache(maxsize=1)
def model():
    return Scorer()


@asynccontextmanager
async def lifespan(app):
    model()
    yield


app = FastAPI(
    title="Trace | Payment fraud scoring",
    version="1.0.0",
    lifespan=lifespan,
    description="ULB feature vectors only. Send synthetic examples. Never send card details.",
)


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc):
    # Don't echo payloads, even when validators see NaN or unexpected sensitive keys.
    fields = {
        e["loc"][1]
        for e in exc.errors()
        if len(e["loc"]) > 1 and e["loc"][1] in FEATURES
    }
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Supply only finite numeric V1 to V28 and non-negative Amount. Limit 1e9 in magnitude.",
            "invalid_fields": sorted(fields),
        },
    )


@app.get("/health")
def health():
    scorer = model()
    return {
        "status": "ok",
        "model": scorer.name,
        "version": scorer.meta["model_sha256"][:12],
    }


@app.post("/predict", response_model=Prediction)
def predict(payment: Payment):
    """Score a single feature vector. Review when score >= threshold."""
    return model().predict(payment.model_dump())


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard():
    from .dashboard import render

    return render(model().meta)


@app.get("/examples/{scenario}")
def example(scenario: Literal["routine", "unusual", "review"]):
    return json.loads((ROOT / "examples" / f"{scenario}.json").read_text())
