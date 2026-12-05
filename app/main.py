"""The service: POST /score, GET /health, and a one-page form. Method demonstration on 2005 Taiwan data, not for lending."""
import json
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from creditrisk.serve import Scorer

HERE = Path(__file__).resolve().parent
MODEL_VERSION = "boosting-v1 / pytorch-mlp-v1"
LIMIT_PER_HOUR = 120  # requests per visitor per hour

app = FastAPI(title="Credit-default scorer (method demonstration)", docs_url="/docs")
scorer: Scorer | None = None
hits: dict[str, deque] = defaultdict(deque)


class Application(BaseModel):
    LIMIT_BAL: float = Field(ge=1, le=10_000_000, description="Credit limit in NT dollars")
    AGE: int = Field(ge=18, le=100)
    EDUCATION: int = Field(ge=1, le=4, description="1 graduate school, 2 university, 3 high school, 4 others")
    PAY_1: int = Field(ge=-2, le=9, description="Repayment status, most recent month (-2 and 0 are undocumented codes in the source)")
    PAY_2: int = Field(ge=-2, le=9)
    PAY_3: int = Field(ge=-2, le=9)
    PAY_4: int = Field(ge=-2, le=9)
    PAY_5: int = Field(ge=-2, le=9)
    PAY_6: int = Field(ge=-2, le=9)
    BILL_AMT1: float = Field(ge=-2_000_000, le=5_000_000)
    BILL_AMT2: float = Field(ge=-2_000_000, le=5_000_000)
    BILL_AMT3: float = Field(ge=-2_000_000, le=5_000_000)
    BILL_AMT4: float = Field(ge=-2_000_000, le=5_000_000)
    BILL_AMT5: float = Field(ge=-2_000_000, le=5_000_000)
    BILL_AMT6: float = Field(ge=-2_000_000, le=5_000_000)
    PAY_AMT1: float = Field(ge=0, le=5_000_000)
    PAY_AMT2: float = Field(ge=0, le=5_000_000)
    PAY_AMT3: float = Field(ge=0, le=5_000_000)
    PAY_AMT4: float = Field(ge=0, le=5_000_000)
    PAY_AMT5: float = Field(ge=0, le=5_000_000)
    PAY_AMT6: float = Field(ge=0, le=5_000_000)


def get_scorer() -> Scorer:
    global scorer
    if scorer is None:
        scorer = Scorer()
    return scorer


def check_rate(request: Request) -> None:
    ip = (request.headers.get("x-forwarded-for", "").split(",")[0].strip()) or (request.client.host if request.client else "local")
    q, now = hits[ip], time.time()
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= LIMIT_PER_HOUR:
        raise HTTPException(429, f"Limit of {LIMIT_PER_HOUR} requests per hour reached. Please try again later.")
    q.append(now)


@app.get("/health")
def health():
    get_scorer()
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/score")
def score(application: Application, request: Request):
    check_rate(request)
    out = get_scorer().score(application.model_dump())
    out["model_version"] = MODEL_VERSION
    out["notice"] = "Method demonstration on 2005 Taiwan data. Not for real lending decisions."
    return out


@app.get("/", response_class=HTMLResponse)
def form():
    page = (HERE / "index.html").read_text()
    return page.replace("__PRESETS__", json.dumps(json.loads((HERE / "presets.json").read_text())))
