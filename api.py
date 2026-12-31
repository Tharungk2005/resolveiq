"""REST API. Start with:  fastapi dev api.py   then open http://localhost:8000/docs"""
import os
import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

import assistant
import db


@asynccontextmanager
async def lifespan(app):
    db.setup()
    assistant.models()          # load the models once, at the start
    yield


def check_key(x_api_key: str = Header(default="")):
    """Only active when API_KEY is set."""
    wanted = os.environ.get("API_KEY")
    if wanted and not secrets.compare_digest(x_api_key, wanted):
        raise HTTPException(status_code=401, detail="Wrong API key")


app = FastAPI(title="ResolveIQ API", version="1.0", lifespan=lifespan)


class Complaint(BaseModel):
    text: str = Field(min_length=20, max_length=20000, examples=["I was charged a $35 overdraft fee twice on the same day."])


class Decision(BaseModel):
    approve: bool
    staff: str = Field(min_length=2, max_length=50)
    reply: str = Field(default="", max_length=5000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", dependencies=[Depends(check_key)])
def predict(c: Complaint):
    """Category and chance of money back. Nothing is saved."""
    category, confidence = assistant.sort_complaint(c.text)
    chance, high, reasons = assistant.predict_relief(c.text, category)
    return {"category": category, "confidence": round(confidence, 2), "relief_chance": round(chance, 3),
            "priority": "high" if high else "normal", "reasons": reasons}


@app.post("/cases", status_code=201, dependencies=[Depends(check_key)])
def new_case(c: Complaint):
    """The full pipeline: also finds policies, drafts a reply and saves the case."""
    return assistant.process(c.text)


@app.get("/cases/{case_id}", dependencies=[Depends(check_key)])
def read_case(case_id: int):
    case = db.get_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail="No such case")
    return case


@app.post("/cases/{case_id}/decision", dependencies=[Depends(check_key)])
def decide(case_id: int, d: Decision):
    """A person approves or rejects the reply."""
    case = db.get_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail="No such case")
    if not db.decide(case_id, "approved" if d.approve else "rejected", d.reply or case["draft"], d.staff):
        raise HTTPException(status_code=409, detail="This case was already decided")
    return db.get_case(case_id)
