"""Local scoring server (fixes: pickle-unsafe torch.load, unbounded 0-10 output, silent missing checkpoint, no versioning).
Binds to 127.0.0.1 only; never logs prompt text."""
import hashlib, os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="CodeLens scoring (research build)")
MODEL = None; VERSION = "uninitialised"

class Req(BaseModel):
    prompt: str = Field(min_length=1, max_length=20000)

class Resp(BaseModel):
    pass_rate: float; lo: float | None = None; hi: float | None = None; model_version: str

def load_model(path: str):
    """Plug in the trained M5/M7 here: torch.load(path, weights_only=True); return callable prompt -> (p, lo, hi)."""
    global MODEL, VERSION
    raise NotImplementedError("wire up after training; version = sha256 of the checkpoint")

@app.post("/score", response_model=Resp)
def score(r: Req):
    if MODEL is None:
        raise HTTPException(503, "no checkpoint loaded (refusing to return a made-up score)")
    p, lo, hi = MODEL(r.prompt)
    return Resp(pass_rate=min(1.0, max(0.0, p)), lo=lo, hi=hi, model_version=VERSION)

@app.get("/health")
def health(): return {"status": "ok", "model_loaded": MODEL is not None, "version": VERSION}
# run: uvicorn codelens.api.serve:app --host 127.0.0.1 --port 8000
