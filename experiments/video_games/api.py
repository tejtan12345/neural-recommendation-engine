import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import redis
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from engine import Engine


class Request(BaseModel):
    history: list[str] = Field(default_factory=list, max_length=100)
    k: int = Field(default=10, ge=1, le=50)


@asynccontextmanager
async def lifespan(app):
    state = app.state
    state.items = json.loads(Path("data/items.json").read_text())
    state.lookup = {asin: i for i, (asin, _) in enumerate(state.items)}
    state.engine = Engine()
    state.rank = None
    if Path("artifacts/mode").read_text().strip() == "rank":
        state.rank = xgb.XGBRanker(n_jobs=1)
        state.rank.load_model("artifacts/rank.json")
    digest = hashlib.sha256()
    for f in [
        "data/items.json",
        "artifacts/full.pt",
        "artifacts/stats.npy",
        "artifacts/mode",
        "artifacts/rank.json",
        "artifacts/text.pt",
    ]:
        digest.update(Path(f).read_bytes())
    state.version = digest.hexdigest()
    state.cache = redis.Redis.from_url(
        os.getenv("REDIS_URL", "redis://localhost:6379"),
        socket_timeout=0.1,
        socket_connect_timeout=0.1,
        retry_on_error=[],
        retry=redis.retry.Retry(redis.backoff.NoBackoff(), 0),
    )
    yield
    state.cache.close()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"version": app.state.version}


@app.post("/recommend")
def recommend(req: Request):
    s = app.state
    try:
        h = [s.lookup[i] for i in req.history]
    except KeyError:
        raise HTTPException(422, "Unknown parent ASIN")
    key = s.version + ":" + hashlib.sha256(req.model_dump_json().encode()).hexdigest()
    try:
        cached = s.cache.get(key)
        if cached:
            return json.loads(cached)
    except redis.RedisError:
        pass
    ids = s.engine.recommend(h, s.rank, req.k)
    result = {
        "mode": ("rank" if s.rank is not None else "tower") if h else "decay",
        "items": [dict(asin=s.items[i][0], title=s.items[i][1]) for i in ids],
    }
    try:
        s.cache.setex(key, 300, json.dumps(result))
    except redis.RedisError:
        pass
    return result
