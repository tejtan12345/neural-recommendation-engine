import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from engine import Engine, unseen
from train import CUT, N

JULY = 1656633600000
JAN = 1672531200000


def queries(d, a, b, limit):
    pool = d[(d.t >= a) & (d.t < b)].drop_duplicates("u")
    for warm, g in pool.groupby(pool.uid > 0):
        group = g.sample(min(limit, len(g)), random_state=42)
        yield "warm" if warm else "cold", list(zip(group.uid, group.i))


def metrics(pred, y, text, counts):
    p = np.asarray(pred)
    hit = p == np.asarray(y)[:, None]
    top = hit[:, :10]
    v = text[p[:, :10]]
    sims = v @ v.transpose(0, 2, 1)
    a, b = np.triu_indices(10, 1)
    return dict(
        n=len(y),
        recall10=top.any(1).mean(),
        recall50=hit[:, :50].any(1).mean(),
        ndcg10=(top / np.log2(np.arange(2, 12))).sum(1).mean(),
        mrr10=(top / np.arange(1, 11)).sum(1).mean(),
        coverage10=len(np.unique(p[:, :10])) / len(counts),
        diversity10=1 - sims[:, a, b].mean().item(),
        mean_pop10=counts[p[:, :10]].mean(),
    )


def train_ranker(e, rows, hist):
    X = []
    Y = []
    for u, y in rows:
        h = hist[u]
        ids, s = e.candidates(h)
        if y in ids:
            X.append(e.features(h, ids, s))
            Y.append(ids == y)
    print("rank groups", len(X), "of", len(rows))
    rank = xgb.XGBRanker(
        objective="rank:ndcg",
        n_estimators=45,
        max_depth=3,
        learning_rate=0.08,
        n_jobs=1,
        random_state=42,
    )
    rank.fit(np.vstack(X), np.concatenate(Y).astype(int), group=[100] * len(X))
    rank.save_model("artifacts/rank.json")
    return rank, len(X)


def run(test=False):
    d = pd.read_pickle("data/events")
    t = d[d.t < CUT]
    ids = pd.Index(t.u.unique())
    d["uid"] = ids.get_indexer(d.u) + 1
    # Keep only histories that might be queried. IDs and features are fixed at cutoff.
    hist = {0: []}
    subset = d[d.t >= CUT].uid.unique()
    for i, g in d[(d.t < CUT) & d.uid.isin(subset)].groupby("uid"):
        hist[i] = g.i.tolist()
    counts = np.bincount(t.i, minlength=N)
    age = (CUT - t.t) / 86400000
    trend = np.bincount(t.i, weights=2 ** (-age / 90), minlength=N)
    np.save(
        "artifacts/stats.npy",
        np.column_stack([counts, trend, age.groupby(t.i).min().reindex(range(N))]),
    )
    e = Engine()
    ab = Engine("no_text")
    if not test:
        rows = dict(queries(d, CUT, JULY, 10000))["warm"]
        rank, groups = train_ranker(e, rows, hist)
        result = {"rank_groups": groups, "rank_queries": len(rows)}
    else:
        rank = xgb.XGBRanker(n_jobs=1)
        rank.load_model("artifacts/rank.json")
        result = {}
    U, V = [a.numpy() for a in torch.load("artifacts/bpr.pt", weights_only=True)]
    popular = np.argsort(-counts)
    for cohort, rows in queries(d, JAN if test else JULY, 2**62 if test else JAN, 2000):
        print(cohort, len(rows))
        predictions = {
            k: [] for k in ["pop", "decay", "bpr", "no_text", "tower", "rank"]
        }
        for u, y in rows:
            h = hist[u]
            assert y not in h
            orders = [
                unseen(popular, h),
                unseen(e.trend, h),
                unseen(np.argsort(-(V @ U[u])), h) if u else popular[:100],
                ab.recommend(h, None, 100),
                e.recommend(h, None, 100),
                e.recommend(h, rank, 100),
            ]
            for store, order in zip(predictions.values(), orders):
                assert len(order) == 100
                store.append(order)
        result[cohort] = {
            k: metrics(p, [y for _, y in rows], e.text, counts)
            for k, p in predictions.items()
        }
        print({k: round(m["ndcg10"], 5) for k, m in result[cohort].items()})
        if cohort == "warm" and not test:
            chosen = max(["tower", "rank"], key=lambda k: result[cohort][k]["ndcg10"])
            Path("artifacts/mode").write_text(chosen)
            result["mode"] = chosen
        if cohort == "warm" and test:
            mode = Path("artifacts/mode").read_text()
            timing = []
            for u, _ in rows[:520]:
                start = time.perf_counter()
                e.recommend(hist[u], rank if mode == "rank" else None)
                timing.append(1000 * (time.perf_counter() - start))
            timing = timing[20:]
            result["benchmark"] = dict(
                mode=mode,
                n=len(timing),
                p50_ms=np.median(timing),
                p95_ms=np.percentile(timing, 95),
                qps=1000 / np.mean(timing),
            )
    name = "test" if test else "validation"
    path = name + ".json"
    Path(path).write_text(json.dumps(result, indent=2) + "\n")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", Path("mlruns").resolve().as_uri())
    )
    mlflow.set_experiment("video-games")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(dict(seed=42, epochs=5, catalog=N, cutoff=CUT))
        for c in ("warm", "cold"):
            for model, values in result[c].items():
                mlflow.log_metrics({f"{c}.{model}.{k}": v for k, v in values.items()})
        mlflow.log_artifact(path)


if __name__ == "__main__":
    run("--test" in sys.argv)
