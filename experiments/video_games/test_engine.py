from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from api import app
from engine import unseen
from evaluate import metrics, queries
from train import contrastive


def test_boundary_and_first_target():
    d = pd.DataFrame(
        dict(t=[1, 2, 3, 4], u=["a", "a", "a", "b"], uid=[1, 1, 1, 0], i=[2, 3, 4, 5])
    )
    assert dict(queries(d, 2, 4, 10)) == {"warm": [(1, 3)]}
    assert dict(queries(d, 4, 5, 10)) == {"cold": [(0, 5)]}


def test_history_filter():
    assert unseen([2, 1, 4, 3], [2, 4], 2).tolist() == [1, 3]


def test_duplicate_negative_mask():
    a = torch.eye(2)
    assert (
        contrastive(
            a,
            a,
            torch.zeros(2, dtype=torch.long),
            torch.ones(2, 1, dtype=torch.long),
            torch.ones(2),
        ).item()
        == 0
    )


def test_metrics():
    m = metrics([list(range(50))], [1], np.eye(50), np.ones(50))
    assert m["mrr10"] == 0.5 and m["recall50"] == 1
    assert m["ndcg10"] == pytest.approx(1 / np.log2(3))
    assert m["coverage10"] == 0.2 and m["diversity10"] == 1


@pytest.mark.skipif(not Path("artifacts/mode").exists(), reason="requires training")
def test_service():
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        assert c.post("/recommend", json={"k": 51}).status_code == 422
        assert c.post("/recommend", json={"history": ["unknown"]}).status_code == 422
        cold = c.post("/recommend", json={}).json()
        assert cold["mode"] == "decay"
        item = cold["items"][0]["asin"]
        body = {"history": [item], "k": 5}
        warm = c.post("/recommend", json=body).json()
        assert warm == c.post("/recommend", json=body).json()
        assert len(warm["items"]) == 5 and item not in [
            x["asin"] for x in warm["items"]
        ]
