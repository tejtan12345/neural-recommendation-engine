import faiss
import numpy as np
import torch

from train import N, Towers


def unseen(order, history, k=100):
    seen = set(history)
    return np.array(
        [i for i in order[: k + len(seen)] if i >= 0 and i not in seen][:k], dtype=int
    )


class Engine:
    def __init__(self, name="full"):
        state = torch.load(f"artifacts/{name}.pt", weights_only=True)
        self.model = Towers(state["text"], len(state["user.weight"]))
        self.model.load_state_dict(state)
        self.model.eval()
        self.text = torch.load("artifacts/text.pt", weights_only=True).numpy()
        self.stats = np.load("artifacts/stats.npy")
        self.trend = np.argsort(-self.stats[:, 1])
        with torch.no_grad():
            self.v = self.model.products(torch.arange(N)).numpy()
        self.index = faiss.IndexHNSWFlat(32, 24, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efSearch = 160
        self.index.add(self.v)

    @torch.inference_mode()
    def candidates(self, h):
        if not len(h):
            return self.trend[:100], np.zeros(100)
        padded = (list(reversed(h[-5:])) + [N] * 5)[:5]
        q = self.model.query(torch.tensor([0]), torch.tensor([padded])).numpy()
        _, idx = self.index.search(q, 100 + len(h))
        ids = unseen(idx[0], h)
        return ids, self.v[ids] @ q[0]

    def features(self, h, ids, scores):
        similarity = (
            self.text[ids] @ self.text[h[-5:]].T if len(h) else np.zeros((len(ids), 1))
        )
        return np.column_stack(
            [
                scores,
                similarity.max(1),
                similarity.mean(1),
                np.full(len(ids), len(h)),
                self.stats[ids],
            ]
        )

    def recommend(self, h, ranker, k=10):
        ids, s = self.candidates(h)
        if len(h) and ranker is not None:
            ids = ids[
                np.argsort(-ranker.predict(self.features(h, ids, s)), kind="stable")
            ]
        return ids[:k]
