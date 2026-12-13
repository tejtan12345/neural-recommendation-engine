import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as F

CUT = 1640995200000
N = 4000


class Towers(nn.Module):
    def __init__(self, text, users):
        super().__init__()
        self.register_buffer("text", text)
        self.item = nn.Embedding(N + 1, 32, padding_idx=N)
        self.user = nn.Embedding(users, 16, sparse=True, padding_idx=0)
        self.encoder = nn.Sequential(nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 32))
        self.profile = nn.Sequential(nn.Linear(112, 64), nn.ReLU(), nn.Linear(64, 32))

    def features(self, i):
        return torch.cat([self.item(i), self.text[i] * 6], -1)

    def query(self, u, h):
        avg = self.features(h).sum(1) / (h != N).sum(1, keepdim=True).clamp(min=1)
        return F.normalize(self.profile(torch.cat([avg, self.user(u) * 0.1], 1)))

    def products(self, i):
        return F.normalize(self.encoder(self.features(i)))


def contrastive(a, b, y, h, q):
    logits = a @ b.T / 0.12 - q[y].log()
    mask = (y[:, None] == y) | (h[:, :, None] == y).any(1)
    mask.fill_diagonal_(False)
    return F.cross_entropy(logits.masked_fill(mask, -torch.inf), torch.arange(len(y)))


def fit(text, u, h, y, name):
    torch.manual_seed(42)
    net = Towers(text, int(u.max()) + 1)
    opt = torch.optim.Adam(
        [p for n, p in net.named_parameters() if n != "user.weight"], lr=0.004
    )
    sparse = torch.optim.SparseAdam(net.user.parameters(), lr=0.02)
    q = torch.bincount(y, minlength=N).float() / len(y)
    for epoch in range(5):
        losses = []
        for ix in torch.randperm(len(y)).split(512):
            net.zero_grad()
            loss = contrastive(
                net.query(u[ix], h[ix]), net.products(y[ix]), y[ix], h[ix], q
            )
            loss.backward()
            opt.step()
            sparse.step()
            losses.append(loss.item())
        print(name, epoch, np.mean(losses))
    torch.save(net.state_dict(), f"artifacts/{name}.pt")


def bpr(users, items, seen):
    torch.manual_seed(42)
    a = nn.Embedding(int(users.max()) + 1, 32, sparse=True)
    b = nn.Embedding(N, 32, sparse=True)
    for m in (a, b):
        nn.init.normal_(m.weight, std=0.05)
    opt = torch.optim.SparseAdam([a.weight, b.weight], lr=0.025)
    for epoch in range(10):
        for ix in torch.randperm(len(users)).split(2048):
            x, y = users[ix], items[ix]
            z = torch.randint(N, y.shape)
            valid = torch.tensor(
                [j not in seen[i] for i, j in zip(x.tolist(), z.tolist())]
            )
            opt.zero_grad()
            loss = F.softplus((a(x) * (b(z) - b(y))).sum(1)[valid]).mean()
            loss.backward()
            opt.step()
        print("bpr", epoch, loss.item())
    torch.save((a.weight.detach(), b.weight.detach()), "artifacts/bpr.pt")


if __name__ == "__main__":
    Path("artifacts").mkdir(exist_ok=True)
    d = pd.read_pickle("data/events")
    d = d[d.t < CUT]
    ids = pd.Index(d.u.unique())
    u = torch.tensor(ids.get_indexer(d.u) + 1)
    y = torch.tensor(d.i.to_numpy(), dtype=torch.long)
    hist = d.groupby("u", sort=False).i
    h = torch.tensor(
        np.stack([hist.shift(k).fillna(N).values for k in range(1, 6)], 1),
        dtype=torch.long,
    )
    keep = h[:, 0] != N
    titles = [t for _, t in json.load(open("data/items.json"))] + [""]
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit_transform(titles)
    text = torch.tensor(
        normalize(TruncatedSVD(64, random_state=42).fit_transform(words)),
        dtype=torch.float32,
    )
    torch.save(text, "artifacts/text.pt")
    print(len(d), len(ids), keep.sum())
    fit(text, u[keep], h[keep], y[keep], "full")
    fit(text * 0, u[keep], h[keep], y[keep], "no_text")
    seen = dict(enumerate(hist.agg(set), 1))
    bpr(u, y, seen)
