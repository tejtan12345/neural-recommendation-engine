import gzip
import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"


def fetch(name, path, digest):
    p = Path("data", name)
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        urllib.request.urlretrieve(ROOT + path, p)
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(p)
    return p


def prepare():
    ratings = fetch(
        "games.gz",
        "benchmark/0core/rating_only/Video_Games.csv.gz",
        "30692f9806e33a7b5d8b599b73d7ca33dbfefb0abdfc1578052a101f2e64b3cd",
    )
    meta = fetch(
        "meta.gz",
        "raw/meta_categories/meta_Video_Games.jsonl.gz",
        "ced9696b0874121327a438bfe9d3d01aba45da158e58f94f4920352d75fc1fc9",
    )
    chunks = []
    for x in pd.read_csv(ratings, chunksize=200000, dtype={"parent_asin": str}):
        chunks.append(x[(x.rating >= 4) & (x.timestamp >= 1514764800000)])
    d = (
        pd.concat(chunks)
        .sort_values("timestamp", kind="stable")
        .drop_duplicates(["user_id", "parent_asin"])
    )
    d.columns = ["u", "i", "rating", "t"]
    catalog = d[d.t < 1640995200000].i.value_counts().head(4000).index
    print(len(d), d.groupby(pd.to_datetime(d.t, unit="ms").dt.year).size())
    d = d[d.i.isin(catalog)].copy()
    d.i = catalog.get_indexer(d.i)
    d.to_pickle("data/events")
    titles = {}
    with gzip.open(meta) as f:
        for line in f:
            m = json.loads(line)
            if m["parent_asin"] in catalog:
                titles[m["parent_asin"]] = m["title"] or ""
    json.dump([[i, titles.get(i, "")] for i in catalog], open("data/items.json", "w"))
    print(len(d), len(titles))


if __name__ == "__main__":
    prepare()
