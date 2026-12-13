# Video Games | Predicting the next positive review

Can a ranker improve the first ten recommendations when the catalog and behavioral features are frozen for a year? On 2,000 returning reviewers in 2023, reranking produced **144 hits versus 86** for retrieval alone. Across those lists it exposed 354 unique products versus 711. This experiment is independent of the repository's V5 benchmark and uses a different population.

```mermaid
flowchart LR
  A[UCSD ratings] --> B[2018–21 catalog and histories]
  C[Product titles] --> D[TF-IDF and latent semantic analysis]
  B --> E[PyTorch two towers]
  D --> E
  E --> F[FAISS HNSW top 100]
  F --> G[Jan–Jun 2022 LambdaMART]
  B --> H[Popularity, decay and BPR]
  G --> I[Jul–Dec validation]
  I --> J[2023 holdout]
  H --> J
  J --> K[MLflow and JSON]
```

## Held-out results

One relevant item per query. Scores are fractions. Coverage and diversity use top ten lists. Popularity is mean training interactions per recommended item.

| Warm model | Recall@10 | Recall@50 | NDCG@10 | MRR@10 | Coverage | Diversity | Popularity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity | .0255 | .0995 | .01153 | .00747 | .00325 | .870 | 6042 |
| 90-day decay | .0595 | .1510 | .02549 | .01547 | .00300 | .898 | 3066 |
| BPR | .0085 | .0300 | .00507 | .00407 | .75275 | .889 | 912 |
| Tower without text | .0385 | .1100 | .01976 | .01411 | .09000 | .804 | 3271 |
| Full tower | .0430 | .1410 | .02134 | .01482 | .17775 | .716 | 2609 |
| Tower + XGBoost | **.0720** | **.1665** | **.04063** | **.03103** | .08850 | .763 | 2594 |

For 2,000 users absent from training, the decay fallback reached .0745 Recall@10, .1875 Recall@50, .03722 NDCG@10 and .02572 MRR@10. Plain popularity reached .0285 Recall@10. See [validation](validation.json), [test](test.json), [training losses](training.log) and [technical audit](AUDIT.md).

## Reproduce on Linux CPU

Run from this directory with Python 3.12, libgomp1 and internet access. Allow several GB for dependencies, inputs and checkpoints. Use trusted locally generated artifacts only. The intermediate pandas pickle contains public reviewer IDs and stays out of Git.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python prepare.py
python train.py
python evaluate.py
# Freeze configuration before this step
python evaluate.py --test
python -m pytest -q
```

Evaluation writes validation.json and test.json in place and logs aggregate metrics to local mlruns. Set MLFLOW_TRACKING_URI to use a tracking server. CI runs the artifact-independent tests. The API integration test activates after training and validation. Test evaluation also needs the BPR and ablation checkpoints.

## Serve

```mermaid
flowchart LR
  A[POST /recommend] --> B{Redis hit?}
  B -->|Yes| C[ASIN and title]
  B -->|Miss or outage| D{Has history?}
  D -->|No| E[Decayed popularity]
  D -->|Yes| F[History tower and HNSW]
  F --> G[Filter seen and rerank]
  G --> C
  E --> C
```

After validation, run `docker compose up --build`. For local development use `uvicorn api:app --port 8019` with optional REDIS_URL. Supply up to 100 catalog parent ASINs oldest first. Unknown IDs return 422. Request 1–50 results. Redis stores hashed request keys scoped to model files for 300 seconds.

```bash
curl localhost:8019/health
curl -X POST localhost:8019/recommend -H 'Content-Type: application/json' -d '{"history":["B0BN942894"],"k":3}'
curl -X POST localhost:8019/recommend -H 'Content-Type: application/json' -d '{}'
```

## Data credit

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), McAuley Lab, UC San Diego. Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024. The downloader verifies both source archives against pinned SHA-256 hashes. Review source terms before redistribution.
