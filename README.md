# Neural Recommendation & Personalization Engine — V5

[![CI](https://github.com/tejtan12345/neural-recommendation-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/tejtan12345/neural-recommendation-engine/actions/workflows/ci.yml) · [Architecture](docs/architecture.md) · [Deployment](docs/deployment.md) · [Model card](docs/model-card.md) · [Benchmark dashboard](https://tejtan12345.github.io/neural-recommendation-engine/)

**Machine Learning / Deep Learning / Recommender Systems / MLOps:** PyTorch, SASRec Transformer, two-tower retrieval, LightGCN, EASE, ALS, BPR, MiniLM sentence embeddings, FAISS/HNSW, XGBoost learning-to-rank, Optuna, MLflow, ONNX Runtime, FastAPI, Docker, GitHub Actions.

A multi-stage experimental personalization system, built to compare collaborative, neural and semantic retrieval under reproducible held-out ranking protocols. The strongest measured solution is a validation-selected EASE + SASRec feature reranker; the deployable API serves the standalone tuned SASRec. This is a recommendation system, not a generative LLM or RAG chatbot.

```mermaid
flowchart LR
  A[Amazon Reviews / MovieLens] --> B[Temporal split and leakage guards]
  B --> C[Collaborative and neural training]
  B --> D[MiniLM content embeddings]
  C --> E[Candidate generation]
  D --> E
  E --> F[FAISS / EASE / SASRec]
  F --> G[Validation-trained XGBoost ranking]
  G --> H[Frozen holdout and paired bootstrap]
  C --> I[ONNX export]
  I --> J[FastAPI / Docker]
  J --> K[Rank unseen items or popularity fallback]
```

| V5 measured outcome | Result |
|---|---:|
| Fresh matched MovieLens users | 768 |
| Hybrid Recall@10 / Recall@100 | 22.27% / 62.24% |
| Hybrid NDCG@10 | 0.11695 |
| Tuned SASRec NDCG improvement over V4 | +15.06% |
| Local ONNX API throughput / p99 | 233.49 req/s / 31.87 ms |
| Local automated tests | 30/30 |

**Scope:** hybrid gains over tuned SASRec and cold item gains remain statistically inconclusive; strict chronological generalization remains weak. No online A/B tests or commercial deployment. Data and model artifacts must be obtained or reproduced locally under the source terms.

V5 tunes the working V4 SASRec, adds a validation-trained EASE/SASRec reranker, a cold-item collaborative-distillation lane, recency-weighted sequential training, and a real arbitrary-history MovieLens ONNX/FastAPI demo. V1–V4 evaluation artifacts remain frozen.

## Matched fresh MovieLens results (768 users)

Same conventional per-user last-two-distinct-timestamps protocol as V4. All 5,218 previously evaluated V3/V4 test users are excluded; only 768 remaining eligible users are available. Cross-user future interactions may occur in train; do not confuse this with strict global chronology. V5 warm-starts the V4 checkpoint and uses a four-trial Optuna grid over learning rate (.0003/.001), weight decay (1e-5/1e-4), two additional passes of 80k sampled targets, selecting exclusively on the existing 2,000 development queries. Selected .0003 / .0001, epoch 2; validation NDCG .10904 vs .09825 V4. The reranker uses 3,000 other validation users for training and 1,000 for selection, excluding final test users; its candidate union is top-100 SASRec and top-100 EASE. Its 5 features are neural logits, EASE score, genre similarity, train popularity and RRF rank. Three XGB configurations compared, with standalone neural as fallback.

| Model | Recall@10 | Recall@50 | Recall@100 | NDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| V4 SASRec replay | .18099 | .44141 | .58984 | .09717 | .07162 |
| V5 tuned SASRec | .20313 | .47526 | .60547 | .11180 | .08391 |
| V5 selected XGB rerank | .22266 | .48047 | .62240 | .11695 | .08470 |

Tuned SASRec improves NDCG by 15.06% relative to V4, with paired 95% bootstrap interval [.00613,.02328] for absolute gain. Reranker further improves point estimates, but the paired interval [-.00356,.01410] versus standalone includes zero. The union contains the target for 69.79% of queries before reranking. The 22% Recall@10 goal is reached by the hybrid point estimate, not standalone neural. Do not compare this smaller cohort to V4's original 4,000-user score as though it were matched. [Tuning](benchmarks/v5/tune/test.json), [reranker](benchmarks/v5/rerank/test.json).

## True cold-item retrieval experiment

Amazon Video Games, 80% global timestamp cutoff. ALS collaborative teacher trains strictly before cutoff (20,355 observed item IDs); all 5,230 unseen items excluded from teacher training. Ridge maps frozen MiniLM text embeddings to warm collaborative factors; 20 validation configurations choose regularization and blend weight. Test has 220 previously unassessed users, 188 distinct target items, no target item overlap with development. The candidate set is restricted to cold items excluding development target IDs, available by prior first positive review. This is a cold-only candidate-retrieval diagnostic, not full-catalog recommendations. Metadata snapshots may contain future-relative fields.

| Method | Recall@10 | Recall@100 | NDCG@10 |
|---|---:|---:|---:|
| Content-only | .0500 | .14091 | .03130 |
| Distilled teacher | .01818 | .15000 | .01500 |
| Selected content/teacher blend (75%/25%) | .0500 | .15000 | .03192 |

The paired interval [-.00361,.00484] includes zero. Improved coverage@100 point estimate but no significant cold ranking lift; cold-start remains unresolved. This is ridge-based content distillation and a fixed validation-selected mixture, not a learned gated neural item tower. [Cold experiment](benchmarks/v5/cold/test.json).

## Strict chronological recency experiment

New 2,400 Musical Instruments queries; exclude all 7,000 users from earlier V4 strict evaluations. Compare uniform vs exponential 365-day half-life sampling at matched 60k sampled targets per pass, two passes, same 90% cutoff snapshot. Half-life selected on prior 1,200 validation queries; no test tuning.

| NDCG@10 | Window 1 | Window 2 |
|---|---:|---:|
| Uniform SASRec | .00429 | .00877 |
| Recency-weighted SASRec | .00972 | .00633 |
| Causal popularity | .00937 | .00898 |
| Selected recency/popularity fusion | .00989 | .01169 |

Recency weighting improved first-window NDCG over uniform with paired interval [.000384,.010962] but worsened second-window point estimate. The fusion improved both point estimates over popularity, yet both intervals include zero. Temporal adaptation therefore remains inconclusive. [Strict recency experiment](benchmarks/v5/recency/test.json).

## Actual arbitrary-history recommendation API

The tuned SASRec exports to ONNX, max raw-logit parity error 4.29e-6. `POST /recommend` accepts arbitrary lists of MovieLens IDs, excludes consumed and unsupported items, returns movie titles and scores; empty or unsupported history uses train popularity. This endpoint serves standalone SASRec, not the experimental XGB reranker or cold teacher. Actual loopback load: 100/100 successful, 4 workers, no response cache, 233.49 req/s, client p50 14.66 ms, p99 31.87 ms. The model is trained under conventional per-user evaluation, not a production real-time system. No cloud deployment. 30/30 local tests passed; CI configuration includes frozen source checks; the CI badge reports the latest remote verification status. The public dashboard presents benchmark results, not live hosted inference.

```sh
# Requires V1-V4 local prepared datasets and checkpoints; PYTHONPATH=src
python -m recsys.tune_v5 --data work/v3/movielens --v4 work/v4/standard --out work/v5/tune
python -m recsys.rerank_v5 --data work/v3/movielens --v4 work/v4/standard --tune work/v5/tune --out work/v5/rerank
python -m recsys.cold_v5 --work work --out work/v5/cold
python -m recsys.recency_v5 --csv work/v4/musical-instruments.csv --out work/v5/recency
python -m recsys.export_v4 --data work/v3/movielens --standard work/v5/tune --out work/v5/onnx.json
python scripts/prepare_catalog_v5.py --data work/v3/movielens --zip work/v3/ml-1m.zip --out work/v5/catalog.npz
export REC_MODEL=work/v5/tune/sasrec.onnx REC_CATALOG=work/v5/catalog.npz
uvicorn recsys.api_v5:app --host 127.0.0.1 --port 8018
# separate terminal
python scripts/load_v5.py --data work/v3/movielens --output work/v5/api-load.json
python scripts/verify_v5.py
python -m unittest discover -s tests -v
```

[API load](benchmarks/v5/api-load.json), [ONNX parity](benchmarks/v5/onnx.json). Larger architecture/sequence-length tuning, fully learned multimodal gating, online model refresh and production deployment remain future work; no invented gains.

---
# Neural Recommendation & Personalization Engine — V4 model-quality recovery

**V4 corrects the neural training recipe, rather than adding architecture complexity.** The conventional MovieLens per-user temporal holdout now produces a strong standalone SASRec-inspired recommender; the separate strict global Amazon benchmark remains much harder. V1–V3 frozen results remain intact. V2 remains the validated end-to-end HTTP serving implementation.

## Diagnose the zero-hit V3 Transformer

The old V3 loss remained above the approximate uniform in-batch baseline (`log(256) = 5.545`) even after three sampled passes, and catalog coverage was tiny. The original model uses default-scale ID initialization, normalized embeddings, 40% independent ID dropout and an in-batch objective, with only 30k targets per pass. These are plausible contributors, not individually proven causal defects. A 64-example synthetic memorization test showed both V3 and V4 can learn (100% train-probe Recall@10), disproving an absolute gradient-flow failure. In that test, V3 loss ended at .665 vs .0168 for V4 (different loss denominators; not directly equivalent). Both had nonzero finite gradients and low mean pairwise cosine, so no universal embedding collapse is established.

V4 uses small .02 initialization for tied item and positional embeddings, LayerNorm, unnormalized tied catalog logits and full-catalog cross entropy on the warm train catalog. Padding is zeroed and causal attention is retained. No independent item ID dropout in the ID-only SASRec variant. A controlled real-data **matched-budget** experiment (same 30k sampled train targets per epoch, 3 epochs, 32 dimensions, batch size and validation queries) measured:

| Model | Validation NDCG@10 (epoch 3) | Training-probe Recall@10 (epoch 3) |
|---|---:|---:|
| V3 history-only content Transformer | .00000 | .000 |
| V4 corrected tied-logit SASRec | .02704 | .066 |

This demonstrates a training-recipe recovery on the same conventional protocol, not a single-factor ablation. Larger 64-d V4 training used seven passes of 120k sampled targets, validation checkpoint selection; best validation NDCG .09825 (epoch 6). Source [matched-budget diagnostic](benchmarks/v4/matched-budget-diagnostic.json), [synthetic audit](benchmarks/v4/tiny-overfit.json).

## Conventional MovieLens 1M heldout test (4,000 users)

Per-user last-two-distinct-timestamp holdout, 556,235 training positive events, 2,000 validation queries, 4,000 final queries, excluding all 1,218 V3 test users. Future interactions of other users can be in the training set; this is **not a globally causal chronological evaluation**. The standard benchmark uses a full train-warm catalog and excludes prior user positives. Two test targets are cold. Fair EASE/ALS update their user representations with all interactions strictly before the target, including observed validation events, as SASRec does.

| Model | Recall@10 | Recall@100 | NDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|
| Popularity | .04725 | .25675 | .02381 | .01687 |
| EASE, static user profile | .08225 | .38975 | .03947 | .02671 |
| ALS, static user profile | .07100 | .39375 | .03460 | .02376 |
| EASE, observed-history updated | .10100 | .43800 | .04881 | .03317 |
| ALS, observed-history updated | .08400 | .43250 | .04103 | .02831 |
| **Corrected SASRec** | **.18425** | **.55775** | **.09700** | **.07072** |

SASRec improves NDCG@10 by **98.7% relative to the stronger observed-history EASE baseline**, with paired bootstrap 95% interval [.040754,.055839] for the absolute gain (2,000 resamples, one query per user). Recall@10 rises 82.4% relative to EASE. This is the strongest standalone neural result in this project, on this separate protocol only. It is not externally standardized leaderboard performance, and cannot be compared directly to V3's stricter test scores. [Frozen selection/training](benchmarks/v4/standard/freeze.json), [original test](benchmarks/v4/standard/test.json), [history-matched controls](benchmarks/v4/standard/fair.json), [paired audit](benchmarks/v4/standard/paired.json). ONNX export of the selected checkpoint succeeded; maximum logit error 3.81e-6; raw CPU batch-32 inference p50 2.00 ms, p99 3.32 ms (not HTTP or end-to-end latency).

## Independent strict chronological Amazon Musical Instruments

Pinned Amazon Reviews 2023 5-core category CSV, 511,836 source records, 437,456 positive unique events, 57,294 users, 24,571 items. Global timestamp splits with two 2,000-query user-disjoint windows, real prior-only candidate availability, static vs refreshed ALS and fully minibatched BPR (six shuffled passes). History-bin gate selected using 1,500 validation queries only; no cold metadata is downloaded for this separate category. The 5-core dataset selection and first-observed interaction availability remain approximations.

| NDCG@10 | Window 1 | Window 2 |
|---|---:|---:|
| Causal popularity | .00928 | .00719 |
| ALS refreshed | .00700 | .00893 |
| BPR refreshed | .00366 | .00371 |
| Adaptive validation-selected gate | .00950 | .00769 |

Adaptive point estimates improved slightly, but both paired confidence intervals include zero. Candidate union hit rate (up to 400 items) .1625/.1485; adaptive Recall@100 .0890/.0725. BPR training loss fell from ~.692 to .057/.058, yet ranking remained weak; optimization loss alone is not a success criterion. This confirms strict global temporal drift and cold-start are unresolved, even after better training. [Strict benchmark](benchmarks/v4/strict/test.json).

### Corrected SASRec on additional strict Amazon users

A separate 3,000-query experiment excluded all 4,000 earlier V4 strict test users. The fixed 90% snapshot uses a sampled-catalog tied-logit objective and three epochs selected on development; zero-history and cold targets are included.

| NDCG@10 | Window 1 (1,500) | Window 2 (1,500) |
|---|---:|---:|
| Causal popularity | .00862 | .00787 |
| Corrected standalone SASRec | .00928 | .00666 |
| Fixed popularity + SASRec RRF | .00937 | .00872 |

The fixed fusion improves point estimates in both windows, but the paired bootstrap intervals include zero; the standalone model wins only on the first window. Cold items are masked from the ID-only neural lane. No claim of statistically significant global chronological improvement. [Additional strict evaluation](benchmarks/v4/strict-seq/test.json).

## Reproduce V4

With V3 MovieLens data prepared and `PYTHONPATH=src`, run:

```sh
python -m recsys.audit_v4 --out benchmarks/v4/tiny-overfit.json
python -m recsys.diagnostic_v4 --data work/v3/movielens --out work/v4/matched-budget.json
python -m recsys.standard_v4 --data work/v3/movielens --out work/v4/standard
python -m recsys.fair_v4 --data work/v3/movielens --standard work/v4/standard --out work/v4/standard/fair.json
python -m recsys.standard_ci_v4 --data work/v3/movielens --standard work/v4/standard --out work/v4/standard/paired.json
python -m recsys.export_v4 --data work/v3/movielens --standard work/v4/standard --out work/v4/onnx.json
python scripts/download_musical_v4.py --out work/v4/musical-instruments.csv
python -m recsys.strict_v4 --csv work/v4/musical-instruments.csv --out work/v4/strict
python -m recsys.strict_seq_v4 --csv work/v4/musical-instruments.csv --out work/v4/strict-seq
python -m unittest discover -s tests -v
```

27 local tests pass; V1–V3 frozen hashes verified. V4 models are local experiments; remote CI, public release, V4 live API and cloud deployment are not claimed. The conventional model does not establish cold-start performance (only two cold targets); content distillation, weekly/monthly retraining, SLIM, and independently reproduced RecBole reference results remain pending. No raw review data or private user identifiers are bundled.

---
# Neural Recommendation & Personalization Engine — V3 research extension

V3 adds independent MovieLens 1M evaluation, train-only BPR matrix factorization, two-layer LightGCN, rolling retraining, a content-aware history-only Transformer and validation-selected adaptive candidate retrieval. V1 and V2 are preserved unchanged. **V3 is not a replacement for the better-supported V2 hybrid serving system:** the new neural models often underperform, and the strong causal popularity baseline remains difficult to beat on Amazon.

## V3 evaluation

Amazon: 5,000 queries across two chronological windows (2,500 each), excluding 12,821 users evaluated in V1/V2. MovieLens 1M: 1,000,209 ratings, 575,281 positive ratings, 6,038 users and 3,533 positive-rated items; 1,218 queries (915/303) on a separate dataset. Ratings >=4 become positive events. Candidate availability is first positive observation strictly before prediction, not true product/movie release. Prior positive items are excluded, tied timestamps are never history. Unlike V2, history-zero users are included. The static model trains on the first 80% of positive events; refreshed models only use events strictly before each test window (90% and 95% cutoffs). Later windows use disjoint users. This is an offline prequential replay, not deployment or online A/B testing. Comparisons across V1/V2/V3 cohorts are not direct accuracy comparisons.

| NDCG@10 | Amazon window 1 | Amazon window 2 | MovieLens window 1 | MovieLens window 2 |
|---|---:|---:|---:|---:|
| Causal popularity | .02422 | .01519 | .04287 | .05378 |
| BPR static | .00225 | .00099 | .03721 | .05760 |
| BPR refreshed | .00118 | .00134 | .02935 | .02976 |
| LightGCN static | .00530 | .00238 | .03131 | .06407 |
| LightGCN refreshed | .00624 | .00327 | .03393 | .06422 |
| Non-neural RRF fusion | .01419 | .01311 | .04620 | .04550 |
| Weighted five-lane union | .00859 | .00983 | .04131 | .05510 |
| Longer-history content-aware Transformer | .00000 | .00000 | .00000 | .00000 |

LightGCN refresh increased point estimates on all four windows; the paired 95% bootstrap interval is positive only on MovieLens window 1 ([.000848,.004589]). It outperformed popularity on the smaller later MovieLens cohort but not the earlier MovieLens or either Amazon cohort. BPR updates did not reliably help. Transformer 20/50 history ablation selected 20 on development for both datasets; neither model obtained a top-10 hit in the V3 test windows. This is an important negative result, not an improvement claim. Collaborative models use timestamp-constrained BPR sampling, a normalized bipartite graph for LightGCN, and recent-history known-positive exclusion. The computationally bounded Optuna grid runs four trials per model/dataset (32/64 dimensions, .01/.035 learning rates) selected on development only. Training uses sampled optimizer updates (BPR 72, LightGCN 24 at final budget), not full-corpus epochs. No claim of convergence or state-of-the-art quality. Session Transformer uses content embeddings (Amazon MiniLM; MovieLens genres) and 40% item ID dropout, history-only causal attention, three sampled training passes. No knowledge distillation or time-gap features are implemented.

### Additional adaptive fusion diagnostic (Amazon)

After original V3 results, validation alone selected candidate ranking per history cohort; the extra test contains 2,350 previously unassessed users, excluding all prior V1/V2/V3 evaluated users. The gate chose popularity for zero, 1–3 and 4–10 history bins, and popularity + item-item co-occurrence for 11+. MovieLens already exhausted eligible user-disjoint test users, so no further test was performed there.

| Metric | Window 1 (1,500) | Window 2 (850) |
|---|---:|---:|
| Popularity NDCG@10 | .02571 | .00853 |
| Adaptive NDCG@10 | .02516 | .00853 |
| Popularity Recall@100 | .17867 | .10941 |
| Adaptive Recall@100 | .17933 | .10941 |
| Five-lane candidate-union hit rate (up to 500) | .25333 | .15176 |

The union increased raw candidate availability but its ranking remains weak; adaptive fusion did not beat causal popularity. The fixed popularity+CF lane achieved .02674/.01086 NDCG on these windows, but it was not the validation-selected policy and must not be presented as a frozen winner. Full history-bin, warm/cold-item, trial, and paired bootstrap results are in `benchmarks/v3/amazon-results` and `benchmarks/v3/ml-results`. Original V2 remains the portfolio's strongest controlled neural hybrid evidence. V3 supplies a broader research diagnosis rather than fabricated improvement.

## Reproduce V3

With V1/V2 prepared data in `work/`, use `PYTHONPATH=src` and the project's requirements (including Optuna). MovieLens source: [GroupLens](https://grouplens.org/datasets/movielens/1m/); ZIP SHA-256 is verified by downloader. No raw data, user identities, or trained weights are redistributed.

```sh
python scripts/download_movielens.py --out work/v3/ml-1m.zip
python -m recsys.movielens_v3 --zip work/v3/ml-1m.zip --out work/v3/movielens
python -m recsys.eval_v3 --dataset movielens --work work --out work/v3/ml-results
python -m recsys.eval_v3 --dataset amazon --work work --out work/v3/amazon-results
python -m recsys.seq_v3 --dataset movielens --work work --out work/v3/ml-results
python -m recsys.seq_v3 --dataset amazon --work work --out work/v3/amazon-results
python -m recsys.adaptive_v3 --dataset movielens --work work --out work/v3/ml-results
python -m recsys.adaptive_v3 --dataset amazon --work work --out work/v3/amazon-results
python scripts/verify.py
python scripts/verify_v2.py
python scripts/verify_v3.py
python -m unittest discover -s tests -v
```

23 local tests passed. V3 source hash checks plus unchanged V1/V2 integrity checks are included in CI. Remote CI, public publication, V3 production deployment, and a new V3 API load benchmark have not been performed; the locally validated V2 API remains available in the repository. V3 MLflow experiments are logged locally. No claim that every weakness has been resolved.

---
# Neural Recommendation & Personalization Engine — V2

Custom **PyTorch causal Transformer / two-tower recommender** trained from scratch on real Amazon Video Games interactions, using semantic hard negatives, content embeddings, causal statistical features, transition co-occurrence, FAISS and XGBoost learning-to-rank. V1 remains frozen below; V2 is evaluated on a separate, user-disjoint cohort from the same dataset.

**523,893 chronological training interactions · 439,607 training targets · 4.79M trainable parameters · 3.37M accepted semantic hard-negative samples · 7,000 fresh evaluation queries · 18/18 local tests**

```mermaid
flowchart LR
 A[Prior interactions only] --> H[Item ID + MiniLM + positions]
 H --> T[2-layer 4-head causal Transformer]
 M[Catalog metadata] --> I[Content-aware item tower]
 T --> N[64-d neural vector]
 I --> V[64-d item vectors]
 N --> R[Neural retrieval]
 V --> R
 A --> P[Causal rolling popularity]
 A --> K[Transition KNN]
 M --> C[Content retrieval]
 R --> F[RRF four-lane union up to 400]
 P --> F
 K --> F
 C --> F
 F --> X[XGBoost ranker: 11 features]
 X --> O[Top-10 recommendations]
 T --> ON[ONNX / FAISS replay API]
```

## V2 results: matched fresh test (n=5,000)

The V2 cohort excludes every user assessed in either V1 test selection (5,821 exclusions), and the same queries, target labels and availability rules are used when replaying V1 and V2 models. V2 uses train/ranker/dev/test proportions of 80/5/5/10 with the original final test cutoff unchanged. This is a fresh user-disjoint subset of the same source dataset, not an external benchmark. Candidate set includes only items observed before the query; all earlier positive items are excluded. Static item metadata and publisher 5-core selection still have historical availability limitations.

| Matched test model | Recall@10 | Recall@50 | Recall@100 | NDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Causal rolling popularity | .0458 | .1182 | .1828 | .02306 | .01625 |
| Content history | .0076 | — | .0384 | .00385 | — |
| Train-only transition KNN | .0072 | — | .0230 | .00369 | — |
| V1 two-tower | .0072 | — | .0338 | .00395 | — |
| V2 pooled | .0044 | — | .0334 | .00174 | — |
| V2 sequential Transformer | .0038 | — | .0256 | .00197 | — |
| V2 Transformer + hard negatives | .0046 | .0142 | .0278 | .00191 | .00113 |
| V2 recent fine-tune | .0034 | — | .0302 | .00165 | — |
| V1 hybrid ranker | .0660 | .1408 | .1774 | .03709 | .02836 |
| V2 non-neural ranker control | .0646 | .1384 | .1946 | .03624 | .02765 |
| **V2 neural hybrid ranker** | **.0676** | **.1438** | **.1998** | **.03950** | **.03089** |

All values are proportions. The selected final hybrid model achieved:

- **+8.98% relative NDCG@10** versus the V2 no-neural control. Paired per-query bootstrap 95% interval for the absolute difference: **[0.000275, 0.006119]** (2,000 resamples; positive on this cohort).
- **+6.49% relative NDCG@10** versus the V1 ranker on the same fresh cohort; interval **[-0.000535, 0.005646]** includes zero, so improvement is not conclusive.
- **+12.63% relative Recall@100** versus the V1 ranker (.1774 → .1998).
- **+71.30% relative NDCG@10** versus causal rolling popularity; interval **[.012438, .020522]** for the absolute gain.

The neural-ablation control retrains and tunes its own ranker on the same chronological ranker/dev windows, removing both neural candidate retrieval and two neural features while retaining content, causal popularity and transition KNN. Candidate union caps are 400 and 300 respectively (100 per lane), so the measured marginal contribution includes additional candidates, not just a feature-level ablation. The final hybrid is better on this cohort, but absolute top-10 hit rate is only 6.76%; standalone neural retrieval remains weak and is worse than the V1 tower. Do not claim production-grade personalization or a universal neural improvement.

### Separate cold-user cohort and subgroup results

Cold users have no trained user-ID embedding but do have a prior observed interaction history. Cold items are unseen in V2's neural training window. Warm/cold categories are held common when comparing V1 and V2.

| Cohort | V1 ranker NDCG@10 | V2 non-neural | V2 neural |
|---|---:|---:|---:|
| Fresh warm-user experiment, warm items (1,835) | .00997 | **.01556** | .01077 |
| Fresh warm-user experiment, cold items (3,165) | .05282 | .04824 | **.05616** |
| Long-tail targets (train count <=5, including cold) | .04683 | .04294 | **.04979** |
| Separate cold-user experiment (2,000) | .02743 | .02742 | .02711 |

The cold-user neural-vs-control interval includes zero ([-.004458,.003843]); no demonstrated lift. Nevertheless, neural hybrid Recall@100 was .1935 versus causal popularity .1450. V2 includes an offline drift report: cold-item event fraction reaches 69.2% in the full test period; item-frequency JSD versus train is 0.748 bits. This illustrates real temporal distribution shift, not a production drift-monitoring system.

## Model training and validation selection

- Four experiments: pooled, causal Transformer, causal Transformer + hard negatives, and recent-120k fine-tuning of a selected sequential checkpoint. All neural early stopping/model selection used development metrics, not the V2 fresh test.
- The Transformer has two layers, 4 attention heads, 64 hidden dimensions, positional embeddings, causal mask, item ID and text features, 35% item ID dropout and 25% user ID dropout. Training uses in-batch InfoNCE with duplicate-target and recent-history known-positive masking. Hard negatives are obtained from a train-only HNSW semantic pool; four candidates per target are screened for timestamp availability, target identity and recent history. Across three hard-negative epochs, 3,371,496 of 5,275,284 attempted samples passed these gates. Older known positives beyond the 10-item history are not exhaustively masked.
- Validation NDCG@10: pooled .002924, sequential .002005, hard negatives **.002953**, recent fine-tune .002084. Hard negatives improved standalone validation NDCG relative to the no-hard sequential variant, but not the fresh test score; retain that distinction.
- Six deterministic XGBoost validation grid runs (depth/trees), no Optuna claims. Best neural ranker validation NDCG .04180 vs .03750 non-neural. XGBoost selected 1,559 ranker-window queries with a retrieved positive and 549,417 nonpadding candidate pairs.
- V1 and V2 source/checkpoint integrity verified. The V2 lock was created before opening the fresh test. Results and anonymized per-query ranks are recorded in [benchmarks/v2](benchmarks/v2/). MLflow records both successful and unsuccessful experiments.

## V2 serving validation

Both selected Transformer towers export to ONNX: maximum absolute difference <=1.79e-7 versus PyTorch on 32 examples. FAISS HNSW ef=128 achieved 98.35% agreement@100 with exact vector neighbors on 1,000 validation queries (not recommendation recall). The V2 HTTP replay uses ONNX, exact FAISS, causal temporal feature store, transition KNN and the selected XGBoost ranker. All **32/32** sampled top-10 ordered outputs exactly matched offline outputs. In a real local load test of 100 distinct requests, 4 workers, no response cache: **100/100 success, 60.51 req/s, 65.10 ms p50, 90.50 ms p99**. V1 and V2 API loads involve different validation replay queries and architectures; do not label the change an improvement in throughput. [V2 systems](benchmarks/v2/systems.json), [HTTP load](benchmarks/v2/api-load.json), [serving parity](benchmarks/v2/serving-parity.json).

## Reproduce V2

First reproduce V1 data and model artifacts using the commands in the historical section below. V2 never modifies those artifacts. Example Unix commands, assuming `PYTHONPATH=src` and data/model paths under `work/`:

```sh
python -m recsys.data_v2 --v1 work/prepared --out work/v2/prepared
python -m recsys.train_v2 --data work/v2/prepared --out work/v2/pooled --mode pooled
python -m recsys.train_v2 --data work/v2/prepared --out work/v2/sequential --mode sequential
python -m recsys.train_v2 --data work/v2/prepared --out work/v2/hard --mode hard --hard-pool work/v2/hard-pool.npy
python -m recsys.finetune_v2 --data work/v2/prepared --models work/v2 --out work/v2/recent_ft
python -m recsys.eval_v2 --data work/v2/prepared --models work/v2 --v1-data work/prepared --v1-model work/model --v1-ranker work/ranker200 --out work/v2/rankers --phase val
python -m recsys.eval_v2 --data work/v2/prepared --models work/v2 --v1-data work/prepared --v1-model work/model --v1-ranker work/ranker200 --out work/v2/rankers --phase test
python -m recsys.systems_v2 --data work/v2/prepared --model work/v2/hard --out work/v2/serving
python -m recsys.drift_v2 --data work/v2/prepared --output work/v2/drift.json
python scripts/verify.py
python scripts/verify_v2.py
python -m unittest discover -s tests -v
```

For the V2 replay service:

```sh
export REC_DATA=work/v2/prepared REC_MODEL=work/v2/hard REC_SERVING=work/v2/serving REC_RANKER=work/v2/rankers
uvicorn recsys.api_v2:app --host 127.0.0.1 --port 8017
# separate terminal
python scripts/load_test.py --url http://127.0.0.1:8017 --output work/v2/api-load.json --requests 100 --workers 4
python scripts/serving_parity_v2.py --data work/v2/prepared --model work/v2/hard --rankers work/v2/rankers --output work/v2/parity.json
```

Status: end-to-end local model and API execution verified; 18/18 local tests. GitHub Actions config updated, but no publication or remote CI has occurred. V1 Docker configuration remains untested; V2 runs locally. No raw reviews, user IDs, or model weights are included in public-ready source archive. Data and model attribution and limitations follow below.

---

# Historical V1 (frozen)
# Neural Recommendation & Personalization Engine

A two-stage recommender trained on **Amazon Reviews 2023 / Video Games 5-core** with a custom PyTorch two-tower network, MiniLM content embeddings, causal temporal features, XGBoost learning-to-rank, FAISS, ONNX Runtime and a FastAPI replay service. Not a live customer system.

**814,586 source reviews · 654,867 positive unique interactions · 25,585 items · 93,949 users · 381,219 neural training examples · 5,000 frozen test queries**

CI configuration included; public publication and remote CI are pending.

```mermaid
flowchart LR
 A[Timestamped Amazon reviews] --> B[Four global chronological windows]
 M[Item snapshot metadata] --> C[MiniLM ONNX content vectors]
 B --> D[Train custom user / item towers]
 C --> D
 D --> E[64-d normalized vectors]
 E --> F[Neural retrieval]
 C --> G[Content retrieval]
 B --> H[Causal rolling popularity]
 F --> I[RRF candidate pool 200]
 G --> I
 H --> I
 I --> J[XGBoost pairwise ranking]
 J --> K[Top-10 recommendations]
 E --> L[FAISS / ONNX serving]
 L --> K
```

## Actual evaluation results

One eligible, chronologically earliest warm-user target event per window is selected deterministically by hash. The ranker window precedes validation; the final test has 5,000 events, 949 warm targets and 4,051 items unseen during neural training. Candidate filtering excludes all previously interacted positive items and items whose first observed positive interaction is at or after the request timestamp. No sampled negatives in evaluation; scores rank the full eligible catalog. Single positive per query, so Recall@K is hit rate. Metrics are proportions, not percentages.

| Frozen test model | Recall@10 | Recall@50 | Recall@100 | NDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Training popularity | .0036 | .0112 | .0136 | .00154 | .00090 |
| Training time-decayed popularity | .0082 | .0122 | .0212 | .00457 | .00345 |
| Implicit ALS | .0018 | .0056 | .0094 | .00072 | .00040 |
| MiniLM content history | .0052 | .0206 | .0352 | .00221 | .00131 |
| PyTorch two-tower | .0054 | .0160 | .0298 | .00294 | .00220 |
| Causal rolling popularity | .0512 | .1324 | **.1912** | .02546 | .01775 |
| RRF hybrid | .0200 | .0900 | .1286 | .00930 | .00617 |
| **RRF + XGBoost ranker** | **.0698** | **.1488** | .1822 | **.03822** | **.02869** |

Final ranker improves NDCG@10 by **50.1%** and Recall@10 by **36.3% relative** to the strongest causal popularity baseline. Absolute top-10 hit rate is only 6.98%, and Recall@100 is worse than popularity alone; candidate coverage remains a bottleneck. The ranker uses a 200-item RRF pool and produces top 100 ranked candidates for metric computation, with top 10 served. It is not correct to attribute this lift entirely to the neural tower without a no-neural ranker ablation.

| Cohort (frozen test) | Causal popularity NDCG@10 | Two-tower NDCG@10 | Final ranker NDCG@10 |
|---|---:|---:|---:|
| Warm targets (949) | .00519 | .01509 | .00438 |
| Cold relative to model training (4,051) | .03020 | .00010 | .04615 |

The final model improved the cold cohort but worsened warm-item ranking compared with the standalone tower. The ablation with 15% ID dropout did not improve aggregate test NDCG or cold Recall@100 over no ID dropout (0.01234 versus 0.01333 cold recall); retain this negative result. The network was trained from scratch, but neither the neural component nor the final pipeline is production-grade personalization.

Artifacts: [split manifest](benchmarks/split-manifest.json), [final test](benchmarks/final-test.json), [baselines](benchmarks/baselines-test.json), [ID dropout ablation](benchmarks/id-dropout-test.json), [validation candidate-width comparison](benchmarks/ranker200-val.json), [source and checkpoint lock](benchmarks/test-lock.json).

## Training and architecture

- Global 70% train / 10% ranker / 10% validation / 10% test cutoff after positive deduplication. IDs and category vocab are masked/fitted on train; item and user history features are strictly before the prediction timestamp. The 5-core source cohort uses full-period filtering and so has survivorship/selection bias.
- Two-tower PyTorch neural net: trainable user and item ID embeddings, mean-pooled recent history, MiniLM text projection, category embedding, listed price and missing indicator, LayerNorm/GELU/dropout MLPs, 64-d L2 normalized vectors. Temperature=.08, in-batch softmax with log-Q correction, duplicate and recent known-positive masking. Train 3 epochs on 381,219 non-first training examples; early checkpoint selection by development NDCG. Separate 0% and 15% item ID dropout experiments; no pretrained recommendation weights.
- Three retrieval lanes: neural exact dot-product, MiniLM content history, and strictly causal 90/365-day item popularity. Reciprocal rank fusion (k=60) with 200 candidates selected using validation only; earlier 100-candidate experiment is saved.
- XGBoost `rank:ndcg`: 1,323 ranker-window queries with a retrieved positive, 264,600 candidate pairs, 11 features (neural/content score, historical and rolling popularity, category affinity, listed-price delta, recent vector similarity, age from first observed review, reciprocal candidate rank, warm flag).
- All test code/checkpoint hashes frozen before test; verify with `scripts/verify.py`. MLflow local experiment IDs and benchmark artifacts recorded in [mlflow-runs.json](benchmarks/mlflow-runs.json).

## Serving and performance

Exported both trained towers to ONNX, maximum absolute error <=1.2e-7 versus PyTorch on 32 examples per tower. FAISS IndexFlatIP and HNSW benchmarked on 25,585 item vectors and 1,000 validation query vectors. ANN recall below is agreement with exact vector neighbors, not recommendation relevance.

| FAISS index | ANN recall@100 | p50 ms | p99 ms |
|---|---:|---:|---:|
| Flat exact | 1.0000 | .0538 | .0659 |
| HNSW ef=32 | .8039 | .0210 | .0688 |
| HNSW ef=64 | .9389 | .0316 | .0478 |
| HNSW ef=128 | .9903 | .0525 | .0822 |

FastAPI offline replay service uses ONNX user inference, exact FAISS candidate retrieval with exact fallback under filtering, causal feature store and XGBoost. Refactored replay feature computation to an indexed temporal store and verified all 11 features match on 50 validation queries (`max_abs_error=0`). Actual loopback HTTP load test, warm model process, 100 distinct queries, 4 workers, no response cache:

| Version | Successful | Requests/s | Client p50 | Client p99 |
|---|---:|---:|---:|---:|
| Initial per-request rolling sort | 100/100 | 5.53 | 713.63 ms | 904.24 ms |
| Indexed temporal feature store | 100/100 | 64.63 | 62.44 ms | 88.37 ms |

11.7x measured throughput improvement on this local benchmark; no cloud-scale claim. Static validation replay includes precomputed causal population candidate lists; no precomputed user recommendations. [Systems results](benchmarks/systems.json), [load test](benchmarks/api-load.json), [initial load test](benchmarks/api-load-initial.json), [feature parity](benchmarks/feature-parity.json).

## Reproduce

Python 3.12+; original training used Windows Python 3.14.5 and CPU-only PyTorch 2.15.0. Commands below use Unix syntax; PowerShell use `$env:PYTHONPATH="src"` (or install editable). No raw reviews, item metadata, user identifiers or trained weights are committed. Download roughly 580 MB before preparation. Reproduced floating-point outputs may vary across platform/threading; source and original asset hashes are audited.

```sh
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export PYTHONPATH=src
python scripts/download_assets.py --data work/data --model --lock asset-lock.json
python -m recsys.data --data work/data --out work/prepared
python -m recsys.embeddings --data work/prepared --model work/data/minilm --out work/prepared/text.npy
python -m recsys.baselines --data work/prepared --output work/baselines-val.json --window val
python -m recsys.train --data work/prepared --out work/model --epochs 3 --dropout .15
python -m recsys.train --data work/prepared --out work/no-dropout --epochs 3 --dropout 0
python -m recsys.ranking --data work/prepared --model work/model --out work/ranker200 --window val --candidates 200
python -m recsys.ranking --data work/prepared --model work/model --out work/ranker200 --window test --candidates 200
python -m recsys.baselines --data work/prepared --output work/baselines-test.json --window test
python -m recsys.ablation --data work/prepared --dropout-model work/model --no-dropout-model work/no-dropout --output work/id-dropout-test.json
python -m recsys.systems --data work/prepared --model work/model --out work/serving
python scripts/verify.py
python -m unittest discover -s tests -v
```

Live local replay:

```sh
export REC_DATA=work/prepared REC_MODEL=work/model REC_SERVING=work/serving REC_RANKER=work/ranker200
uvicorn recsys.api:app --host 127.0.0.1 --port 8016
# separate terminal
python scripts/load_test.py --output work/api-load.json --requests 100 --workers 4
python scripts/log_experiments.py --benchmarks benchmarks --tracking work/mlruns --output work/mlflow-runs.json
```

`/health`, `/sample`, and `/recommend` expose only preselected replay events (not customer accounts). The positive target is never provided to the recommendation engine. V5 Docker serving configuration and a synthetic container smoke-test workflow are supplied; see current Actions status. Remote CI tests model shape, leakage guards, ranking metrics, negative masking, temporal indexing and mocked API contract, not a retraining job.

## Limitations and attribution

Data: [Amazon Reviews 2023, McAuley Lab](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), Hou et al., *Bridging Language and Items for Retrieval and Recommendation* (2024); pinned revision `2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e`. The source 5-core subset has full-period cohort bias. Item availability is proxied by first observed positive review, not real launch date; first-observation targets and users unseen at model training are excluded. Static metadata was collected in 2023, so title, category and listed price may differ historically; no claim of perfectly leakage-free historical metadata or real purchase spend. No review text, ratings-derived future metadata, raw user IDs or full source datasets are published. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) provides frozen text representations, not trained by this project. The test is one scoped dataset, not online A/B performance or an official RecSys leaderboard.
