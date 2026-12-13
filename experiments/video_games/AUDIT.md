# Technical audit

## What the experiment estimates

The task predicts a reviewer's first distinct positive catalog item in a future window from a fixed end-of-2021 profile. A positive is a rating of at least four stars. This is a proxy for preference, with unknown exposure and missing negatives. It cannot establish sales lift. The same reviewer can appear in several windows. This is a temporal split, with no claim of user disjointness.

1. Stream all Video Games 0-core ratings in 200,000-row chunks. Keep positives from 2018 onward, stable sort by UTC milliseconds, and retain the first positive per reviewer and parent ASIN. This leaves 1,732,547 observations before catalog filtering. Ties preserve file order.
2. Select the 4,000 most frequent products before January 2022 using pandas value counts. Restrict every window to them. This produces 1,093,853 interactions including 937,086 training events for 744,766 users. The restriction favors head items and excludes new products. Title metadata comes from a later snapshot. Only titles enter the text representation, avoiding rating summaries and counts from that snapshot. Historical title edits remain a possible source of look-ahead.
3. Fit retrieval on 2018–2021. For each noninitial event use up to five preceding positives, yielding 192,320 targets. There is no minimum activity filter based on future behavior. No 2022 or 2023 behavior updates profiles, popularity, embeddings or recency. Previously seen products are filtered. This creates deliberately stale profiles.
4. Take the first eligible target per reviewer per window. Sample without replacement with pandas random state 42 separately by presence in training. For January–June 2022 cap warm queries at 10,000. All 8,765 qualified. Fit LambdaMART on the 1,907 lists containing the target. All-zero groups supply no preference pairs. Never inject the target. Retrieval misses remain in validation and test denominators.
5. In July–December 2022 and independently in 2023 through dataset end, cap each cohort at 2,000. These equal-sized samples do not estimate the traffic mix. The deployment choice between tower and reranked tower used warm validation NDCG@10 (.02254 vs .04452). The 2023 results are a single holdout, with no test-driven parameter search. Cold means absent at the training cutoff, including users who became active in 2022.

## Models and failure analysis

- BPR learns 32-dimensional factors with uniform negatives, discarding known positives. Its final minibatch loss fell substantially, yet test Recall@10 was .0085. Many profiles contain only one event. The high coverage and low hit rate suggest weak generalization. The loss log alone cannot establish convergence.
- The two towers combine item embeddings with 64-dimensional latent semantic title vectors from TF-IDF unigrams and bigrams plus truncated SVD. A training-only reviewer embedding supplements pooled history. At inference every query uses the zero ID vector to match the anonymous API. This mismatch may hurt known users. An ID-dropout ablation would quantify it.
- In-batch negatives follow the empirical next-target distribution. Subtract log Q per candidate from temperature-scaled cosine logits and mask duplicate targets and the five visible history items. Earlier positives can still become false negatives. FAISS searches an inner-product HNSW index over normalized vectors. Approximate search recall versus exact search remains unmeasured.
- Removing title vectors lowered warm NDCG@10 from .02134 to .01976. The full tower still lost to decayed popularity (.02549). The ranker combines neural scores, maximum and mean history-title similarity, history length, counts, 90-day half-life popularity and days since last positive. Its improvement costs exposure breadth. A future validation study should consider a coverage constraint and candidate blending.
- One relevant item makes recall a hit rate. NDCG uses reciprocal log2 of rank plus one, MRR uses reciprocal rank, and both assign zero after ten. Diversity is mean pairwise cosine distance between title vectors. Popularity bias is reported as mean training count per exposure, which does not measure fairness. New users all see the same decay list, covering only ten products. No user-level confidence intervals or multiple-seed robustness claims are made.

## Operational evidence

The CPU run used one OpenMP and OpenBLAS thread each on a two-CPU-quota Linux worker. After twenty warmups, 500 sequential warm in-process requests measured 0.543 ms median, 0.692 ms p95 and 1,778 requests/s from the reciprocal mean. These exclude HTTP, Redis, startup, concurrency and network costs. The service returned ranked products over HTTP and a repeated request incremented the Redis hit counter. Five local pytest checks passed. MLflow recorded separate validation and test runs.

The first Docker build failed certificate verification. Passing the host trust bundle as a BuildKit secret succeeded. The local rootless Docker VFS driver exhausted the 7.9 GB filesystem creating another image copy for Compose. The local Compose launch remains unverified. Run on a larger host with overlay storage. Before external deployment add authentication, rate limits, artifact provenance checks, monitoring and load testing. Refit on rolling windows and evaluate a separate new-product cohort before claiming general cold-start support.

## Résumé bullets

- Trained PyTorch two-tower retrieval on 192,320 next-item examples drawn from 937,086 Amazon Video Games interactions across 4,000 products.
- Raised warm Recall@10 from 4.30% to 7.20% with XGBoost reranking on 2,000 held-out queries, while catalog coverage fell from 17.78% to 8.85%.
- Benchmarked FAISS and XGBoost at 0.692 ms p95 over 500 sequential in-process CPU requests, excluding HTTP and caching.
