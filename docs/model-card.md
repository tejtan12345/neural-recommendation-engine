# Model card � V5

**Intended use:** educational offline recommendation research; arbitrary MovieLens history local demo. Standalone SASRec is the API model; XGBoost hybrid is an offline experiment.

**Training:** MovieLens 1M, V4 checkpoint warm start; Optuna grid selected on 2,000 development queries. Hybrid ranking trained with validation users; evaluated on 768 previously unassessed users.

**Measured quality:** standalone Recall@10 20.31%, NDCG@10 0.11180; hybrid 22.27%, 0.11695. Matched standalone improvement over V4 has positive paired confidence interval. Hybrid increment is inconclusive. Cold item and global temporal shift remain weak.

**Risks:** interaction history can reflect popularity and selection bias. Conventional MovieLens splits may leak future events across users. No demographic fairness audit, online A/B test, or scale-out production claim. No commercial use authorization implied. Source data and weights are not distributed.
