# Architecture and model flow

```mermaid
flowchart TD
 A[Versioned data and metadata] --> B[Chronological or per-user split]
 B --> C[Training-only features and negative candidates]
 C --> D[Popularity / EASE / ALS / LightGCN]
 C --> E[Two tower / SASRec sequential Transformer]
 C --> F[MiniLM semantic features]
 D --> G[Candidate union]
 E --> G
 F --> G
 G --> H[XGBoost reranking]
 H --> I[Frozen evaluation]
 E --> J[ONNX export and parity check]
 J --> K[FastAPI request]
 K --> L{Known history?}
 L -->|Yes| M[ONNX logits]
 L -->|No| N[Popularity]
 M --> O[Filter consumed / unavailable items]
 N --> O
 O --> P[Top K IDs, titles and scores]
```

The evaluation pipeline measures full-catalog ranking where specified; cold-item retrieval explicitly narrows the catalog. V5's served path is standalone tuned SASRec. Hybrid reranking, cold adaptation and strict recency are independently evaluated research paths, not parts of the served API. Refer to the [README](../README.md) for experiment scopes and the numbered [ADRs](adr/) for design decisions.

## Verification
Source hashes are frozen per version, held-out cohorts excluded from tuning, and matched models compared by paired bootstrap intervals. API integration tests exercise filtering and fallback independently of the real-data benchmark.
