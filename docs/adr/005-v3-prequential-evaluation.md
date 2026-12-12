# ADR 005 — Prequential graph experiments and independent data

Maintain the V1/V2 locks; reserve disjoint test users, train strictly before each chronological window, compare static and refreshed models on identical queries, and include zero-history users. MovieLens tests generalization but uses a distinct evaluation cohort and content metadata. Publish all negative results; retain V2 serving rather than promoting weaker V3 models. A small Optuna grid is a bounded search, not comprehensive optimization.
