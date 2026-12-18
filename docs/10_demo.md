# Demo plan (Streamlit, proposed)
1. Dashboard: reviewed EDA aggregate, rating/genre/popularity plots.
2. Recommendation: pick existing anonymized user ID, history as-of, choose available model, K=5/10/20, list unseen movies, scores with model-dependent units. No demographics, no rating after cutoff used for historical demo.
3. Compare: metrics read from validated manifests, protocol + datasets + cutoffs visible. Distinguish ML1M vs ML20M. No fake curves.
4. Explanation: ItemCF similarities, content genres, FP rule support/confidence/lift; BPR/EASE/LightGCN show method summary or honest limited explanation, no fabricated causal claims.
Load trained artifact once; cache by manifest fingerprint; no training at click time. If no artifact, show not trained; allow baseline only after trained on real input. Demo will be offline/local. User cold-start preferences optional, not a hard requirement.
