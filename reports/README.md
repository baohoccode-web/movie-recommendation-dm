# reports

Aggregate results and final reports for review.

- [D02 MovieLens 1M EDA report](d02_ml1m.md) — approved by TV1, preserved at commit `9fa148eafc82d9a55e4d2e54d8ed719888c4e433`.
- [Measured aggregate summary](d02_ml1m_summary.json) and [research figures](figures/d02_ml1m/).
- [D02 final review and protocol readiness](d02_protocol_readiness.md) and [computed audit JSON](d02_protocol_readiness.json) — approved by TV1.
- [D03 unified preprocessing pipeline](d03_pipeline.md), [primary aggregate manifest/report](d03_ml1m_primary.json) and [development sensitivity report](d03_ml1m_sensitivity.json) — approved by TV1, commit `c851da4c48962ad41e9589e60fdd818bae24992a`.
- [D04 integration readiness](d04_integration_readiness.md) and [computed contract smoke checks](d04_contract_checks.json) — pending D04 acceptance and TV2/TV3 review.

The reviewed D02 JSON reports are pinned evidence for D03. To rerun exploration on the current branch, use `uv run --extra eda python -m movie_rec.data.eda_cli --output artifacts/d02_replay`; exact D02 provenance is available on the D02 branch. Model benchmarks have not run.
