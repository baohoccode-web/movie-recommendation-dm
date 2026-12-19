# notebooks

EDA and analysis notebooks; reusable logic belongs in src.

- `ml1m_d02.ipynb` runs the reusable MovieLens 1M EDA package and presents aggregate results only. Requires a validated D01 manifest and the `eda` extra.

From repository root:

```bash
uv sync --group dev --extra eda
uv run --extra eda python -m nbconvert --to notebook --execute notebooks/ml1m_d02.ipynb --output ml1m_d02.executed.ipynb --output-dir artifacts/d02_notebook --ExecutePreprocessor.timeout=300
```

Notebook execution writes regenerated aggregate reports and the executed notebook to ignored `artifacts/d02_notebook/`. The tracked-source notebook is output-free. See [D02 report](../reports/d02_ml1m.md).
