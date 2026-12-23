# Local setup
Windows PowerShell / Linux, Python 3.12, uv 0.13.13. Follow the [README quick start](../README.md#bắt-đầu) and [R01 handover](r01_final_release.md). For demo inference, use `uv sync --locked --group dev --extra pipeline --extra demo`. On OneDrive add `--link-mode copy` if hardlinks fail. The `eda` extra supplies the analysis/plotting dependencies used by X02. Select tests according to [quality gates](13_quality.md).

Use `--extra neural` for the full test suite. Run `uv sync --locked --group dev --extra eda --extra pipeline --extra neural --extra demo`, followed by `uv run --locked --extra eda --extra pipeline --extra neural --extra demo pytest`. The neural extra is also required for historical model training. GPU pilot setup and evidence are in [BPR-MF](methods/bpr.md#validation-gpu-trên-shared-bundle-d03-23122026).

On Windows, if pytest cannot write its default temporary directory, use a new dedicated path such as `--basetemp artifacts/r01-pytest-tmp` (pytest clears the named directory on reuse).
Device: RTX 4050 6GB + Core 5 210H (user machine); other members hardware TBD. CPU required basic smoke. GPU only advanced models. Check PyTorch/CUDA compatibility from official docs before locking. Do not assume CUDA/driver environment from scaffold. Train sequentially, track GPU peak, batch, seed, CPU RAM.
Dependency strategy: keep bootstrap minimal, add per feature packages in PR; use optional extras for classical, neural, demo. Pin/commit lockfile changes with the relevant dependency PR; record platform-specific CUDA index. See [E01](methods/e01.md) for training and validation through the registered adapters. No credentials or .env in Git.

D03 `pipeline` extra adds SciPy to the NumPy/Pandas stack for CSR and sparse NPZ storage; no GPU/model dependencies. D03 commands and immutable artifact layout are in [data pipeline](05_data_pipeline.md). Review new dependency/lock changes with the affected PR.
