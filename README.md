# Qwen3.6 on Kaggle TPU — Preflight Project

This repository is the TPU-focused adaptation of [Run-qwen3.6-35b-a3b-coding-kaggle](https://github.com/rupenkashyap99-sys/Run-qwen3.6-35b-a3b-coding-kaggle). The original NVIDIA/Strata launcher and supporting project files are retained for reference; the new TPU notebook is separate.

## Start here

Open `notebooks/Qwen_TPU_Preflight.ipynb` in Kaggle and select **TPU v5e-8** in Notebook Settings.

The notebook:
1. Checks Kaggle disk and system RAM.
2. Detects JAX TPU devices and PyTorch/XLA availability.
3. Checks whether eight TPU chips are visible.
4. Reads Qwen3.6-35B-A3B model metadata without downloading weights.
5. Stops safely unless both the inference backend and checkpoint format have been validated.

## Important compatibility status

This repository does **not** claim that the original Strata launcher, CUDA GGUF files, IQ4_NL, or the existing GPU helper script run on TPU. Hardware detection is not proof of model compatibility. A working TPU inference path still requires a backend that supports this exact Qwen3.6 architecture, its MoE operations, attention implementation, checkpoint format, and 256K context.

The TPU notebook intentionally does not download model weights or start a public tunnel. Do not enable those steps until the compatibility gates and local authenticated API test pass.

## Project layout

- `notebooks/Qwen_TPU_Preflight.ipynb` — new Kaggle TPU preflight notebook.
- `scripts/tpu_preflight.py` — reusable TPU diagnostics.
- `docs/tpu-setup.md` — setup, limitations, and next steps.
- `notebooks/legacy/Strata_Kaggle_Launcher.ipynb` and `scripts/legacy_strata_kaggle.py` — original GPU/Strata implementation retained unchanged for reference.
- `docs/legacy-strata/` — original GPU setup documentation. Original assets, license notices, test suite, and CI workflow are also retained.

## Run locally

```bash
python -m py_compile scripts/tpu_preflight.py
python scripts/tpu_preflight.py
```

The script can run on CPU-only systems and reports that TPU is unavailable; it does not install drivers or download model weights.
