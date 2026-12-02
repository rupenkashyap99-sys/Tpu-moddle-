# Qwen3.6 on Kaggle TPU — vLLM TorchTPU Launcher

This repository adapts the workflow of [Run-qwen3.6-35b-a3b-coding-kaggle](https://github.com/rupenkashyap99-sys/Run-qwen3.6-35b-a3b-coding-kaggle) for Kaggle TPU. The NVIDIA Strata/GGUF path is retained under legacy paths; the TPU notebook uses the vLLM TorchTPU backend.

## Start here

Open [`notebooks/Qwen_TPU_Preflight.ipynb`](notebooks/Qwen_TPU_Preflight.ipynb) in Kaggle and select TPU v5e-8 if available.

## Workflow

The notebook includes:
- Kaggle Secrets and credentials
- private model/runtime cache restore and save
- TPU and Python preflight
- vLLM TorchTPU installation
- model launch with tensor parallelism across eight TPU devices
- authenticated OpenAI-compatible API
- Cloudflare Quick Tunnel
- API security and generation checks
- OpenCode provider snippet
- optional six-hour health monitor

## Important compatibility warning

The TPU backend is **vLLM TorchTPU**, not Strata or CUDA/GGUF. The official backend installation requires Python 3.12 on a Cloud TPU VM; TPU v5e is marked experimental. Its current validation table lists Qwen3.5-35B-A3B-FP8, but does **not** list Qwen3.6-35B-A3B as a validated checkpoint.

For safety, `ALLOW_UNVALIDATED_MODEL = False` by default. The notebook stops before model download unless you explicitly enable an experimental attempt. This does not guarantee that the model will load. Kaggle's Python/runtime may also fail the Python 3.12/Cloud TPU VM requirement.

The 256K value is a context target, not a proven usable context. The initial `MAX_MODEL_LEN` is 8192 and should only be raised after a successful run.

See [docs/tpu-setup.md](docs/tpu-setup.md) for details and official backend references.

## Project layout

- `notebooks/Qwen_TPU_Preflight.ipynb` — full TPU launcher workflow.
- `scripts/tpu_kaggle.py` — TPU server, cache, Cloudflare and API helpers.
- `scripts/tpu_preflight.py` — diagnostics.
- `notebooks/legacy/` and `scripts/legacy_strata_kaggle.py` — original NVIDIA/Strata assets retained for reference.

## Syntax check

```bash
python -m py_compile scripts/tpu_kaggle.py scripts/tpu_preflight.py
```
