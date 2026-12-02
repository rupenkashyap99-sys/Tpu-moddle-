# Qwen3.6 on Kaggle TPU — vLLM TorchTPU Launcher

This repository adapts the workflow of [Run-qwen3.6-35b-a3b-coding-kaggle](https://github.com/rupenkashyap99-sys/Run-qwen3.6-35b-a3b-coding-kaggle) for Kaggle TPU. The NVIDIA Strata/GGUF path is retained under legacy paths; the TPU notebook uses the vLLM TorchTPU backend.

## Import and open in Kaggle

[![Open Kaggle Notebooks](https://img.shields.io/badge/Open%20Kaggle-Import%20Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/new?EditorType=0)

**Notebook file:** [Qwen_TPU_Preflight.ipynb](https://github.com/rupenkashyap99-sys/Tpu-moddle-/blob/main/notebooks/Qwen_TPU_Preflight.ipynb)

**Raw notebook URL (copy it using the code block's Copy button, then paste into Kaggle's Import Notebook → Link option):**

```text
https://raw.githubusercontent.com/rupenkashyap99-sys/Tpu-moddle-/main/notebooks/Qwen_TPU_Preflight.ipynb
```

1. Tap **Open Kaggle** above and sign in.
2. In the new notebook editor, open **File → Import Notebook**.
3. Choose the **Link** tab, paste the raw notebook URL above, and select **Import**.
4. In **Session options**, select **TPU v5e-8** if available and enable Internet.
5. Add the required Kaggle Secret `KAGGLE_API_TOKEN`; add `HF_TOKEN` only if the model repository requires it.
6. Review the compatibility warning and notebook configuration before running cells.

## Workflow

The notebook includes:
- Kaggle Secrets and credentials
- private model/runtime cache restore and save
- TPU and Python preflight
- vLLM TorchTPU installation
- model launch with tensor parallelism across eight TPU devices
- authenticated OpenAI-compatible API
- Cloudflare Quick Tunnel and public HTTPS endpoint
- API security and generation checks
- OpenCode/Buddy provider snippet and API-key display
- Stop-services cell to shut down the server and tunnel when finished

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
