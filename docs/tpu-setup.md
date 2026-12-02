# Kaggle TPU setup — vLLM TorchTPU launcher

## Workflow

Open `notebooks/Qwen_TPU_Preflight.ipynb` in Kaggle and select **TPU v5e-8** (if available). Enable Internet and add a Kaggle API token as the notebook Secret `KAGGLE_API_TOKEN`. Add `HF_TOKEN` only if the model repository requires it.

The notebook follows the original GPU launcher's workflow, with the TPU runtime changed to **vLLM TorchTPU**:

1. Read Kaggle credentials securely and inspect hardware.
2. Restore separate private model/runtime cache datasets.
3. Check Python and TPU availability.
4. Install vLLM TorchTPU.
5. Review the model compatibility gate.
6. Start an authenticated OpenAI-compatible vLLM server.
7. Start a Cloudflare Quick Tunnel.
8. Verify unauthenticated requests are rejected, authenticated `/v1/models` works, and a chat completion succeeds.
9. Save private model/runtime caches.
10. Print OpenCode provider configuration and allow secure API-key display.
11. Optionally monitor health for six hours.

## Compatibility status — read before enabling the model

The backend is **vLLM TorchTPU** (not NVIDIA Strata/GGUF). Its official installation currently requires **Python 3.12 on a Cloud TPU VM**. TPU v5e/v5p are marked experimental by the project. The current supported-model table validates `Qwen/Qwen3.5-35B-A3B-FP8`; it does not list `Qwen/Qwen3.6-35B-A3B` as a validated checkpoint.

Therefore:
- The notebook checks the actual Python version and TPU device count before installing or downloading.
- `ALLOW_UNVALIDATED_MODEL = False` by default. It deliberately stops before model download until you explicitly opt into an experimental attempt.
- Enabling that flag is **not** a compatibility guarantee. Model architecture, attention/GDN kernels, MoE routing, checkpoint format, TPU v5e support, and memory still need runtime validation.
- `TARGET_CONTEXT = 262144` is a target only. The first server attempt uses `MAX_MODEL_LEN = 8192`; raise it only after successful load/generation and memory checks. A 256K context is not established.
- Kaggle's hosted TPU environment may not satisfy the Cloud TPU VM/Python 3.12 installation requirements. If the version gate fails, the notebook stops rather than installing an incompatible stack.

Official references:
- vLLM TorchTPU install and hardware status: https://github.com/vllm-project/vllm-torchtpu
- Validated models/features: https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/supported_models/
- Qwen3.6 model recipe (GPU-targeted recipe): https://github.com/vllm-project/recipes/blob/main/models/Qwen/Qwen3.6-35B-A3B.yaml

## Cache datasets

The notebook uses separate private Kaggle datasets:
- `<username>/qwen36-tpu-model-cache`
- `<username>/qwen36-tpu-runtime-cache`

The Kaggle CLI creates datasets private unless explicitly made public. Never upload API keys, Kaggle tokens, or Cloudflare credentials.

## Cloudflare and OpenCode

Cloudflare Quick Tunnel provides a temporary HTTPS route to the local API. It does not host the model, add TPU compute, or keep Kaggle sessions alive. The URL changes when the tunnel restarts.

The API key is generated locally and stored in `/tmp/qwen-tpu-api-key` with restricted permissions. The dedicated notebook cell displays it only when you choose to run that cell. Keep it private.

## Run helper syntax check

```bash
python -m py_compile scripts/tpu_kaggle.py scripts/tpu_preflight.py
```
