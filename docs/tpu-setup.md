# Kaggle TPU setup and compatibility notes

## 1. Select the accelerator

In Kaggle Notebook Settings, select **TPU v5e-8** (if offered) and restart the session. Run `notebooks/Qwen_TPU_Preflight.ipynb` from the top.

## 2. What the preflight checks

- Disk and host RAM.
- JAX backend and visible TPU devices.
- PyTorch/XLA availability.
- Qwen3.6 model metadata only (no weight download).

A v5e-8 configuration should expose eight TPU devices. Each chip has its own HBM; the aggregate memory is distributed, not a single contiguous allocation.

## 3. Model compatibility is a separate gate

The original repository uses Strata on NVIDIA GPUs and a GGUF model variant. Those components are not TPU-compatible merely because the Kaggle runtime exposes TPU devices.

Before implementing inference, verify all of the following against a current, reproducible backend release:

1. Qwen3.6-35B-A3B architecture is supported on TPU.
2. MoE expert routing and required attention operators are supported.
3. The selected checkpoint format is supported. GGUF/IQ4 variants must not be assumed to work in JAX or PyTorch/XLA.
4. Eight-chip model sharding works with the exact checkpoint.
5. 256K context KV-cache allocation fits after weights, runtime buffers, and compiler memory.
6. A short local generation test passes before exposing any API.

Do not use a CUDA-only vLLM/SGLang command on TPU. TPU backend availability in an inference project does not automatically imply support for every model architecture or quantization.

## 4. Why this notebook does not download weights

The Qwen3.6 model card documents GPU serving paths; this repository does not yet contain a verified Kaggle TPU recipe for this exact architecture/checkpoint. Downloading multi-GB weights before proving backend compatibility can waste Kaggle storage, bandwidth, and session time.

The notebook therefore stops after metadata inspection. It leaves model loading and public tunnel launch disabled.

## 5. After a backend is validated

Only then should a dedicated launcher be added with:
- pinned backend and JAX/XLA versions;
- model-specific checkpoint conversion if required;
- explicit 8-chip sharding;
- context/KV-cache configuration;
- local OpenAI-compatible API;
- API-key authentication;
- Cloudflare Tunnel only after local authenticated tests pass.

Never place Kaggle tokens, Hugging Face tokens, API keys, or Cloudflare credentials in notebook outputs or GitHub.
