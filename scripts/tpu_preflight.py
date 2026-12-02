"""Safe Kaggle TPU preflight checks for the Qwen3.6 project.

This module deliberately performs diagnostics only. It does not assume that
CUDA/GGUF/Strata support transfers to TPU and does not download model weights.
"""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any


def gib(value: int) -> float:
    return round(value / (1024**3), 2)


def disk_summary(path: str = "/kaggle/working") -> dict[str, float]:
    target = Path(path) if Path(path).exists() else Path("/")
    total, used, free = shutil.disk_usage(target)
    return {"path": str(target), "total_gib": gib(total), "used_gib": gib(used), "free_gib": gib(free)}


def ram_summary() -> dict[str, float] | None:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"total_gib": gib(vm.total), "available_gib": gib(vm.available)}
    except Exception:
        return None


def jax_summary() -> dict[str, Any]:
    try:
        import jax
        devices = jax.devices()
        tpus = [d for d in devices if "tpu" in (str(getattr(d, "device_kind", "")) + str(d)).lower()]
        return {
            "jax_version": getattr(jax, "__version__", "unknown"),
            "backend": jax.default_backend(),
            "devices": [str(d) for d in devices],
            "tpu_count": len(tpus),
            "tpu_kind": [str(getattr(d, "device_kind", "unknown")) for d in tpus],
        }
    except Exception as exc:
        return {"error": repr(exc), "tpu_count": 0}


def torch_xla_summary() -> dict[str, Any]:
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
        return {
            "torch_xla_version": getattr(torch_xla, "__version__", "unknown"),
            "devices": xm.get_xla_supported_devices(),
        }
    except Exception as exc:
        return {"error": repr(exc)}


def main() -> int:
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "disk": disk_summary(),
        "ram": ram_summary(),
        "jax": jax_summary(),
        "torch_xla": torch_xla_summary(),
        "nvidia_smi": shutil.which("nvidia-smi"),
    }
    if report["nvidia_smi"]:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True, capture_output=True, timeout=15, check=False,
            )
            report["nvidia_gpus"] = result.stdout.strip().splitlines()
        except Exception as exc:
            report["nvidia_gpu_error"] = repr(exc)
    print(json.dumps(report, indent=2))
    count = report["jax"].get("tpu_count", 0)
    if count != 8:
        print(f"WARNING: expected 8 TPU devices for v5e-8; detected {count}.")
        return 2
    print("TPU v5e-8 device detection: PASS")
    print("NOTE: model/backend/checkpoint compatibility is NOT established by device detection.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
