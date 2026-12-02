"""Kaggle TPU launcher helpers for vLLM TorchTPU.

The launcher is intentionally gated: Qwen3.6-35B-A3B is not currently listed as
a validated vLLM TorchTPU checkpoint, and TPU v5e is experimental.
"""
from __future__ import annotations

import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

WORK = Path("/kaggle/working")
CACHE_ROOT = WORK / "tpu-cache"
HF_HOME = CACHE_ROOT / "huggingface"
RUNTIME_CACHE = CACHE_ROOT / "runtime"
API_KEY_FILE = Path("/tmp/qwen-tpu-api-key")
SERVER_LOG = WORK / "vllm-tpu.log"
SERVER_PORT = 8080
SERVER_PROCESS: subprocess.Popen | None = None
TUNNEL_PROCESS: subprocess.Popen | None = None
TUNNEL_LOG = WORK / "cloudflared-tpu.log"


def log(message: str) -> None:
    print("[Qwen TPU] " + message, flush=True)


def run(command: list[str], *, timeout: int = 1800, check: bool = True,
        env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=timeout,
                            env=env, check=False)
    output = result.stdout or ""
    output = re.sub(r"(?i)(hf_[A-Za-z0-9]{20,}|Bearer\s+\S+)", "<redacted>", output)
    if output.strip():
        print(output[-12000:], flush=True)
    if check and result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}")
    return result


def kaggle_env(username: str, secret_name: str = "KAGGLE_API_TOKEN") -> dict[str, str]:
    if not username or username.lower().startswith("your-"):
        raise ValueError("Set KAGGLE_USERNAME in the notebook configuration cell.")
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret(secret_name).strip()
    if not token:
        raise RuntimeError(f"Kaggle Secret {secret_name} is empty.")
    config = Path("/tmp/qwen-tpu-kaggle")
    config.mkdir(parents=True, exist_ok=True)
    token_file = config / "access_token"
    token_file.write_text(token + "\n", encoding="utf-8")
    token_file.chmod(0o600)
    env = os.environ.copy()
    env.update({"KAGGLE_CONFIG_DIR": str(config), "KAGGLE_USERNAME": username})
    os.environ["KAGGLE_CONFIG_DIR"] = str(config)
    os.environ["KAGGLE_USERNAME"] = username
    return env


def hardware_summary() -> dict[str, Any]:
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "disk": shutil.disk_usage(str(WORK))._asdict() if hasattr(shutil.disk_usage(str(WORK)), "_asdict") else {},
    }
    try:
        import jax
        devices = jax.devices()
        tpus = [d for d in devices if "tpu" in (str(getattr(d, "device_kind", "")) + str(d)).lower()]
        report["jax_version"] = jax.__version__
        report["jax_backend"] = jax.default_backend()
        report["jax_devices"] = [str(d) for d in devices]
        report["tpu_devices"] = len(tpus)
    except Exception as exc:
        report["jax_error"] = repr(exc)
        report["tpu_devices"] = 0
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
        report["torch_xla_version"] = getattr(torch_xla, "__version__", "unknown")
        report["torch_xla_devices"] = xm.get_xla_supported_devices()
    except Exception as exc:
        report["torch_xla_error"] = repr(exc)
    return report


def restore_dataset_cache(username: str, slug: str, destination: Path,
                          env: dict[str, str]) -> bool:
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "qwen-tpu-cache.tar.gz"
    result = run(["kaggle", "datasets", "download", "-d", f"{username}/{slug}",
                  "-p", str(destination), "--force"], timeout=1800, check=False, env=env)
    if result.returncode:
        log(f"No downloadable cache found at {username}/{slug}; starting with an empty cache.")
        return False
    if not archive.exists():
        candidates = list(destination.glob("*.zip"))
        if candidates:
            import zipfile
            with zipfile.ZipFile(candidates[0]) as zf:
                zf.extractall(destination)
    if archive.exists():
        staging = destination / "_restore_staging"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(staging, filter="data")
        archive.unlink(missing_ok=True)
        # Cache archives contain one top-level directory (huggingface or runtime).
        children = list(staging.iterdir())
        source = children[0] if len(children) == 1 and children[0].is_dir() else staging
        destination.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            target = destination / item.name
            if item.is_dir() and not item.is_symlink():
                shutil.copytree(item, target, dirs_exist_ok=True, symlinks=True)
            else:
                if target.exists() or target.is_symlink():
                    target.unlink()
                shutil.copy2(item, target, follow_symlinks=False)
        shutil.rmtree(staging, ignore_errors=True)
        log(f"Restored cache dataset {username}/{slug} into {destination}.")
        return True
    log("Cache dataset downloaded but no expected tar archive was found.")
    return False


def save_dataset_cache(username: str, slug: str, title: str, source: Path,
                       env: dict[str, str], force: bool = False) -> bool:
    if not source.exists():
        log(f"Cache source does not exist: {source}")
        return False
    staging = WORK / f"dataset-{slug}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    archive = staging / "qwen-tpu-cache.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(source, arcname=source.name)
    metadata = {"title": title, "id": f"{username}/{slug}",
                "licenses": [{"name": "CC0-1.0"}],
                "keywords": ["qwen", "tpu", "cache"]}
    (staging / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2))
    exists = run(["kaggle", "datasets", "status", f"{username}/{slug}"],
                 timeout=60, check=False, env=env).returncode == 0
    if exists:
        if not force:
            log(f"{username}/{slug} already exists; set FORCE_UPDATE_CACHE=True to publish a new version.")
            return False
        run(["kaggle", "datasets", "version", "-p", str(staging),
             "-m", "Update Qwen TPU cache"], timeout=1800, env=env)
    else:
        run(["kaggle", "datasets", "create", "-p", str(staging)],
            timeout=1800, env=env)
    log(f"Private Kaggle cache upload submitted: {username}/{slug}")
    return True


def install_tpu_runtime() -> None:
    version = tuple(int(x) for x in platform.python_version_tuple()[:2])
    if version < (3, 12):
        raise RuntimeError(
            "vLLM TorchTPU requires Python 3.12 on a Cloud TPU VM. "
            f"This Kaggle session is Python {platform.python_version()}; refusing an incompatible install."
        )
    run([os.sys.executable, "-m", "pip", "install", "--upgrade",
         "--extra-index-url", "https://download.pytorch.org/whl/cpu",
         "vllm-torchtpu"], timeout=3600)
    run(["vllm", "--version"], timeout=120)


def start_server(model_id: str, max_model_len: int, tensor_parallel_size: int = 8,
                 hf_token: str | None = None) -> str:
    global SERVER_PROCESS
    if shutil.which("vllm") is None:
        raise RuntimeError("vLLM CLI is missing. Run the TPU runtime installation cell first.")
    api_key = secrets.token_urlsafe(32)
    API_KEY_FILE.write_text(api_key, encoding="utf-8")
    API_KEY_FILE.chmod(0o600)
    env = os.environ.copy()
    env["HF_HOME"] = str(HF_HOME)
    env["VLLM_XLA_CACHE_PATH"] = str(RUNTIME_CACHE / "xla")
    if hf_token:
        env["HF_TOKEN"] = hf_token
    command = [
        "vllm", "serve", model_id,
        "--host", "127.0.0.1", "--port", str(SERVER_PORT),
        "--api-key", api_key,
        "--tensor-parallel-size", str(tensor_parallel_size),
        "--max-model-len", str(max_model_len),
        "--dtype", "bfloat16",
    ]
    log("Starting vLLM TorchTPU. First TPU graph compilation can take several minutes.")
    log("Server command: vllm serve [MODEL] --tensor-parallel-size 8 --max-model-len " + str(max_model_len))
    SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SERVER_LOG.open("w", encoding="utf-8") as log_file:
        SERVER_PROCESS = subprocess.Popen(command, stdout=log_file,
                                          stderr=subprocess.STDOUT, env=env)
    return api_key


def wait_server(timeout_seconds: int = 1800) -> None:
    import requests
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if SERVER_PROCESS and SERVER_PROCESS.poll() is not None:
            tail = SERVER_LOG.read_text(errors="replace")[-10000:] if SERVER_LOG.exists() else ""
            raise RuntimeError("vLLM TPU server exited before becoming ready:\n" + tail)
        try:
            response = requests.get(f"http://127.0.0.1:{SERVER_PORT}/health", timeout=5)
            if response.ok:
                log("Local vLLM server health: PASS")
                return
        except Exception:
            pass
        time.sleep(5)
    tail = SERVER_LOG.read_text(errors="replace")[-10000:] if SERVER_LOG.exists() else ""
    raise TimeoutError("vLLM TPU server did not become healthy in time:\n" + tail)


def install_cloudflared() -> Path:
    binary = Path("/usr/local/bin/cloudflared")
    if binary.exists():
        return binary
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    temp = Path("/tmp/cloudflared")
    urllib.request.urlretrieve(url, temp)
    temp.chmod(0o755)
    binary.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(temp, binary)
    return binary


def start_quick_tunnel() -> str:
    global TUNNEL_PROCESS
    import requests
    binary = install_cloudflared()
    with TUNNEL_LOG.open("w", encoding="utf-8") as log_file:
        TUNNEL_PROCESS = subprocess.Popen(
            [str(binary), "tunnel", "--url", f"http://127.0.0.1:{SERVER_PORT}",
             "--no-autoupdate"],
            stdout=log_file, stderr=subprocess.STDOUT,
        )
    pattern = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if TUNNEL_LOG.exists():
            match = pattern.search(TUNNEL_LOG.read_text(errors="replace"))
            if match:
                url = match.group(0)
                try:
                    response = requests.get(url + "/health", timeout=15)
                    if response.ok:
                        log("Cloudflare Quick Tunnel is reachable.")
                        return url
                except Exception:
                    return url
        if TUNNEL_PROCESS.poll() is not None:
            break
        time.sleep(2)
    tail = TUNNEL_LOG.read_text(errors="replace")[-5000:] if TUNNEL_LOG.exists() else ""
    raise RuntimeError("Could not establish Cloudflare Quick Tunnel:\n" + tail)


def verify_endpoint(url: str, model_id: str) -> None:
    import requests
    api_key = API_KEY_FILE.read_text(encoding="utf-8").strip()
    no_auth = requests.get(url.rstrip("/") + "/v1/models", timeout=30)
    if no_auth.status_code not in (401, 403):
        raise RuntimeError(f"API-key protection check failed: unauthenticated HTTP {no_auth.status_code}")
    headers = {"Authorization": f"Bearer {api_key}"}
    models = requests.get(url.rstrip("/") + "/v1/models", headers=headers, timeout=60)
    models.raise_for_status()
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply with exactly: TPU API OK"}],
        "max_tokens": 16,
    }
    completion = requests.post(url.rstrip("/") + "/v1/chat/completions",
                               headers=headers, json=body, timeout=600)
    completion.raise_for_status()
    log("Unauthenticated rejection: PASS")
    log("Authenticated /v1/models: PASS")
    log("Authenticated chat completion: PASS")
    log("Completion response: " + json.dumps(completion.json())[:1500])


def show_api_key() -> None:
    if not API_KEY_FILE.exists():
        raise RuntimeError("API key is not created yet. Start the server first.")
    print("Copy this key into your local OpenCode secret file. Do not commit or share it:")
    print(API_KEY_FILE.read_text(encoding="utf-8"))


def opencode_snippet(base_url: str, model_id: str) -> str:
    return json.dumps({
        "tpu-qwen": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Qwen3.6 TPU (Kaggle)",
            "options": {"baseURL": base_url.rstrip("/") + "/v1",
                        "apiKey": "{env:QWEN_TPU_API_KEY}"},
            "models": {model_id: {"name": model_id,
                                  "limit": {"context": 8192, "output": 2048}}}
        }
    }, indent=2)


def monitor(hours: int = 6, interval: int = 60) -> None:
    import requests
    deadline = time.monotonic() + hours * 3600
    while time.monotonic() < deadline:
        try:
            response = requests.get(f"http://127.0.0.1:{SERVER_PORT}/health", timeout=10)
            state = "HEALTHY" if response.ok else f"HTTP {response.status_code}"
        except Exception as exc:
            state = "ERROR " + str(exc)[:180]
        remaining = max(0, int(deadline - time.monotonic()))
        log(f"{state} | {remaining//3600:02d}:{(remaining%3600)//60:02d}:{remaining%60:02d} remaining")
        time.sleep(interval)


def stop_services() -> None:
    for process in (TUNNEL_PROCESS, SERVER_PROCESS):
        if process and process.poll() is None:
            process.terminate()
