"""Launch vLLM, SGLang or TensorRT-LLM as an OpenAI-compatible server and wait for health.

Only flags that are stable across recent releases are generated. Anything
engine- or version-specific (DeepEP all-to-all, speculative decoding, MTP,
chunked-prefill sizes) goes in ``server.extra_args`` in the YAML config.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

from infbench.config import ServerConfig

log = logging.getLogger(__name__)


def build_command(s: ServerConfig) -> list[str]:
    if s.backend == "vllm":
        cmd = [
            "vllm", "serve", s.model,
            "--host", s.host, "--port", str(s.port),
            "--tensor-parallel-size", str(s.tp),
            "--pipeline-parallel-size", str(s.pp),
            "--data-parallel-size", str(s.dp),
            "--dtype", s.dtype,
            "--kv-cache-dtype", s.kv_cache_dtype,
            "--gpu-memory-utilization", str(s.gpu_memory_fraction),
        ]  # fmt: skip
        if s.expert_parallel:
            cmd.append("--enable-expert-parallel")
        if s.max_model_len:
            cmd += ["--max-model-len", str(s.max_model_len)]
        if s.trust_remote_code:
            cmd.append("--trust-remote-code")
    elif s.backend == "sglang":
        cmd = [
            "python", "-m", "sglang.launch_server",
            "--model-path", s.model,
            "--host", s.host, "--port", str(s.port),
            "--tp", str(s.tp),
            "--mem-fraction-static", str(s.gpu_memory_fraction),
        ]  # fmt: skip
        if s.dp > 1:
            cmd += ["--dp", str(s.dp), "--enable-dp-attention"]
        if s.kv_cache_dtype == "fp8":
            cmd += ["--kv-cache-dtype", "fp8_e4m3"]
        if s.dtype != "auto":
            cmd += ["--dtype", s.dtype]
        if s.max_model_len:
            cmd += ["--context-length", str(s.max_model_len)]
        if s.trust_remote_code:
            cmd.append("--trust-remote-code")
    else:  # trtllm
        cmd = [
            "trtllm-serve", s.model,
            "--host", s.host, "--port", str(s.port),
            "--backend", "pytorch",
            "--tp_size", str(s.tp),
            "--pp_size", str(s.pp),
        ]  # fmt: skip
        if s.expert_parallel:
            cmd += ["--ep_size", str(s.tp)]
        if s.max_model_len:
            cmd += ["--max_seq_len", str(s.max_model_len)]
        if s.trust_remote_code:
            cmd.append("--trust_remote_code")
    return cmd + list(s.extra_args)


def wait_healthy(base_url: str, timeout_s: int, proc: subprocess.Popen[bytes] | None = None) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode} before becoming healthy")
        try:
            if httpx.get(f"{base_url}/health", timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(5)
    raise TimeoutError(f"server at {base_url} not healthy after {timeout_s}s")


@contextmanager
def running_server(s: ServerConfig, log_path: Path) -> Iterator[str]:
    """Start the server (unless ``s.url`` is set), yield its base URL, always tear it down."""
    if s.url:
        wait_healthy(s.url, 60)
        yield s.url
        return
    cmd = build_command(s)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("launching: %s", " ".join(cmd))
    with log_path.open("wb") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_healthy(s.base_url, s.startup_timeout_s, proc)
            yield s.base_url
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
