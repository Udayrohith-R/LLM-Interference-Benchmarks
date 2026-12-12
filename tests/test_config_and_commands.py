from pathlib import Path

import pytest
from pydantic import ValidationError

from infbench.catalog import fits
from infbench.config import BenchConfig, ServerConfig, WorkloadConfig
from infbench.servers import build_command

CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_shipped_config_validates_and_builds(path):
    cfg = BenchConfig.from_yaml(path)
    cmd = build_command(cfg.server)
    assert cfg.server.model in cmd


def test_vllm_flags():
    cmd = build_command(ServerConfig(backend="vllm", model="m", tp=8, kv_cache_dtype="fp8", trust_remote_code=True))
    assert cmd[:3] == ["vllm", "serve", "m"]
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "8"
    assert "--enable-expert-parallel" in cmd and "--trust-remote-code" in cmd
    assert cmd[cmd.index("--kv-cache-dtype") + 1] == "fp8"


def test_sglang_dp_attention_and_fp8_kv():
    cmd = build_command(ServerConfig(backend="sglang", model="m", tp=8, dp=8, kv_cache_dtype="fp8"))
    assert "--enable-dp-attention" in cmd
    assert cmd[cmd.index("--kv-cache-dtype") + 1] == "fp8_e4m3"


def test_trtllm_expert_parallel_and_extra_args():
    cmd = build_command(ServerConfig(backend="trtllm", model="m", tp=8, extra_args=["--max_batch_size", "256"]))
    assert cmd[cmd.index("--ep_size") + 1] == "8"
    assert cmd[-2:] == ["--max_batch_size", "256"]


def test_sharegpt_requires_path():
    with pytest.raises(ValidationError):
        WorkloadConfig(dataset="sharegpt")


def test_fits_arithmetic():
    ok, _ = fits("deepseek-v3", "fp8", "h200", 8)
    assert ok
    ok, msg = fits("kimi-k2", "bf16", "h100", 8)
    assert not ok and "does NOT fit" in msg
