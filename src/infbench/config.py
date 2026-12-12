"""Benchmark configuration (Pydantic v2). One YAML file = one server + one workload sweep."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

Backend = Literal["vllm", "sglang", "trtllm"]


class ServerConfig(BaseModel):
    """How to launch the inference server. Parallelism maps to each engine's own flags."""

    backend: Backend
    model: str = Field(description="Hugging Face repo or local path")
    tp: int = Field(8, ge=1, description="tensor parallel")
    pp: int = Field(1, ge=1, description="pipeline parallel")
    dp: int = Field(1, ge=1, description="data parallel (attention DP for MLA models)")
    expert_parallel: bool = Field(True, description="shard MoE experts across GPUs")
    dtype: Literal["auto", "bfloat16"] = "auto"
    kv_cache_dtype: Literal["auto", "fp8"] = "auto"
    max_model_len: int | None = None
    gpu_memory_fraction: float = Field(0.90, gt=0, le=1)
    trust_remote_code: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    startup_timeout_s: int = 3600
    extra_args: list[str] = Field(default_factory=list, description="passed through verbatim")
    url: str | None = Field(None, description="benchmark an already-running server instead of launching one")

    @property
    def num_gpus(self) -> int:
        return self.tp * self.pp * (self.dp if self.backend == "vllm" else 1)

    @property
    def base_url(self) -> str:
        return self.url or f"http://{self.host}:{self.port}"


class SLO(BaseModel):
    """Service-level objective used for goodput: a request counts only if it meets both."""

    ttft_ms: float = 2000.0
    tpot_ms: float = 50.0


class WorkloadConfig(BaseModel):
    dataset: Literal["random", "sharegpt"] = "random"
    dataset_path: str | None = None
    input_len: int = Field(2048, ge=1)
    output_len: int = Field(512, ge=1)
    num_prompts: int = Field(512, ge=1)
    concurrency: list[int] = Field(default_factory=lambda: [1, 8, 32, 64, 128, 256])
    request_rate: float | None = Field(None, description="Poisson arrivals/s; None = closed loop at `concurrency`")
    ignore_eos: bool = True
    seed: int = 0
    slo: SLO = Field(default_factory=SLO)

    @model_validator(mode="after")
    def _check(self) -> WorkloadConfig:
        if self.dataset == "sharegpt" and not self.dataset_path:
            raise ValueError("dataset_path is required for sharegpt")
        if not self.concurrency or min(self.concurrency) < 1:
            raise ValueError("concurrency must be a non-empty list of positive ints")
        return self


class BenchConfig(BaseModel):
    name: str
    hardware: str = Field(description="e.g. '8x H200 141GB'")
    server: ServerConfig
    workload: WorkloadConfig = Field(default_factory=lambda: WorkloadConfig.model_validate({}))
    output_dir: str = "results"

    @classmethod
    def from_yaml(cls, path: str | Path) -> BenchConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))
