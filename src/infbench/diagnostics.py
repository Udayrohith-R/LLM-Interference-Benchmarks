"""Checks on configs before a run and on results after it.

Each check returns plain-language findings. They never fail a run; they are
written into the result file and printed, so a suspicious number is flagged
next to the number itself.
"""

from __future__ import annotations

from typing import Any

from infbench.catalog import BYTES_PER_PARAM, find_gpu, find_model
from infbench.config import BenchConfig
from infbench.roofline import decode_roofline, kv_cache_gb

SPEC_DECODE_MARKERS = ("speculative", "eagle", "mtp", "draft")


def _precision(cfg: BenchConfig) -> str:
    """Weight precision for the roofline: FP8 checkpoints unless BF16 is requested."""
    return "bf16" if cfg.server.dtype == "bfloat16" else "fp8"


def _kv_layout(cfg: BenchConfig, attention: str) -> tuple[float, int]:
    kv_bytes = 1.0 if cfg.server.kv_cache_dtype == "fp8" else 2.0
    dp_attention = cfg.server.backend == "sglang" and cfg.server.dp > 1
    replicas = cfg.server.tp if attention == "mla" and not dp_attention else 1
    return kv_bytes, replicas


def lint_config(cfg: BenchConfig) -> list[str]:
    """Problems visible before anything is launched."""
    w, s = cfg.workload, cfg.server
    findings: list[str] = []
    args = " ".join(s.extra_args).lower()
    if w.dataset == "random" and any(m in args for m in SPEC_DECODE_MARKERS):
        findings.append(
            "Speculative decoding on the random workload: draft acceptance collapses on random tokens, so it "
            "will lower throughput. Use dataset: sharegpt to measure speculative decoding."
        )
    if s.backend == "trtllm" and s.kv_cache_dtype == "fp8" and "--extra_llm_api_options" not in args:
        findings.append(
            "kv_cache_dtype: fp8 is not passed to trtllm-serve by flag; set kv_cache_config.dtype in a YAML given "
            "via extra_args: [--extra_llm_api_options, <file>]."
        )
    spec, hw = find_model(s.model), find_gpu(cfg.hardware)
    if spec is None or hw is None:
        return findings
    gpu, n = hw
    hbm_gb = gpu.hbm_gib * n * 2**30 / 1e9 * s.gpu_memory_fraction
    weights_gb = spec.total_params_b * BYTES_PER_PARAM[_precision(cfg)]
    kv_bytes, replicas = _kv_layout(cfg, spec.attention)
    kv_gb = kv_cache_gb(spec, max(w.concurrency), w.input_len + w.output_len, kv_bytes, replicas)
    if weights_gb > hbm_gb:
        findings.append(f"Weights ({weights_gb:,.0f} GB) exceed usable HBM ({hbm_gb:,.0f} GB) on {cfg.hardware}.")
    elif kv_gb and weights_gb + kv_gb > hbm_gb:
        hint = " Enable kv_cache_dtype: fp8." if s.kv_cache_dtype != "fp8" else ""
        findings.append(
            f"KV for {max(w.concurrency)} sequences of {w.input_len + w.output_len} tokens needs {kv_gb:,.0f} GB "
            f"but only {hbm_gb - weights_gb:,.0f} GB is left after weights: expect preemption at the top "
            f"concurrency.{hint}"
        )
    return findings


def check_run(cfg: BenchConfig, concurrency: int, metrics: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    """Compare one concurrency level against the decode roofline and known failure signatures."""
    findings: list[str] = []
    ttft = metrics["ttft_ms"]
    if ttft["p50"] and ttft["p99"] > 4 * ttft["p50"]:
        findings.append(
            f"TTFT p99 ({ttft['p99']:,.0f} ms) is over 4x p50 ({ttft['p50']:,.0f} ms): prefill is stalling decode "
            "(max batched tokens too high) or KV headroom is causing preemption and recompute."
        )
    if cfg.workload.dataset == "random" and ttft["p50"] and ttft["p50"] < 80:
        findings.append(
            f"TTFT p50 of {ttft['p50']:.0f} ms on random prompts is suspiciously low: check for a prefix-cache "
            "hit, since every request should have a distinct prefix."
        )

    spec, hw = find_model(cfg.server.model), find_gpu(cfg.hardware)
    if spec is None or hw is None or not spec.routed_experts:
        return None, findings
    gpu, n = hw
    w = cfg.workload
    kv_bytes, replicas = _kv_layout(cfg, spec.attention)
    roof = decode_roofline(
        spec,
        gpu,
        n,
        concurrency,
        precision=_precision(cfg),
        context_tokens=w.input_len + w.output_len // 2,
        kv_dtype_bytes=kv_bytes,
        kv_replicas=replicas,
    )
    measured = metrics["output_throughput_tok_s"]
    if measured and measured < 0.7 * roof.output_tok_s_floor:
        findings.append(
            f"Output throughput {measured:,.0f} tok/s is more than 30% below the roofline floor "
            f"({roof.output_tok_s_floor:,.0f} tok/s): check that CUDA graphs are on, that DeepEP is not falling "
            "back to NCCL over PCIe, that the fused MoE kernel is in use, and that tokenization or HTTP handling "
            "is not CPU-bound."
        )
    summary = {
        "expert_hit_rate": round(roof.expert_hit_rate, 4),
        "weight_gb_per_step": round(roof.weight_gb_per_step, 1),
        "kv_gb_per_step": round(roof.kv_gb_per_step, 1),
        "tpot_floor_ms": round(roof.tpot_floor_ms, 2),
        "tpot_ms_range": [round(x, 2) for x in roof.tpot_ms],
        "output_tok_s_range": [round(x) for x in roof.output_tok_s],
    }
    return summary, findings
