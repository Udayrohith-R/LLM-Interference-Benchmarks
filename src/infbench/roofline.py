"""Decode roofline for MoE serving: what HBM bandwidth allows at a given concurrency.

At concurrency ``c`` each decode step routes ``c`` tokens. A routed expert is
read from HBM if at least one token picks it, which under uniform routing
happens with probability ``1 - (1 - k/E)^c``. Large batches therefore stream
most of the model's weights every step, not just the active parameters, and
aggregate HBM bandwidth bounds time per output token.

Routed-expert parameters are derived from the headline sizes:
``active = dense + (k/E) * routed`` and ``total = dense + routed`` give
``routed = (total - active) / (1 - k/E)``.
"""

from __future__ import annotations

from dataclasses import dataclass

from infbench.catalog import BYTES_PER_PARAM, GPU, ModelSpec

# Achieved share of peak HBM bandwidth on tuned MoE serving stacks, after expert
# dispatch, collectives, router work and interleaved prefill.
DEFAULT_EFFICIENCY = (0.55, 0.68)


def expert_hit_rate(concurrency: int, routed_experts: int, experts_per_token: int) -> float:
    """Probability that a given routed expert is read in one decode step."""
    return 1.0 - (1.0 - experts_per_token / routed_experts) ** concurrency


def routed_params_b(spec: ModelSpec) -> float:
    if not (spec.routed_experts and spec.experts_per_token and spec.active_params_b):
        raise ValueError(f"{spec.key}: need routed_experts, experts_per_token and active_params_b")
    return (spec.total_params_b - spec.active_params_b) / (1 - spec.experts_per_token / spec.routed_experts)


@dataclass(frozen=True)
class DecodeRoofline:
    model: str
    precision: str
    concurrency: int
    num_gpus: int
    expert_hit_rate: float
    weight_gb_per_step: float
    kv_gb_per_step: float
    tpot_floor_ms: float  # at 100% of peak HBM bandwidth
    tpot_ms: tuple[float, float]  # (best, worst) at the efficiency range
    output_tok_s: tuple[float, float]  # (worst, best)

    @property
    def output_tok_s_floor(self) -> float:
        """Measured throughput well below this points to a misconfigured stack."""
        return self.output_tok_s[0]


def decode_roofline(
    spec: ModelSpec,
    gpu: GPU,
    num_gpus: int,
    concurrency: int,
    precision: str = "fp8",
    context_tokens: int = 0,
    kv_dtype_bytes: float = 2.0,
    kv_replicas: int = 1,
    efficiency: tuple[float, float] = DEFAULT_EFFICIENCY,
) -> DecodeRoofline:
    """Bytes streamed per decode step and the TPOT and throughput they allow.

    Args:
        context_tokens: mean tokens in each sequence's KV cache during decode
            (input length plus about half the output length).
        kv_replicas: copies of each KV entry that are read, e.g. the TP degree
            for MLA served with tensor-parallel attention; 1 with DP attention.
    """
    bpp = BYTES_PER_PARAM[precision]
    routed = routed_params_b(spec)
    dense = spec.total_params_b - routed
    hit = expert_hit_rate(concurrency, spec.routed_experts or 1, spec.experts_per_token or 1)
    weight_gb = (dense + routed * hit) * bpp
    kv_gb = 0.0
    if spec.kv_bytes_per_token_bf16 and context_tokens:
        per_tok = spec.kv_bytes_per_token_bf16 * kv_dtype_bytes / 2.0
        kv_gb = concurrency * context_tokens * per_tok * kv_replicas / 1e9
    bandwidth_gb_s = gpu.hbm_tbps * 1e3 * num_gpus
    floor_ms = (weight_gb + kv_gb) / bandwidth_gb_s * 1e3
    lo_eff, hi_eff = efficiency
    tpot = (floor_ms / hi_eff, floor_ms / lo_eff)
    return DecodeRoofline(
        model=spec.key,
        precision=precision,
        concurrency=concurrency,
        num_gpus=num_gpus,
        expert_hit_rate=hit,
        weight_gb_per_step=weight_gb,
        kv_gb_per_step=kv_gb,
        tpot_floor_ms=floor_ms,
        tpot_ms=tpot,
        output_tok_s=(concurrency / tpot[1] * 1e3, concurrency / tpot[0] * 1e3),
    )


def kv_cache_gb(
    spec: ModelSpec, concurrency: int, tokens_per_seq: int, kv_dtype_bytes: float = 2.0, kv_replicas: int = 1
) -> float:
    """KV memory needed to hold ``concurrency`` full sequences."""
    if not spec.kv_bytes_per_token_bf16:
        return 0.0
    return concurrency * tokens_per_seq * spec.kv_bytes_per_token_bf16 * kv_dtype_bytes / 2.0 * kv_replicas / 1e9
