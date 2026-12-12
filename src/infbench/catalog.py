"""Model catalog: open-weight MoE models in the ~180B to ~1T range.

Sizes are the publishers' headline numbers. Architecture details are only
listed where they were checked against the model's ``config.json``.
:func:`fits` is plain arithmetic: weights must fit in aggregate HBM with
headroom left for KV cache and activations.
"""

from __future__ import annotations

from dataclasses import dataclass

BYTES_PER_PARAM = {"bf16": 2.0, "fp8": 1.0, "nvfp4": 0.5625}  # NVFP4: 4-bit + one FP8 scale per 16 values


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_repo: str
    total_params_b: float
    active_params_b: float | None
    attention: str  # "mla", "gqa" or "see config.json"
    license: str
    notes: str = ""

    def weight_gib(self, precision: str) -> float:
        return self.total_params_b * 1e9 * BYTES_PER_PARAM[precision] / 2**30


CATALOG: dict[str, ModelSpec] = {
    m.key: m
    for m in [
        ModelSpec(
            "kimi-k2",
            "moonshotai/Kimi-K2-Instruct",
            1040,
            32,
            "mla",
            "modified MIT",
            "384 experts, 8 active + 1 shared; FP8 checkpoint",
        ),
        ModelSpec(
            "inkling",
            "thinkingmachines/inkling",
            975,
            41,
            "see config.json",
            "Apache-2.0",
            "Thinking Machines Lab; BF16 and NVFP4 checkpoints",
        ),
        ModelSpec(
            "deepseek-v3",
            "deepseek-ai/DeepSeek-V3",
            671,
            37,
            "mla",
            "DeepSeek license",
            "256 experts, 8 active + 1 shared; FP8 checkpoint",
        ),
        ModelSpec(
            "inkling-small",
            "thinkingmachines/Inkling-Small",
            276,
            12,
            "see config.json",
            "Apache-2.0",
            "Hybrid local/global attention",
        ),
        ModelSpec(
            "qwen3-235b-a22b", "Qwen/Qwen3-235B-A22B", 235, 22, "gqa", "Apache-2.0", "128 experts, 8 active; 4 KV heads"
        ),
        ModelSpec(
            "laguna-m.1",
            "poolside/Laguna-M.1",
            225,
            23,
            "gqa",
            "Apache-2.0",
            "Poolside; 256 experts, 16 active + 1 shared; 8 KV heads",
        ),
    ]
}


@dataclass(frozen=True)
class GPU:
    name: str
    hbm_gib: float


GPUS: dict[str, GPU] = {
    "h100": GPU("H100 SXM 80GB", 80),
    "h200": GPU("H200 141GB", 141),
    "b200": GPU("B200 180GB", 180),
    "mi300x": GPU("MI300X 192GB", 192),
}


def fits(model: str, precision: str, gpu: str, num_gpus: int, weight_fraction: float = 0.8) -> tuple[bool, str]:
    """Do the weights fit in ``weight_fraction`` of aggregate HBM?"""
    spec, g = CATALOG[model], GPUS[gpu]
    need = spec.weight_gib(precision)
    have = g.hbm_gib * num_gpus * weight_fraction
    verdict = need <= have
    return verdict, (
        f"{spec.key} {precision}: {need:,.0f} GiB weights vs {have:,.0f} GiB "
        f"({weight_fraction:.0%} of {num_gpus}x {g.name}) -> {'fits' if verdict else 'does NOT fit'}"
    )
