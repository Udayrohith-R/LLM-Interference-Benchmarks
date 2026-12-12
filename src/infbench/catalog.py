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
    routed_experts: int | None = None
    experts_per_token: int | None = None
    kv_bytes_per_token_bf16: int | None = None  # all layers, all KV heads, before TP sharding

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
            routed_experts=384,
            experts_per_token=8,
            kv_bytes_per_token_bf16=(512 + 64) * 61 * 2,
        ),
        ModelSpec(
            "inkling",
            "thinkingmachines/inkling",
            975,
            41,
            "see config.json",
            "Apache-2.0",
            "Thinking Machines Lab; BF16 and NVFP4 checkpoints",
            routed_experts=256,
            experts_per_token=6,
        ),
        ModelSpec(
            "deepseek-v3",
            "deepseek-ai/DeepSeek-V3",
            671,
            37,
            "mla",
            "DeepSeek license",
            "256 experts, 8 active + 1 shared; FP8 checkpoint",
            routed_experts=256,
            experts_per_token=8,
            kv_bytes_per_token_bf16=(512 + 64) * 61 * 2,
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
            "qwen3-235b-a22b",
            "Qwen/Qwen3-235B-A22B",
            235,
            22,
            "gqa",
            "Apache-2.0",
            "128 experts, 8 active; 4 KV heads",
            routed_experts=128,
            experts_per_token=8,
            kv_bytes_per_token_bf16=2 * 4 * 128 * 94 * 2,
        ),
        ModelSpec(
            "laguna-m.1",
            "poolside/Laguna-M.1",
            225,
            23,
            "gqa",
            "Apache-2.0",
            "Poolside; 256 experts, 16 active + 1 shared; 8 KV heads",
            routed_experts=256,
            experts_per_token=16,
            kv_bytes_per_token_bf16=2 * 8 * 128 * 70 * 2,
        ),
    ]
}


@dataclass(frozen=True)
class GPU:
    name: str
    hbm_gib: float
    hbm_tbps: float  # peak HBM bandwidth per GPU, TB/s


GPUS: dict[str, GPU] = {
    # NVIDIA Ampere / Hopper
    "a100": GPU("A100 SXM 80GB", 80, 2.04),
    "h20": GPU("H20 96GB", 96, 4.0),
    "h100": GPU("H100 SXM 80GB", 80, 3.35),
    "h100-nvl": GPU("H100 NVL 94GB", 94, 3.9),
    "h200": GPU("H200 141GB", 141, 4.8),
    # NVIDIA Blackwell / Blackwell Ultra (GB = Grace-Blackwell superchip, per GPU)
    "b200": GPU("B200 180GB", 180, 8.0),
    "gb200": GPU("GB200 186GB", 186, 8.0),
    "b300": GPU("B300 288GB", 288, 8.0),
    "gb300": GPU("GB300 288GB", 288, 8.0),
    # AMD Instinct
    "mi300x": GPU("MI300X 192GB", 192, 5.3),
    "mi325x": GPU("MI325X 256GB", 256, 6.0),
    "mi355x": GPU("MI355X 288GB", 288, 8.0),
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


def find_model(name_or_repo: str) -> ModelSpec | None:
    """Look a model up by catalog key or Hugging Face repo id."""
    if name_or_repo in CATALOG:
        return CATALOG[name_or_repo]
    return next((m for m in CATALOG.values() if m.hf_repo == name_or_repo), None)


def find_gpu(hardware: str) -> tuple[GPU, int] | None:
    """Parse strings like '8x H200 141GB' or '2 nodes x 8x B200 180GB' into (GPU, count)."""
    import re

    text = hardware.lower().replace(" nvl", "-nvl")
    key = None
    for k in sorted(GPUS, key=len, reverse=True):  # longest first: gb200 before b200
        if re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9-])", text):
            key = k
            break
    counts = [int(n) for n in re.findall(r"(?<![a-z0-9])(\d+)\s*(?:x|\u00d7|nodes)(?![a-z0-9])", text)]
    if key is None or not counts:
        return None
    total = 1
    for n in counts:
        total *= n
    return GPUS[key], total
