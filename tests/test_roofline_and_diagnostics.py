import pytest

from infbench.catalog import CATALOG, GPUS, find_gpu, find_model
from infbench.config import BenchConfig
from infbench.diagnostics import check_run, lint_config
from infbench.roofline import decode_roofline, expert_hit_rate, routed_params_b


@pytest.mark.parametrize(
    ("model", "rate"),
    [("laguna-m.1", 0.984), ("qwen3-235b-a22b", 0.984), ("deepseek-v3", 0.869), ("kimi-k2", 0.740)],
)
def test_expert_hit_rate_at_concurrency_64(model, rate):
    spec = CATALOG[model]
    assert expert_hit_rate(64, spec.routed_experts, spec.experts_per_token) == pytest.approx(rate, abs=5e-4)


def test_routed_params_match_published_config():
    # DeepSeek-V3: 58 MoE layers x 256 experts x 3 x 7168 x 2048 = 654B routed parameters
    assert routed_params_b(CATALOG["deepseek-v3"]) == pytest.approx(58 * 256 * 3 * 7168 * 2048 / 1e9, rel=0.01)


def test_batch_one_reads_only_active_weights():
    r = decode_roofline(CATALOG["deepseek-v3"], GPUS["h200"], 8, concurrency=1, precision="fp8")
    assert r.weight_gb_per_step == pytest.approx(37, rel=0.05)


def test_tpot_floor_is_bytes_over_bandwidth():
    r = decode_roofline(CATALOG["qwen3-235b-a22b"], GPUS["h200"], 8, concurrency=64, precision="bf16")
    assert r.tpot_floor_ms == pytest.approx(r.weight_gb_per_step / (4.8e3 * 8) * 1e3)
    lo, hi = r.output_tok_s
    assert lo < hi and lo == pytest.approx(64 / r.tpot_ms[1] * 1e3)


def test_gpu_parsing():
    assert find_gpu("2 nodes x 8x B200 180GB") == (GPUS["b200"], 16)
    assert find_gpu("72x GB200")[0] is GPUS["gb200"]
    assert find_gpu("8x MI355X") == (GPUS["mi355x"], 8)
    assert find_model("poolside/Laguna-M.1") is CATALOG["laguna-m.1"]


def _cfg(**workload):
    return BenchConfig.model_validate(
        {
            "name": "t",
            "hardware": "8x H100 SXM 80GB",
            "server": {
                "backend": "vllm",
                "model": "poolside/Laguna-M.1",
                "dtype": "bfloat16",
                "extra_args": workload.pop("extra_args", []),
            },
            "workload": workload,
        }
    )


def test_lint_flags_speculative_decoding_on_random_and_kv_overflow():
    findings = lint_config(
        _cfg(input_len=8192, output_len=1024, concurrency=[256], extra_args=["--speculative-config", "{}"])
    )
    assert any("Speculative" in f for f in findings)
    assert any("preemption" in f and "fp8" in f for f in findings)


def _metrics(tput, ttft_p50, ttft_p99):
    return {"output_throughput_tok_s": tput, "ttft_ms": {"p50": ttft_p50, "p99": ttft_p99}}


def test_check_run_flags_slow_stack_tail_ttft_and_prefix_leak():
    _, f = check_run(_cfg(concurrency=[64]), 64, _metrics(500, 50, 400))
    text = " ".join(f)
    assert "30% below the roofline" in text
    assert "over 4x p50" in text
    assert "prefix-cache" in text


def test_check_run_quiet_inside_roofline():
    roof, f = check_run(_cfg(input_len=1024, output_len=1024, concurrency=[64]), 64, _metrics(2150, 340, 850))
    assert f == []
    assert roof["expert_hit_rate"] == pytest.approx(0.984, abs=1e-3)
