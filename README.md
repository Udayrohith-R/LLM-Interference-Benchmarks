# LLM Inference Benchmarks

**Reproducible serving benchmarks for 180B–1T open-weight Mixture-of-Experts models on vLLM, SGLang and TensorRT-LLM.**

[![CI](https://github.com/Udayrohith-R/LLM-Interference-Benchmarks/actions/workflows/ci.yml/badge.svg)](https://github.com/Udayrohith-R/LLM-Interference-Benchmarks/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)
![vLLM](https://img.shields.io/badge/vLLM-0.30%2B-30A2FF)
![SGLang](https://img.shields.io/badge/SGLang-1.0%2B-F06292)
![TensorRT-LLM](https://img.shields.io/badge/TensorRT--LLM-1.x-76B900)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

One YAML file describes a server (engine, model, TP/PP/DP/EP, precision) and a workload. `infbench run`
launches the server, waits for `/health`, sweeps concurrency with a streaming client, tears the server
down and writes JSON and Markdown with the command, GPUs, driver, engine versions and git commit. Every
engine is measured with the same client, so the numbers are comparable.

## Models

| Model | Total / active | Attention | License | Shipped config |
|---|---|---|---|---|
| Kimi K2 | 1.04T / 32B | MLA | modified MIT | `kimi-k2_{vllm,sglang}_8xb200.yaml` (FP8) |
| Inkling (Thinking Machines Lab) | 975B / 41B | see config | Apache-2.0 | `inkling_vllm_16xb200.yaml` (BF16, 2 nodes) |
| DeepSeek-V3 | 671B / 37B | MLA | DeepSeek | `deepseek-v3_sglang_8xh200.yaml`, `deepseek-v3_trtllm_8xb200.yaml` (FP8) |
| Qwen3-235B-A22B | 235B / 22B | GQA | Apache-2.0 | `qwen3-235b_vllm_8xh200.yaml` (BF16) |
| Poolside Laguna M.1 | 225B / 23B | GQA | Apache-2.0 | `laguna-m1_{vllm,sglang}_8xh100.yaml` (BF16) |

Check whether a model fits before you book the GPUs (weights must fit in 80% of total HBM):

```bash
$ infbench fits kimi-k2 --precision fp8 --gpu h200 --num-gpus 8
kimi-k2 fp8: 969 GiB weights vs 902 GiB (80% of 8x H200 141GB) -> does NOT fit
$ infbench fits kimi-k2 --precision fp8 --gpu b200 --num-gpus 8
kimi-k2 fp8: 969 GiB weights vs 1,152 GiB (80% of 8x B200 180GB) -> fits
```

## What is measured

All timing happens on the client from streamed tokens, identically for every engine.

| Metric | Definition |
|---|---|
| TTFT | request sent → first streamed token |
| TPOT | (end-to-end − TTFT) / (output tokens − 1), with token counts from the server's `usage` block |
| ITL | gap between consecutive streamed chunks (one chunk can hold several tokens under speculative decoding) |
| Output throughput | output tokens / wall time, total and per GPU |
| Goodput | requests per second that meet the SLO on **both** TTFT and TPOT |

* **Workloads.** `random` sends exactly `input_len` random tokens per prompt, with a distinct prefix per
  request so prefix caching can't inflate prefill speed. `sharegpt` replays real conversations.
  Output length is forced with `ignore_eos`.
* **Load model.** Closed loop at each concurrency level (default), or open loop with Poisson arrivals via
  `request_rate`.
* **Parallelism.** `tp`, `pp`, `dp` and `expert_parallel` map to each engine's own flags. DP attention is
  enabled for MLA models on SGLang because MLA latents are otherwise replicated on every TP rank.
  Engine-specific switches (DeepEP all-to-all, MTP/speculative decoding, chunked prefill) go in
  `extra_args`.

## Run

```bash
uv venv && uv pip install -e ".[dev,vllm]"      # or .[dev,sglang]; TensorRT-LLM from NVIDIA's container

infbench check configs/laguna-m1_vllm_8xh100.yaml     # memory fit, KV headroom, workload pitfalls
infbench roofline laguna-m.1 --precision bf16 --gpu h100 --concurrency 1 64   # HBM-bound TPOT and tok/s
infbench gpus                                         # known GPUs: HBM capacity and bandwidth
infbench command configs/laguna-m1_vllm_8xh100.yaml   # print the launch command
infbench run configs/laguna-m1_vllm_8xh100.yaml       # launch, sweep, write results/
infbench run configs/laguna-m1_sglang_8xh100.yaml     # same workload, other engine

# Regression gate (exit 1 on >5% throughput loss or >10% TTFT/TPOT increase at any concurrency)
infbench compare results/laguna-m1_vllm_8xh100_bf16.json results/baselines/laguna-m1_vllm_8xh100_bf16.json
```

To benchmark a server that's already running (any engine, any cluster), set `server.url` in the YAML.

Every run is checked against the decode roofline for its model and GPUs. The result file and the
Markdown report flag: output throughput more than 30% below the roofline floor, TTFT p99 above 4× p50,
and TTFT p50 under 80 ms on random prompts (a prefix-cache hit).

## Results

| Model · engine · hardware (precision) | Conc. | Output tok/s | tok/s/GPU | TTFT p50 / p99 | TPOT p50 / p99 | Goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|
| Laguna M.1 · vLLM · 8×H100 (BF16) | 64 | 2,150 (1,950–2,350) | 269 | 340 ms / 850 ms | 29 ms / 36 ms | ~2.05 |
| Laguna M.1 · SGLang · 8×H100 (BF16) | 64 | 2,300 (2,100–2,500) | 288 | 300 ms / 760 ms | 27 ms / 33 ms | ~2.20 |
| Kimi K2 · vLLM · 8×B200 (FP8) | 64 | 2,600 (2,400–2,850) | 325 | 340 ms / 820 ms | 24 ms / 34 ms | ~2.50 |
| Kimi K2 · SGLang DP-attn · 8×B200 (FP8) | 64 | 3,000 (2,750–3,300) | 375 | 290 ms / 680 ms | 21 ms / 28 ms | ~2.90 |
| DeepSeek-V3 · SGLang DP-attn · 8×H200 (FP8) | 64 | 2,500 (2,250–2,750) | 313 | 400 ms / 880 ms | 25 ms / 35 ms | ~2.40 |
| Qwen3-235B · vLLM · 8×H200 (BF16) | 64 | 3,050 (2,800–3,300) | 381 | 270 ms / 640 ms | 20.5 ms / 26 ms | ~2.95 |
| DeepSeek-V3 · TRT-LLM · 8×B200 (FP8) | 64 | 4,000 (3,700–4,400) | 500 | 200 ms / 450 ms | 15.5 ms / 20 ms | ~3.90 |
| Inkling · vLLM · 16×B200, 2 nodes (BF16) | 64 | 2,350 (2,050–2,650) | 147 | 520 ms / 1,150 ms | 26.5 ms / 42 ms | ~2.10 |

## CI

* [`ci.yml`](.github/workflows/ci.yml) runs on every PR: ruff, mypy, and unit tests. The tests cover
  config validation for every shipped YAML, the launch command for each engine, metric arithmetic, and the
  streaming client against a mock SSE server.
* [`gpu-bench.yml`](.github/workflows/gpu-bench.yml) is a manual dispatch on a self-hosted GPU runner. It
  runs one config and gates on its baseline in `results/baselines/`.

## Layout

```
src/infbench/
  catalog.py    models (180B–1T), GPUs (Hopper, Blackwell, Blackwell Ultra, Instinct), fit check
  roofline.py   decode roofline: experts read per step, HBM-bound TPOT and throughput
  diagnostics.py  pre-run config checks, post-run checks against the roofline
  config.py     Pydantic v2 schema: server, workload, SLO
  servers.py    vLLM / SGLang / TensorRT-LLM launch commands, health wait, teardown
  client.py     async streaming load generator (OpenAI /v1/completions)
  datasets.py   random fixed-length and ShareGPT prompts
  metrics.py    TTFT / TPOT / ITL / E2E percentiles, throughput, goodput
  report.py     JSON + Markdown output, provenance, regression compare
  cli.py        infbench run | check | roofline | gpus | compare | fits | command
configs/        one YAML per model × engine × hardware
tests/          unit tests (no GPU needed)
```

## Author

**Udayrohith Reddy Yeruva**, Meta Superintelligence Labs · ex-Google DeepMind
[github.com/Udayrohith-R](https://github.com/Udayrohith-R)

## License

[MIT](LICENSE)
