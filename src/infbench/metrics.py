"""Aggregate per-request results into serving metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

from infbench.client import RequestResult
from infbench.config import SLO

PCTS = (50, 90, 95, 99)


def _dist(values_s: list[float]) -> dict[str, float]:
    if not values_s:
        return {"mean": float("nan"), **{f"p{p}": float("nan") for p in PCTS}}
    a = np.asarray(values_s) * 1e3  # ms
    return {"mean": float(a.mean()), **{f"p{p}": float(np.percentile(a, p)) for p in PCTS}}


def summarize(results: list[RequestResult], wall_s: float, slo: SLO, num_gpus: int) -> dict[str, Any]:
    ok = [r for r in results if r.ok]
    out_tokens = sum(r.output_tokens for r in ok)
    in_tokens = sum(r.input_len for r in ok)
    good = [r for r in ok if r.ttft_s * 1e3 <= slo.ttft_ms and r.tpot_s * 1e3 <= slo.tpot_ms]
    itl = [x for r in ok for x in r.itl_s]
    return {
        "requests": len(results),
        "succeeded": len(ok),
        "failed": len(results) - len(ok),
        "errors": sorted({r.error for r in results if r.error})[:5],
        "wall_s": wall_s,
        "request_throughput_rps": len(ok) / wall_s if wall_s else 0.0,
        "output_throughput_tok_s": out_tokens / wall_s if wall_s else 0.0,
        "total_throughput_tok_s": (in_tokens + out_tokens) / wall_s if wall_s else 0.0,
        "output_throughput_tok_s_per_gpu": out_tokens / wall_s / num_gpus if wall_s else 0.0,
        "goodput_rps": len(good) / wall_s if wall_s else 0.0,
        "slo_attainment": len(good) / len(ok) if ok else 0.0,
        "ttft_ms": _dist([r.ttft_s for r in ok]),
        "tpot_ms": _dist([r.tpot_s for r in ok if r.output_tokens > 1]),
        "itl_ms": _dist(itl),
        "e2e_ms": _dist([r.e2e_s for r in ok]),
        "mean_output_tokens": out_tokens / len(ok) if ok else 0.0,
    }
