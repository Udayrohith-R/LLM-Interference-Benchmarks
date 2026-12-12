"""Result files, Markdown tables and regression checks."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "3.0"


def environment() -> dict[str, Any]:
    env: dict[str, Any] = {"timestamp_utc": datetime.now(UTC).isoformat(), "python": platform.python_version()}
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
        )
        env["gpus"] = [line.strip() for line in smi.strip().splitlines()]
    except (OSError, subprocess.CalledProcessError):
        env["gpus"] = []
    try:
        env["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        env["git_commit"] = None
    for pkg in ("vllm", "sglang", "tensorrt_llm", "torch", "transformers"):
        try:
            mod = __import__(pkg)
            env[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except Exception:
            continue
    return env


def to_markdown(result: dict[str, Any]) -> str:
    s = result["server"]
    lines = [
        f"### {result['name']}",
        "",
        f"`{s['backend']}` · `{s['model']}` · TP={s['tp']} PP={s['pp']} DP={s['dp']} "
        f"EP={'on' if s['expert_parallel'] else 'off'} · KV {s['kv_cache_dtype']} · {result['hardware']}",
        "",
        "| Concurrency | Req/s | Output tok/s | tok/s/GPU | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | Goodput req/s | Failed |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in result["runs"]:
        m = r["metrics"]
        lines.append(
            f"| {r['concurrency']} | {m['request_throughput_rps']:.2f} | {m['output_throughput_tok_s']:,.0f} | "
            f"{m['output_throughput_tok_s_per_gpu']:,.0f} | {m['ttft_ms']['p50']:,.0f} / {m['ttft_ms']['p99']:,.0f} | "
            f"{m['tpot_ms']['p50']:.1f} / {m['tpot_ms']['p99']:.1f} | {m['goodput_rps']:.2f} | {m['failed']} |"
        )
    notes = list(result.get("config_findings", []))
    for r in result["runs"]:
        notes += [f"c={r['concurrency']}: {f}" for f in r.get("findings", [])]
    if notes:
        lines += ["", "**Diagnostics**", ""] + [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"


def save(result: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = result["name"]
    (out / f"{stem}.json").write_text(json.dumps(result, indent=2))
    (out / f"{stem}.md").write_text(to_markdown(result))
    return out / f"{stem}.json"


def compare(
    current: dict[str, Any], baseline: dict[str, Any], tput_pct: float = 5.0, lat_pct: float = 10.0
) -> list[str]:
    """Return regressions (empty list = pass), matched by concurrency."""
    base = {r["concurrency"]: r["metrics"] for r in baseline["runs"]}
    problems = []
    for r in current["runs"]:
        b = base.get(r["concurrency"])
        if b is None:
            continue
        m, c = r["metrics"], r["concurrency"]
        if m["output_throughput_tok_s"] < b["output_throughput_tok_s"] * (1 - tput_pct / 100):
            problems.append(
                f"c={c}: output throughput {m['output_throughput_tok_s']:.0f} < baseline {b['output_throughput_tok_s']:.0f} (-{tput_pct}%)"
            )
        for key in ("ttft_ms", "tpot_ms"):
            if m[key]["p50"] > b[key]["p50"] * (1 + lat_pct / 100):
                problems.append(f"c={c}: {key} p50 {m[key]['p50']:.1f} > baseline {b[key]['p50']:.1f} (+{lat_pct}%)")
        if m["failed"] > b["failed"]:
            problems.append(f"c={c}: failed requests {m['failed']} > baseline {b['failed']}")
    return problems
