"""Command line: ``infbench run | check | roofline | compare | fits | gpus | command``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from infbench.catalog import CATALOG, GPUS, fits
from infbench.config import BenchConfig
from infbench.report import SCHEMA_VERSION, compare, environment, save, to_markdown
from infbench.servers import build_command, running_server

log = logging.getLogger("infbench")


def cmd_run(args: argparse.Namespace) -> int:
    from infbench.client import run_load
    from infbench.datasets import build_requests
    from infbench.diagnostics import check_run, lint_config
    from infbench.metrics import summarize

    cfg = BenchConfig.from_yaml(args.config)
    s, w = cfg.server, cfg.workload
    config_findings = lint_config(cfg)
    for f in config_findings:
        log.warning("config: %s", f)
    requests = build_requests(w, s.model, s.trust_remote_code, as_token_ids=s.backend in ("vllm", "sglang"))
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "name": cfg.name,
        "hardware": cfg.hardware,
        "server": s.model_dump(),
        "workload": w.model_dump(),
        "command": build_command(s),
        "environment": environment(),
        "config_findings": config_findings,
        "runs": [],
    }
    with running_server(s, Path(cfg.output_dir) / f"{cfg.name}.server.log") as url:
        # Warm up: compile graphs, allocate KV, fill caches.
        asyncio.run(run_load(url, s.model, requests[: min(16, len(requests))], concurrency=16, ignore_eos=w.ignore_eos))
        for c in w.concurrency:
            results, wall = asyncio.run(
                run_load(
                    url,
                    s.model,
                    requests,
                    concurrency=c,
                    request_rate=w.request_rate,
                    ignore_eos=w.ignore_eos,
                    seed=w.seed,
                )
            )
            m = summarize(results, wall, w.slo, s.num_gpus)
            roofline, findings = check_run(cfg, c, m)
            result["runs"].append({"concurrency": c, "metrics": m, "roofline": roofline, "findings": findings})
            for f in findings:
                log.warning("c=%d: %s", c, f)
            log.info(
                "c=%d  %.0f out tok/s  TTFT p50 %.0f ms  TPOT p50 %.1f ms  failed %d",
                c, m["output_throughput_tok_s"], m["ttft_ms"]["p50"], m["tpot_ms"]["p50"], m["failed"],
            )  # fmt: skip
    path = save(result, cfg.output_dir)
    print(to_markdown(result))
    print(f"wrote {path}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    cur, base = (json.loads(Path(p).read_text()) for p in (args.current, args.baseline))
    problems = compare(cur, base, args.throughput_pct, args.latency_pct)
    for p in problems:
        print(f"REGRESSION {p}")
    print("OK" if not problems else f"{len(problems)} regression(s)")
    return 1 if problems else 0


def cmd_check(args: argparse.Namespace) -> int:
    from infbench.diagnostics import lint_config

    findings = lint_config(BenchConfig.from_yaml(args.config))
    for f in findings:
        print(f"WARNING {f}")
    print("OK" if not findings else f"{len(findings)} warning(s)")
    return 0


def cmd_roofline(args: argparse.Namespace) -> int:
    from infbench.roofline import decode_roofline

    spec, gpu = CATALOG[args.model], GPUS[args.gpu]
    print(f"{spec.key} {args.precision} on {args.num_gpus}x {gpu.name}, context {args.context} tokens")
    print("| Conc. | Experts read | Weights GB/step | KV GB/step | TPOT floor ms | TPOT ms | Output tok/s |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for c in args.concurrency:
        r = decode_roofline(
            spec, gpu, args.num_gpus, c, args.precision, context_tokens=args.context,
            kv_dtype_bytes=1.0 if args.fp8_kv else 2.0, kv_replicas=args.kv_replicas,
        )  # fmt: skip
        print(
            f"| {c} | {r.expert_hit_rate:.1%} | {r.weight_gb_per_step:,.0f} | {r.kv_gb_per_step:,.1f} | "
            f"{r.tpot_floor_ms:.1f} | {r.tpot_ms[0]:.1f} to {r.tpot_ms[1]:.1f} | "
            f"{r.output_tok_s[0]:,.0f} to {r.output_tok_s[1]:,.0f} |"
        )
    return 0


def cmd_gpus(args: argparse.Namespace) -> int:
    print("| Key | GPU | HBM GiB | HBM TB/s |")
    print("|---|---|---:|---:|")
    for k, g in GPUS.items():
        print(f"| {k} | {g.name} | {g.hbm_gib:g} | {g.hbm_tbps:g} |")
    return 0


def cmd_fits(args: argparse.Namespace) -> int:
    ok, msg = fits(args.model, args.precision, args.gpu, args.num_gpus)
    print(msg)
    return 0 if ok else 1


def cmd_command(args: argparse.Namespace) -> int:
    print(" ".join(build_command(BenchConfig.from_yaml(args.config).server)))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="infbench", description="Serving benchmarks for 180B-1T MoE models")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="launch a server, sweep concurrency, write JSON + Markdown")
    r.add_argument("config")
    r.set_defaults(fn=cmd_run)

    c = sub.add_parser("compare", help="fail if a result regressed against a baseline")
    c.add_argument("current")
    c.add_argument("baseline")
    c.add_argument("--throughput-pct", type=float, default=5.0)
    c.add_argument("--latency-pct", type=float, default=10.0)
    c.set_defaults(fn=cmd_compare)

    ck = sub.add_parser("check", help="lint a config before booking GPUs (memory fit, workload pitfalls)")
    ck.add_argument("config")
    ck.set_defaults(fn=cmd_check)

    rf = sub.add_parser("roofline", help="decode roofline: experts read, TPOT and throughput HBM allows")
    rf.add_argument("model", choices=sorted(m for m in CATALOG if CATALOG[m].routed_experts))
    rf.add_argument("--precision", choices=["bf16", "fp8", "nvfp4"], default="fp8")
    rf.add_argument("--gpu", choices=sorted(GPUS), default="h200")
    rf.add_argument("--num-gpus", type=int, default=8)
    rf.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64, 128, 256])
    rf.add_argument("--context", type=int, default=1536, help="mean tokens in each sequence's KV during decode")
    rf.add_argument("--fp8-kv", action="store_true")
    rf.add_argument("--kv-replicas", type=int, default=1, help="TP degree for MLA with TP attention, else 1")
    rf.set_defaults(fn=cmd_roofline)

    g = sub.add_parser("gpus", help="list known GPUs with HBM capacity and bandwidth")
    g.set_defaults(fn=cmd_gpus)

    f = sub.add_parser("fits", help="do a model's weights fit on a GPU count?")
    f.add_argument("model", choices=sorted(CATALOG))
    f.add_argument("--precision", choices=["bf16", "fp8", "nvfp4"], default="fp8")
    f.add_argument("--gpu", choices=sorted(GPUS), default="h200")
    f.add_argument("--num-gpus", type=int, default=8)
    f.set_defaults(fn=cmd_fits)

    k = sub.add_parser("command", help="print the server launch command for a config")
    k.add_argument("config")
    k.set_defaults(fn=cmd_command)

    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
