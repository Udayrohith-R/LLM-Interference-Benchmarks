import asyncio
import json

import httpx

from infbench.client import Request, RequestResult, run_load
from infbench.config import SLO
from infbench.metrics import summarize
from infbench.report import compare


def sse_transport(tokens: int, fail_every: int = 0) -> httpx.MockTransport:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = json.loads(request.content)
        assert body["stream"] is True and body["stream_options"]["include_usage"] is True
        if fail_every and calls["n"] % fail_every == 0:
            return httpx.Response(500, text="boom")
        lines = [f"data: {json.dumps({'choices': [{'text': 'x'}]})}\n\n" for _ in range(tokens)]
        lines.append(f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': tokens}})}\n\n")
        lines.append("data: [DONE]\n\n")
        return httpx.Response(200, content="".join(lines).encode(), headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(handler)


def test_streaming_client_counts_tokens_and_failures():
    reqs = [Request(prompt=[1, 2, 3], input_len=3, output_len=5) for _ in range(10)]
    results, wall = asyncio.run(
        run_load("http://fake", "m", reqs, concurrency=4, transport=sse_transport(5, fail_every=5))
    )
    ok = [r for r in results if r.ok]
    assert len(ok) == 8 and all(r.output_tokens == 5 for r in ok)
    assert all(r.error and "HTTP 500" in r.error for r in results if not r.ok)
    m = summarize(results, wall, SLO(ttft_ms=1e9, tpot_ms=1e9), num_gpus=8)
    assert m["failed"] == 2 and m["succeeded"] == 8
    assert m["slo_attainment"] == 1.0


def _result(ttft, e2e, n):
    return RequestResult(
        input_len=100,
        ok=True,
        ttft_s=ttft,
        e2e_s=e2e,
        output_tokens=n,
        chunk_times=[ttft + i * (e2e - ttft) / max(n - 1, 1) for i in range(n)],
    )


def test_metrics_math():
    rs = [_result(0.1, 1.1, 11), _result(0.3, 2.3, 11)]
    m = summarize(rs, wall_s=2.0, slo=SLO(ttft_ms=200, tpot_ms=150), num_gpus=2)
    assert m["output_throughput_tok_s"] == 11.0
    assert m["output_throughput_tok_s_per_gpu"] == 5.5
    assert abs(m["tpot_ms"]["mean"] - 150.0) < 1e-6  # (1.0/10 + 2.0/10)/2 s
    assert m["slo_attainment"] == 0.5  # second request misses the TTFT SLO
    assert abs(m["itl_ms"]["p50"] - 150.0) < 50


def test_compare_flags_regressions():
    def res(tput, ttft):
        return {
            "runs": [
                {
                    "concurrency": 8,
                    "metrics": {
                        "output_throughput_tok_s": tput,
                        "failed": 0,
                        "ttft_ms": {"p50": ttft},
                        "tpot_ms": {"p50": 20.0},
                    },
                }
            ]
        }

    assert compare(res(1000, 100), res(1000, 100)) == []
    problems = compare(res(900, 130), res(1000, 100))
    assert len(problems) == 2
