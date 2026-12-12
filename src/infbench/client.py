"""Async streaming load generator for OpenAI-compatible ``/v1/completions`` servers.

Every request streams, so each output chunk gets a client-side timestamp.
TTFT, inter-token latency and end-to-end latency are measured the same way
for every engine. Output token counts come from the server's ``usage`` block
when it is sent (``stream_options.include_usage``), otherwise from chunk counts.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field

import httpx


@dataclass
class Request:
    prompt: str | list[int]
    input_len: int
    output_len: int


@dataclass
class RequestResult:
    input_len: int
    ok: bool = False
    error: str | None = None
    t_start: float = 0.0
    ttft_s: float = 0.0
    e2e_s: float = 0.0
    output_tokens: int = 0
    chunk_times: list[float] = field(default_factory=list)  # seconds since t_start

    @property
    def tpot_s(self) -> float:
        """Mean time per output token after the first."""
        if self.output_tokens <= 1:
            return 0.0
        return (self.e2e_s - self.ttft_s) / (self.output_tokens - 1)

    @property
    def itl_s(self) -> list[float]:
        return [b - a for a, b in zip(self.chunk_times, self.chunk_times[1:])]


async def _one(client: httpx.AsyncClient, url: str, model: str, req: Request, ignore_eos: bool) -> RequestResult:
    res = RequestResult(input_len=req.input_len)
    payload = {
        "model": model,
        "prompt": req.prompt,
        "max_tokens": req.output_len,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
    }
    res.t_start = time.perf_counter()
    chunks = 0
    usage_tokens: int | None = None
    try:
        async with client.stream("POST", f"{url}/v1/completions", json=payload) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                res.error = f"HTTP {resp.status_code}: {body[:200]!r}"
                return res
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                msg = json.loads(data)
                if msg.get("usage"):
                    usage_tokens = msg["usage"].get("completion_tokens")
                choices = msg.get("choices") or []
                if choices and choices[0].get("text"):
                    now = time.perf_counter() - res.t_start
                    if chunks == 0:
                        res.ttft_s = now
                    res.chunk_times.append(now)
                    chunks += 1
        res.e2e_s = time.perf_counter() - res.t_start
        res.output_tokens = usage_tokens if usage_tokens is not None else chunks
        res.ok = chunks > 0
        if not res.ok:
            res.error = "no tokens streamed"
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        res.error = f"{type(exc).__name__}: {exc}"
    return res


async def run_load(
    url: str,
    model: str,
    requests: list[Request],
    concurrency: int,
    request_rate: float | None = None,
    ignore_eos: bool = True,
    seed: int = 0,
    timeout_s: float = 3600.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[RequestResult], float]:
    """Send ``requests`` with at most ``concurrency`` in flight. Returns results and wall time."""
    sem = asyncio.Semaphore(concurrency)
    rng = random.Random(seed)
    limits = httpx.Limits(max_connections=concurrency + 8, max_keepalive_connections=concurrency + 8)
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s), limits=limits, transport=transport) as client:

        async def gated(r: Request) -> RequestResult:
            async with sem:
                return await _one(client, url, model, r, ignore_eos)

        t0 = time.perf_counter()
        tasks = []
        for r in requests:
            tasks.append(asyncio.create_task(gated(r)))
            if request_rate:
                await asyncio.sleep(rng.expovariate(request_rate))
        results = await asyncio.gather(*tasks)
        return list(results), time.perf_counter() - t0
