"""Prompt generation: fixed-length random prompts, or ShareGPT conversations."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from infbench.client import Request
from infbench.config import WorkloadConfig


def _tokenizer(model: str, trust_remote_code: bool) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)


def random_requests(w: WorkloadConfig, tokenizer: Any, as_token_ids: bool) -> list[Request]:
    """Exactly ``input_len`` random non-special tokens per prompt.

    A distinct random prefix per request defeats prefix caching, so the run
    measures prefill honestly.
    """
    rng = random.Random(w.seed)
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    vocab = [i for i in range(len(tokenizer)) if i not in special]
    reqs = []
    for _ in range(w.num_prompts):
        ids = [rng.choice(vocab) for _ in range(w.input_len)]
        if as_token_ids:
            reqs.append(Request(prompt=ids, input_len=len(ids), output_len=w.output_len))
        else:
            text = tokenizer.decode(ids)
            reqs.append(Request(prompt=text, input_len=len(tokenizer.encode(text)), output_len=w.output_len))
    return reqs


def sharegpt_requests(w: WorkloadConfig, tokenizer: Any) -> list[Request]:
    """First human turn as prompt, first model turn's length as output length."""
    assert w.dataset_path
    rows = json.loads(Path(w.dataset_path).read_text())
    rng = random.Random(w.seed)
    rng.shuffle(rows)
    reqs: list[Request] = []
    for row in rows:
        conv = row.get("conversations") or []
        if len(conv) < 2:
            continue
        prompt, answer = conv[0]["value"], conv[1]["value"]
        n_in, n_out = len(tokenizer.encode(prompt)), len(tokenizer.encode(answer))
        if n_in < 4 or n_out < 4 or n_in > w.input_len * 4:
            continue
        reqs.append(Request(prompt=prompt, input_len=n_in, output_len=n_out))
        if len(reqs) == w.num_prompts:
            break
    return reqs


def build_requests(w: WorkloadConfig, model: str, trust_remote_code: bool, as_token_ids: bool) -> list[Request]:
    tok = _tokenizer(model, trust_remote_code)
    if w.dataset == "random":
        return random_requests(w, tok, as_token_ids)
    return sharegpt_requests(w, tok)
