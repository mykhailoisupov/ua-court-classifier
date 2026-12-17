"""One OpenAI-compatible chat client for every LLM call, with the numbers each LLM run logs:
tokens in and out (as the provider reports them), cost in USD, and latency per call.

Prompts are files under prompts/; a run logs the SHA-256 of every prompt file it used, so an
edited prompt shows up as a new hash.
"""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from string import Template

import numpy as np
from openai import OpenAI

from courtcls.config import LLMConfig


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(path: str | Path, **values: str) -> str:
    """The prompt file with its $placeholders filled in."""
    return Template(Path(path).read_text()).substitute(**values)


def parse_json(text: str) -> dict:
    """The JSON object in a reply; {} when there is none."""
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start:end + 1]) if start >= 0 else {}
    except json.JSONDecodeError:
        return {}


@dataclass
class Call:
    text: str
    tokens_in: int          # includes tokens_cached
    tokens_cached: int      # input tokens the provider served from its prompt cache
    tokens_out: int         # includes tokens_reasoning, billed although never shown
    tokens_reasoning: int
    latency_s: float
    error: str = ""


class LLM:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.client = OpenAI(base_url=cfg.base_url, api_key=os.environ[cfg.api_key_env],
                             timeout=cfg.timeout_s, max_retries=cfg.max_retries)

    def chat(self, prompt: str, max_tokens: int, json_mode: bool = False) -> Call:
        kwargs = {"model": self.cfg.model, "messages": [{"role": "user", "content": prompt}],
                  "temperature": self.cfg.temperature, "seed": self.cfg.seed,
                  "max_completion_tokens": max_tokens}
        if self.cfg.reasoning_effort:
            kwargs["reasoning_effort"] = self.cfg.reasoning_effort
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        start = time.perf_counter()
        try:
            reply = self.client.chat.completions.create(**kwargs)
        except Exception as e:  # noqa: BLE001 - one failed call is counted, not fatal
            return Call("", 0, 0, 0, 0, time.perf_counter() - start, f"{type(e).__name__}: {e}")
        latency = time.perf_counter() - start
        usage = reply.usage
        cached = getattr(usage.prompt_tokens_details, "cached_tokens", 0) or 0
        reasoning = getattr(usage.completion_tokens_details, "reasoning_tokens", 0) or 0
        return Call(reply.choices[0].message.content or "", usage.prompt_tokens, cached,
                    usage.completion_tokens, reasoning, latency)

    def complete(self, messages: list[dict], max_tokens: int, tools: list[dict] | None = None,
                 temperature: float | None = None):
        """One call with a message history and tool schemas: (the assistant message, Call).

        The model must call exactly one tool per call (tool_choice required, no parallel calls),
        so a step of the agent loop is one LLM call and one tool call. On an API error the
        message is None and Call.error says why."""
        kwargs = {"model": self.cfg.model, "messages": messages, "seed": self.cfg.seed,
                  "temperature": self.cfg.temperature if temperature is None else temperature,
                  "max_completion_tokens": max_tokens}
        if self.cfg.reasoning_effort:
            kwargs["reasoning_effort"] = self.cfg.reasoning_effort
        if tools:
            kwargs.update(tools=tools, tool_choice="required", parallel_tool_calls=False)
        start = time.perf_counter()
        try:
            reply = self.client.chat.completions.create(**kwargs)
        except Exception as e:  # noqa: BLE001 - the caller records the failure and stops
            return None, Call("", 0, 0, 0, 0, time.perf_counter() - start,
                              f"{type(e).__name__}: {e}")
        usage = reply.usage
        cached = getattr(usage.prompt_tokens_details, "cached_tokens", 0) or 0
        reasoning = getattr(usage.completion_tokens_details, "reasoning_tokens", 0) or 0
        message = reply.choices[0].message
        return message, Call(message.content or "", usage.prompt_tokens, cached,
                             usage.completion_tokens, reasoning, time.perf_counter() - start)

    def cost(self, call: Call) -> float:
        """USD of one call at the configured prices."""
        return ((call.tokens_in - call.tokens_cached) * self.cfg.price_in
                + call.tokens_cached * self.cfg.price_cached_in
                + call.tokens_out * self.cfg.price_out) / 1e6

    def map(self, prompts: list[str], max_tokens: int, json_mode: bool = False) -> list[Call]:
        """All prompts, cfg.workers at a time, results in the order of the prompts."""
        with ThreadPoolExecutor(self.cfg.workers) as pool:
            return list(pool.map(lambda p: self.chat(p, max_tokens, json_mode), prompts))


def usage_metrics(calls: list[Call], cfg: LLMConfig, prefix: str = "") -> dict[str, float]:
    """Tokens, cost and latency of a set of calls, as MLflow metrics."""
    ok = [c for c in calls if not c.error]
    tokens_in = sum(c.tokens_in for c in ok)
    cached = sum(c.tokens_cached for c in ok)
    tokens_out = sum(c.tokens_out for c in ok)
    cost = ((tokens_in - cached) * cfg.price_in + cached * cfg.price_cached_in
            + tokens_out * cfg.price_out) / 1e6
    latency = [c.latency_s for c in ok] or [float("nan")]
    return {f"{prefix}{k}": float(v) for k, v in {
        "calls": len(calls), "errors": len(calls) - len(ok),
        "tokens_in": tokens_in, "tokens_cached": cached, "tokens_out": tokens_out,
        "tokens_reasoning": sum(c.tokens_reasoning for c in ok),
        "cost_usd": cost, "cost_usd_per_call": cost / max(len(ok), 1),
        "latency_p50_s": np.percentile(latency, 50), "latency_p95_s": np.percentile(latency, 95),
    }.items()}
