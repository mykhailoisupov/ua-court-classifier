import math

import pytest

from courtcls.config import LLMConfig
from courtcls.llm import client
from courtcls.llm.client import Call


def test_parse_json_finds_the_object_in_a_reply():
    assert client.parse_json('{"category": "40030"}') == {"category": "40030"}
    assert client.parse_json('Відповідь:\n```json\n{"a": {"b": 1}}\n```') == {"a": {"b": 1}}
    for reply in ["", "немає JSON", '{"a": 1', "} а потім {", "{not json}"]:
        assert client.parse_json(reply) == {}


def test_render_fills_placeholders(tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Питання: $question\nКонтекст: $context\n", encoding="utf-8")
    assert client.render(prompt, question="хто?", context="суд") == "Питання: хто?\nКонтекст: суд\n"
    with pytest.raises(KeyError):
        client.render(prompt, question="хто?")
    assert client.file_sha256(prompt) == client.file_sha256(str(prompt))


def test_usage_metrics_prices_cached_tokens_separately():
    cfg = LLMConfig(price_in=0.10, price_cached_in=0.01, price_out=0.50)
    calls = [Call("a", tokens_in=1000, tokens_cached=400, tokens_out=200, tokens_reasoning=50,
                  latency_s=1.0),
             Call("b", tokens_in=500, tokens_cached=0, tokens_out=100, tokens_reasoning=0,
                  latency_s=3.0),
             Call("", 0, 0, 0, 0, latency_s=60.0, error="APITimeoutError: timed out")]
    m = client.usage_metrics(calls, cfg, prefix="llm_")
    assert (m["llm_calls"], m["llm_errors"]) == (3, 1)
    assert (m["llm_tokens_in"], m["llm_tokens_cached"], m["llm_tokens_out"]) == (1500, 400, 300)
    assert m["llm_tokens_reasoning"] == 50
    # 1,100 uncached in + 400 cached in + 300 out, prices per million tokens
    assert m["llm_cost_usd"] == pytest.approx((1100 * 0.10 + 400 * 0.01 + 300 * 0.50) / 1e6)
    assert m["llm_cost_usd_per_call"] == pytest.approx(m["llm_cost_usd"] / 2)
    assert m["llm_latency_p50_s"] == pytest.approx(2.0)     # the failed call is not timed


def test_usage_metrics_when_every_call_failed():
    m = client.usage_metrics([Call("", 0, 0, 0, 0, 1.0, error="boom")], LLMConfig())
    assert m["calls"] == 1 and m["errors"] == 1
    assert m["cost_usd"] == 0 and m["cost_usd_per_call"] == 0
    assert math.isnan(m["latency_p50_s"])
