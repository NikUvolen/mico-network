import json

import pytest

from mico_network.cloudru_chat import CloudRuChatClient, MODEL as GPT
from mico_network.cloudru_client import BudgetExceeded
from mico_network.gigachat import GigaChatClient, MODEL
from mico_network.prerequisites import validate_response


def test_free_giga_and_cache_isolation(tmp_path, monkeypatch):
    client = GigaChatClient(tmp_path / "giga", tmp_path / "ledger")
    p5 = CloudRuChatClient(tmp_path / "p5", 0)
    payload = dict(model=MODEL, messages=[], max_completion_tokens=2048)
    gpt = dict(payload, model=GPT)
    meta = dict(prompt_tokens_cost=0, generated_tokens_cost=0)
    result = dict(relation="B_TO_A", strength="required", confidence=0.8, explanation="Example")
    calls = []

    def request(path, data=None, *, reserve):
        calls.append(path)
        if path == "/models":
            return {"data": [dict(id=MODEL, metadata=meta)]}, reserve()
        assert data == payload
        return dict(model=MODEL, usage=dict(prompt_tokens=5, completion_tokens=50, total_tokens=55),
                    choices=[dict(finish_reason="stop", message=dict(content=json.dumps(result)))]), reserve()

    monkeypatch.setattr(client, "_request_json", request)
    with pytest.raises(BudgetExceeded):
        client.classify(payload, "v2", validate_response)
    client.verify_tariff()
    for _ in range(2):
        assert client.classify(payload, "v2", validate_response)["result"] == result
    assert calls == ["/models", "/chat/completions"]
    assert client.ledger.total() == 0
    assert client.read(gpt, "v2") is None
    assert p5.read(payload, "v2") is None
    assert client.read(dict(payload, max_completion_tokens=512), "v2") is None
    with pytest.raises(ValueError):
        client.classify(gpt, "v2", validate_response)
    with pytest.raises(ValueError):
        p5.classify(payload, "v2", validate_response)
    assert all(json.loads(line)["model"] == MODEL for line in client.ledger.path.read_text().splitlines())


def test_stop_on_price_or_attempt_limit(tmp_path, monkeypatch):
    client = GigaChatClient(tmp_path, tmp_path / "ledger")
    meta = dict(prompt_tokens_cost=0, generated_tokens_cost=1)

    def models(path, *, reserve):
        return {"data": [dict(id=MODEL, metadata=meta)]}, reserve()

    monkeypatch.setattr(client, "_request_json", models)
    monkeypatch.setattr("mico_network.gigachat.LIMIT", 3)
    with pytest.raises(BudgetExceeded):
        client.verify_tariff()
    meta.pop("generated_tokens_cost")
    with pytest.raises(BudgetExceeded):
        client.verify_tariff()
    client.ledger.reserve(0, model=MODEL)  # interruption before settlement
    with pytest.raises(BudgetExceeded):
        client.ledger.reserve(0, model=MODEL)
