import json
import urllib.error

import pytest

from mico_network.cloudru_client import BudgetExceeded, CloudRuEmbeddingClient


def test_embeddings_preflight_and_partial_failure(tmp_path, monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps({
                "data": [{"index": 0, "embedding": [1.0, 0.0]}],
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            }).encode()

    calls = []

    def send(*args, **kwargs):
        calls.append(True)
        if len(calls) > 1:
            raise urllib.error.URLError("disconnected")
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", send)
    options = dict(api_key="test", cache_dir=tmp_path, price_per_1m_rub=1_000_000, max_retries=1)
    texts = ["first", "second"]
    with pytest.raises(BudgetExceeded):
        CloudRuEmbeddingClient(**options, budget_limit_rub=74).embed_texts(texts, batch_size=1)
    assert calls == []
    with pytest.raises(RuntimeError, match="connection error"):
        CloudRuEmbeddingClient(**options, budget_limit_rub=75).embed_texts(texts, batch_size=1)
    assert len(calls) == 2
    restarted = CloudRuEmbeddingClient(**options, budget_limit_rub=75)
    assert restarted.total_spent_rub() == 40
    with pytest.raises(BudgetExceeded):
        restarted.embed_texts(texts, batch_size=1)
    assert len(calls) == 2
