import copy
import itertools
import json
from pathlib import Path

import networkx as nx
import pytest

from mico_network.cloudru_chat import CloudRuChatClient, chat_usage, cost_rub
from mico_network.cloudru_client import BudgetExceeded, CloudRuConnectionError, CloudRuHTTPError
from mico_network.prerequisite_graphs import compare_edges, directed_summary, prediction_graph, repair_cycles, strength_graph
from mico_network.prerequisites import directed_edge, evaluate_benchmark, order_sensitivity, validate_response


def result(relation, strength=None, confidence=0.8):
    return {"relation": relation, "strength": strength, "confidence": confidence, "explanation": "Short reason."}


def response(content, finish="stop"):
    return {
        "choices": [{"finish_reason": finish, "message": {"content": json.dumps(content)}}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 30, "total_tokens": 70,
                  "completion_tokens_details": {"reasoning_tokens": 20}},
    }


@pytest.mark.parametrize(
    "content",
    [result("A_TO_B"), result("NONE", "required"), result("UNCERTAIN", confidence=True),
     result("B_TO_A", "helpful", float("nan")), result("N/A"), result([], None)],
)
def test_invalid_classification(content):
    with pytest.raises((ValueError, TypeError)):
        validate_response(response(content))


def test_reasoning_is_counted_once_and_missing_details_stay_unknown():
    body = response(result("B_TO_A", "required"))
    parsed = validate_response(body)
    assert directed_edge(parsed, "A", "B") == ("B", "A")
    assert directed_edge(parsed, "B", "A") == ("A", "B")
    with pytest.raises(ValueError):
        validate_response(response(parsed, finish="length"))
    usage = chat_usage(body)
    assert usage["reasoning_tokens"] == 20
    assert usage["visible_completion_tokens"] == 10
    assert cost_rub(usage["prompt_tokens"], usage["completion_tokens"]) == pytest.approx((40*15.86 + 30*61)/1e6)
    del body["usage"]["completion_tokens_details"]
    assert chat_usage(body)["reasoning_tokens"] is None
    assert chat_usage(body)["visible_completion_tokens"] is None


def make_request():
    return {
        "model": "openai/gpt-oss-120b", "max_completion_tokens": 100, "temperature": 0,
        "messages": [{"role": "user", "content": "A, B"}],
    }


def test_chat_invalid_answer_retries_and_success_is_cached(monkeypatch, tmp_path):
    client = CloudRuChatClient(tmp_path, 100)
    calls = []

    def send(path, payload, reserve):
        request_id = reserve()
        calls.append(request_id)
        if len(calls) == 1:
            return response(result("NONE", "required")), request_id
        return response(result("B_TO_A", "helpful")), request_id

    monkeypatch.setattr(client, "_request_json", send)
    monkeypatch.setattr("time.sleep", lambda _: None)
    request = make_request()
    record = client.classify(request, "v1", validate_response)
    assert record["result"]["relation"] == "B_TO_A"
    assert [row["state"] for row in record["attempts"]] == ["invalid_response", "valid"]
    resumed = CloudRuChatClient(tmp_path, 100)
    assert resumed.classify(request, "v1", validate_response) == record
    assert resumed.preflight([request], "v1") == 0
    assert resumed.ledger.total() == pytest.approx(2 * cost_rub(40, 30))
    updated = copy.deepcopy(request)
    updated["temperature"] = 0.1
    assert resumed.read(updated, "v1") is None
    assert resumed.read(request, "v2") is None
    updated = copy.deepcopy(request)
    updated["messages"][0]["content"] = "B, A"
    assert resumed.read(updated, "v1") is None
    assert len(calls) == 2


def test_chat_budget_with_unknown_usage_persists_across_restarts(monkeypatch, tmp_path):
    request = make_request()
    client = CloudRuChatClient(tmp_path, 0.014)
    one = client._maximum(request)[2]
    assert one < 0.014 < one * 2
    with pytest.raises(BudgetExceeded):
        client.preflight([request], "v1")

    def fail(path, payload, reserve):
        reserve()
        raise CloudRuConnectionError("timeout")

    monkeypatch.setattr(client, "_request_json", fail)
    monkeypatch.setattr("time.sleep", lambda _: None)
    with pytest.raises(BudgetExceeded):
        client.classify(request, "v1", validate_response)
    resumed = CloudRuChatClient(tmp_path, 0.014)
    assert resumed.ledger.total() == pytest.approx(one)
    assert len(resumed.read(request, "v1")["attempts"]) == 1


def test_chat_expired_key_stops_and_resume_retains_reservation(monkeypatch, tmp_path):
    request = make_request()
    client = CloudRuChatClient(tmp_path, 100)

    def rejected(path, payload, reserve):
        reserve()
        raise CloudRuHTTPError(403)

    monkeypatch.setattr(client, "_request_json", rejected)
    with pytest.raises(CloudRuHTTPError):
        client.classify(request, "v1", validate_response)
    assert len(client.read(request, "v1")["attempts"]) == 1

    def accepted(path, payload, reserve):
        return response(result("NONE")), reserve()

    resumed = CloudRuChatClient(tmp_path, 100)
    monkeypatch.setattr(resumed, "_request_json", accepted)
    record = resumed.classify(request, "v1", validate_response)
    assert record["result"]["relation"] == "NONE"
    assert len(record["attempts"]) == 2
    assert resumed.ledger.total() == pytest.approx(resumed._maximum(request)[2] + cost_rub(40, 30))


def labeled(a, b, label, dependency="none", negative="none"):
    return {
        "source_concept_id": a, "target_concept_id": b, "source_name": a, "target_name": b,
        "label": label, "dependency_type": dependency, "negative_type": negative,
    }


def record(a, b, outcome):
    return {"a": a, "b": b, "result": outcome}


def test_directed_metrics_include_abstentions_and_score_only_labeled_directions():
    rows = [
        labeled("A", "B", "positive", "direct"),
        labeled("B", "A", "negative", negative="reversed_positive"),
        labeled("C", "D", "negative", negative="independent_negative"),
        labeled("E", "F", "positive", "transitive"),
        labeled("G", "H", "negative", negative="independent_negative"),
    ]
    predictions = [
        record("B", "A", result("B_TO_A", "helpful")),
        record("C", "D", result("B_TO_A", "required")),
        record("E", "F", result("UNCERTAIN")),
        record("G", "H", None),
    ]
    scores = {("A", "B"): 0.1, ("C", "D"): 0.2, ("E", "F"): 0.3, ("G", "H"): 0.4}
    metrics, detail = evaluate_benchmark(rows, predictions, scores, [0.2, 0.3, 0.4])
    assert len(detail) == 5
    assert [(row["source"], row["target"]) for row in detail].count(("D", "C")) == 0
    assert metrics["overall"] == {
        "n": 5, "tp": 1, "fp": 0, "fn": 1, "tn": 3,
        "precision": 1.0, "recall": 0.5, "f1": pytest.approx(2/3),
        "accuracy": 0.8, "balanced_accuracy": 0.75,
    }
    assert metrics["conditional"]["n"] == 3
    assert metrics["accuracy_abstentions_wrong"] == 0.6
    assert metrics["coverage_pairs"] == 0.5
    assert metrics["independent_negative_pairs"]["incorrect_direction"] == 1
    assert metrics["uncertain_pairs"] == metrics["technical_error_pairs"] == 1
    assert metrics["by_dependency"]["direct"]["n"] == 2
    assert metrics["by_dependency"]["transitive"]["fn"] == 1
    assert sum(group["n"] for group in metrics["by_similarity"]) == len(rows)


def test_order_sensitivity_compares_real_directions():
    original = [record("A", "B", result("A_TO_B", "required")),
                record("C", "D", result("A_TO_B", "helpful"))]
    swapped = [record("B", "A", result("B_TO_A", "helpful")),
               record("D", "C", result("A_TO_B", "helpful"))]
    metrics = order_sensitivity(original, swapped)
    assert metrics["matching_all"] == metrics["direction_flips"] == 1


def test_cycle_repair_keeps_required_edges_and_records_deterministic_reason():
    concepts = {node: node for node in "ABCD"}
    records = [
        record("A", "B", result("A_TO_B", "required", 0.7)),
        record("B", "C", result("A_TO_B", "required", 0.7)),
        record("A", "C", result("B_TO_A", "helpful", 0.99)),
    ]
    raw = prediction_graph(concepts, records)
    assert directed_summary(raw)["cyclic_components"] == [["A", "B", "C"]]
    dag, removed = repair_cycles(raw)
    assert set(dag.edges) == {("A", "B"), ("B", "C")}
    assert removed[0]["path_from_target_to_source"] == ["A", "B", "C"]
    assert repair_cycles(prediction_graph(concepts, records[::-1]))[1] == removed
    assert list(nx.isolates(dag)) == ["D"]
    assert directed_summary(dag)["max_path_edges"] == 2
    assert list(strength_graph(raw, "helpful").edges) == [("C", "A")]
    comparison = compare_edges(raw, [
        labeled("A", "B", "positive"), labeled("B", "C", "negative"), labeled("A", "C", "positive"),
    ])
    assert {edge: comparison.edges[edge]["status"] for edge in comparison.edges} == {
        ("A", "B"): "confirmed", ("B", "C"): "labeled_error",
        ("C", "A"): "unlabeled_prediction", ("A", "C"): "missed",
    }


def test_frozen_selection_and_full_pair_coverage():
    root = Path(__file__).resolve().parents[1]
    plan = json.loads((root / "experiments/p5/selection.json").read_text())
    ids = {row["id"] for row in plan["graph_concepts"]}
    assert len(ids) == 30
    assert len(list(itertools.combinations(ids, 2))) == 435
    assert len(plan["smoke_pairs"]) == 12
    assert plan["reversed_order_pairs"] == plan["smoke_pairs"]
    assert len(plan["mico_selection"]) == 15
