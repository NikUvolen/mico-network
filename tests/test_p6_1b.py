import json

import networkx as nx
import pytest

from mico_network.cloudru_client import BudgetExceeded
from mico_network.data_io import ROOT_DIR
from mico_network.gigachat import AttemptLedger
from mico_network.p6_1b import overlap, quality, variants
from mico_network.prerequisite_graphs import prediction_graph


def test_reachability_does_not_make_helpful_strict_or_unlabeled_negative():
    g = nx.DiGraph()
    g.add_edge("a", "b", strength="required", confidence=0.9)
    g.add_edge("b", "c", strength="helpful", confidence=0.9)
    g.add_edge("c", "a", strength="helpful", confidence=0.5)
    graphs, removed = variants(g)
    assert [(e["source"], e["target"]) for e in removed["full"]] == [("c", "a")]
    assert not removed["strict"]
    assert ("a", "c") in graphs["full_closure"].edges
    assert ("a", "c") not in graphs["strict_closure"].edges
    assert graphs["full_reduction"].edges == graphs["full"].edges
    rows = [dict(source_concept_id="a", target_concept_id="c", label="positive"),
            dict(source_concept_id="c", target_concept_id="a", label="negative")]
    assert quality(g, rows)["counts"] == dict(confirmed=0, labeled_error=1, missed=1, unlabeled_prediction=2)
    result = quality(graphs["full_closure"], rows)
    assert result["metrics"]["n"] == 2 and result["metrics"]["f1"] == 1
    assert result["counts"]["unlabeled_prediction"] == 2


def test_directed_overlap_counts_opposites_separately():
    gpt = nx.DiGraph([("a", "b"), ("b", "c")])
    giga = nx.DiGraph([("b", "a"), ("b", "c")])
    result = overlap(gpt, giga)
    assert result["jaccard"] == 1 / 3 and result["shared"] == [("b", "c")]
    assert result["reversed_from_gpt"] == [("a", "b")]


def test_stage_limit_includes_checks_and_unsettled_retries(tmp_path):
    ledger = AttemptLedger(tmp_path / "log", 0)
    ledger.attempt_limit = 2
    ledger.settle(ledger.reserve(0, tag="GET /models"), 0)
    ledger.reserve(0, cache_key="pair")
    with pytest.raises(BudgetExceeded):
        ledger.reserve(0, cache_key="pair")


def test_saved_giga_work_graphs_match_435_predictions():
    out = ROOT_DIR / "outputs/p6_1b"
    spec = json.loads((out / "p6_1c_inputs.json").read_text())
    assert spec["concepts"] == json.loads((ROOT_DIR / "outputs/p5/p6_inputs.json").read_text())["concepts"]
    names = {c["id"]: c["name"] for c in spec["concepts"]}
    predictions = json.loads((out / "predictions.json").read_text())
    assert len(predictions) == len({(p["a"], p["b"]) for p in predictions if p["a"] < p["b"]}) == 435
    expected, _ = variants(prediction_graph(names, predictions))
    for variant, key in (("full", "predicted_dag"), ("strict", "strict_dag")):
        graph = nx.read_gexf(ROOT_DIR / spec[key])
        assert nx.is_directed_acyclic_graph(graph)
        assert nx.get_node_attributes(graph, "label") == names
        assert graph.edges == expected[variant].edges
        assert nx.transitive_closure_dag(graph).edges == nx.transitive_closure_dag(
            expected[variant + "_reduction"]
        ).edges
