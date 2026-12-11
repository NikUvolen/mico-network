import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from mico_network.data_io import (
    ROOT_DIR,
    build_mico_card_texts,
    load_mico_cards,
)
from mico_network.graph_builder import build_semantic_graph, evaluate_graph_on_mico_pairs, tune_on_mico_dev
from mico_network.network_analysis import compute_network_metrics, run_louvain_and_stability
from mico_network.vectorization import validate_similarity_matrix


def test_mico_card_text_excludes_metadata() -> None:
    cards = load_mico_cards()
    texts = build_mico_card_texts(cards)
    assert len(texts) == 45
    for idx, row in cards.iterrows():
        t = texts[idx]
        assert str(row["concept"]) in t
        assert str(row["card_id"]) not in t
        # Difficulty tokens must never appear in semantic input text
        assert str(row["difficulty"]) not in t
        # Topic string must not be prepended as metadata label
        assert not t.startswith(str(row["topic"]))


def test_mico_frozen_splits_disjoint_and_complete() -> None:
    dev = pd.read_csv(ROOT_DIR / "data/processed/mico/splits/semantic_dev.csv")
    ev = pd.read_csv(ROOT_DIR / "data/processed/mico/splits/semantic_eval.csv")
    all_sem = pd.read_csv(ROOT_DIR / "data/reference/semantic_relations.csv")

    dev_pairs = set(zip(dev["card_a"], dev["card_b"]))
    ev_pairs = set(zip(ev["card_a"], ev["card_b"]))
    all_pairs = set(zip(all_sem["card_a"], all_sem["card_b"]))

    assert dev_pairs.isdisjoint(ev_pairs)
    assert dev_pairs | ev_pairs == all_pairs


def test_saved_similarity_matrices_valid() -> None:
    sim_dir = ROOT_DIR / "outputs/metrics/similarity"
    for contour, expected_n in [("mico", 45), ("alcpl_dm", 120)]:
        for method in ("tfidf", "e5_small", "qwen3_embedding"):
            sim = np.load(sim_dir / f"{contour}_{method}_similarity.npy")
            validate_similarity_matrix(sim, expected_n)


def test_graph_builders_invariants() -> None:
    sim = np.array(
        [
            [1.0, 0.9, 0.2, 0.1],
            [0.9, 1.0, 0.8, 0.1],
            [0.2, 0.8, 1.0, 0.7],
            [0.1, 0.1, 0.7, 1.0],
        ],
        dtype=np.float64,
    )
    ids = ["A", "B", "C", "D"]
    g_thr = build_semantic_graph(sim, ids, "threshold", tau=0.75)
    g_uknn = build_semantic_graph(sim, ids, "union_knn", k=1)
    g_mknn = build_semantic_graph(sim, ids, "mutual_knn", k=1)
    g_hyb = build_semantic_graph(sim, ids, "hybrid_knn_threshold", k=1, tau=0.75)

    assert set(g_mknn.edges()).issubset(set(g_uknn.edges()))
    assert set(g_hyb.edges()).issubset(set(g_uknn.edges()))
    assert set(g_hyb.edges()).issubset(set(g_thr.edges()))
    for g in (g_thr, g_uknn, g_mknn, g_hyb):
        assert not g.is_directed()
        assert nx.number_of_selfloops(g) == 0


def test_mico_tuning_is_independent_of_eval_pair_membership() -> None:
    ids = ["A", "B", "C", "D"]
    sim = np.eye(4)
    sim[0, 1] = sim[1, 0] = 0.9
    sim[2, 3] = sim[3, 2] = 0.6
    dev = pd.DataFrame([{"card_a": "A", "card_b": "B", "label": "positive"}])
    grid, winners = tune_on_mico_dev(sim, ids, dev, tau_grid=[0.5, 0.8], k_grid=[2])

    dense = build_semantic_graph(sim, ids, "threshold", tau=0.5)
    assert evaluate_graph_on_mico_pairs(dense, dev, {("A", "B")}).unlabeled_predicted == 1
    assert evaluate_graph_on_mico_pairs(dense, dev, {("A", "B"), ("C", "D")}).unlabeled_predicted == 0
    assert list(grid.loc[grid["builder"] == "threshold", "dev_f1"]) == [1, 1]
    assert winners["threshold"]["tau"] == 0.8


def test_louvain_and_metrics_deterministic_and_no_secret_leak() -> None:
    g = nx.Graph()
    g.add_weighted_edges_from(
        [
            ("A", "B", 0.9),
            ("B", "C", 0.85),
            ("A", "C", 0.8),
            ("D", "E", 0.9),
            ("E", "F", 0.85),
            ("D", "F", 0.8),
            ("C", "D", 0.2),
        ]
    )
    order = ["A", "B", "C", "D", "E", "F"]
    res1 = run_louvain_and_stability(g, order, seeds=(42, 43))
    res2 = run_louvain_and_stability(g, order, seeds=(42, 43))
    assert res1["primary_labels"] == res2["primary_labels"]
    topo = compute_network_metrics(g)
    assert topo["nodes"] == 6
    assert topo["edges"] == 7

    # Ensure Cloud.ru logs & P2 summary never leak secrets
    p2_json = (ROOT_DIR / "outputs/metrics/p2_vectorization_summary.json").read_text(encoding="utf-8")
    assert "CLOUDRU_API_KEY" not in p2_json
    assert "Bearer" not in p2_json


def test_reference_dag_tr_gexf_preserves_120_nodes() -> None:
    dag = nx.read_gexf(ROOT_DIR / "outputs/graphs/alcpl_dm/alcpl_dm_reference_dag_tr.gexf")
    assert dag.is_directed()
    assert dag.number_of_nodes() == 120
    assert dag.number_of_edges() == 112
    assert nx.is_directed_acyclic_graph(dag)
