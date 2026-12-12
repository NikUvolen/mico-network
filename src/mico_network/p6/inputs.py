"""Validate saved AL-CPL artifacts. Only plain IDs and stripped work graphs leave here."""

import json
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from mico_network.data_io import ROOT_DIR, sha256_file


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs():
    manifest = "outputs/p5/p6_inputs.json"
    spec = json.loads((ROOT_DIR / manifest).read_text())
    names = {row["id"]: row["name"] for row in spec["concepts"]}
    ids = sorted(names)
    data = "data/processed/al_cpl/"
    matrix = "outputs/metrics/similarity/alcpl_dm_qwen3_embedding_similarity."
    predictions = "outputs/p5/graph_predictions.json"
    knn = "outputs/graphs/alcpl_dm/alcpl_dm_qwen3_embedding_union_knn.gexf"
    paths = {k: spec[k] for k in ("reference_dag", "predicted_dag", "semantic_graph")}
    paths["strict_dag"] = "outputs/graphs/p5/alcpl_required.gexf"
    sources = [
        manifest,
        *paths.values(),
        predictions,
        data + "concepts.csv",
        data + "prerequisites.csv",
        knn,
        matrix + "csv",
        matrix + "npy",
    ]
    hashes = {p: sha256_file(ROOT_DIR / p) for p in sources}

    concepts = pd.read_csv(ROOT_DIR / data / "concepts.csv").query("domain == 'data_mining'")
    lookup = concepts.set_index("concept_id").concept_name
    require(
        len(ids) == len(spec["concepts"]) == 30 and lookup.loc[ids].to_dict() == names,
        "AL-CPL concept mismatch",
    )
    graphs = {}
    for key, count in zip(paths, (41, 148, 23, 108), strict=True):
        graph = nx.read_gexf(ROOT_DIR / paths[key])
        require(
            sorted(graph) == ids
            and nx.get_node_attributes(graph, "label") == names
            and graph.number_of_edges() == count
            and not graph.is_multigraph()
            and not nx.number_of_selfloops(graph),
            key,
        )
        if key.endswith("_dag"):
            require(nx.is_directed_acyclic_graph(graph), key)
        else:
            require(not graph.is_directed(), key)
        graphs[key] = graph

    reference = graphs["reference_dag"]
    rows = pd.read_csv(ROOT_DIR / data / "prerequisites.csv").query("label == 'positive'")
    positive = nx.DiGraph()
    positive.add_nodes_from(ids)
    positive.add_edges_from(
        (a, b)
        for a, b in zip(rows.source_concept_id, rows.target_concept_id)
        if a in names and b in names
    )
    require(reference.edges == nx.transitive_reduction(positive).edges, "reference order")

    pred = json.loads((ROOT_DIR / predictions).read_text())["predictions"]
    require(
        len(pred) == 435
        and {tuple(sorted((p["a"], p["b"]))) for p in pred} == set(combinations(ids, 2)),
        "P5 coverage",
    )
    expected = {}
    for p in pred:
        result = p["result"]
        a, b = p["a"], p["b"]
        if result["relation"] == "NONE":
            continue
        edge = {"A_TO_B": (a, b), "B_TO_A": (b, a)}[result["relation"]]
        require(result["strength"] in ("required", "helpful"), "strength")
        expected[edge] = result["strength"]
    strict = {edge: s for edge, s in expected.items() if s == "required"}
    for key, edges in (("predicted_dag", expected), ("strict_dag", strict)):
        require(nx.get_edge_attributes(graphs[key], "strength") == edges, key + " direction")

    full = pd.read_csv(ROOT_DIR / (matrix + "csv"), index_col=0)
    values = np.load(ROOT_DIR / (matrix + "npy"))
    require(
        list(full.index) == list(full.columns) == list(lookup.index)
        and values.shape == (120, 120)
        and np.array_equal(full.values, values)
        and np.isfinite(values).all()
        and np.allclose(values, values.T)
        and np.allclose(np.diag(values), 1)
        and np.abs(values).max() <= 1.000001,
        "Qwen3 axes / values",
    )
    sub = full.loc[ids, ids]
    sparse = graphs["semantic_graph"]
    union = nx.read_gexf(ROOT_DIR / knn).subgraph(ids)
    require(
        sparse.edges == union.edges
        and all(
            np.isclose(sparse[a][b]["weight"], sub.at[a, b], atol=1e-8, rtol=0)
            and sparse[a][b]["weight"] == union[a][b]["weight"]
            for a, b in sparse.edges
        ),
        "Qwen3 graph / weights",
    )

    # Discard ALL attributes including GEXF coordinates, edge IDs and explanations.
    def bare(edges):
        g = nx.DiGraph()
        g.add_nodes_from(ids)
        g.add_edges_from(sorted(edges))
        return g

    semantic = nx.Graph()
    semantic.add_nodes_from(ids)
    semantic.add_weighted_edges_from((a, b, d["weight"]) for a, b, d in sparse.edges(data=True))
    return bare(reference.edges), bare(expected), bare(strict), semantic, sub, hashes
