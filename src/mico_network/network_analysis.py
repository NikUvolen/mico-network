"""P4: Network topology metrics, Louvain community detection, stability, and ARI/NMI."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def compute_network_metrics(graph: nx.Graph) -> dict[str, object]:
    """Compute topological and weighted network metrics.

    Note: shortest paths for betweenness centrality use unweighted topological hop
    distances (weight=None), NOT semantic similarity directly as a distance.
    """
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    degrees = [d for _, d in graph.degree()]
    weighted_degrees = [d for _, d in graph.degree(weight="weight")]
    isolates = list(nx.isolates(graph))

    if n_edges > 0:
        pagerank = nx.pagerank(graph, weight="weight")
        # Strictly unweighted topological shortest paths (do NOT use similarity as distance)
        betweenness = nx.betweenness_centrality(graph, weight=None, normalized=True)
        clustering_unweighted = nx.average_clustering(graph)
        clustering_weighted = nx.average_clustering(graph, weight="weight")
    else:
        pagerank = {n: 1.0 / n_nodes for n in graph.nodes()} if n_nodes > 0 else {}
        betweenness = {n: 0.0 for n in graph.nodes()}
        clustering_unweighted = 0.0
        clustering_weighted = 0.0

    top_pagerank = sorted(pagerank.items(), key=lambda kv: (-kv[1], str(kv[0])))[:5]
    top_betweenness = sorted(betweenness.items(), key=lambda kv: (-kv[1], str(kv[0])))[:5]

    return {
        "nodes": int(n_nodes),
        "edges": int(n_edges),
        "density": round(float(nx.density(graph)), 4),
        "avg_degree": round(float(np.mean(degrees)) if degrees else 0.0, 4),
        "avg_weighted_degree": round(float(np.mean(weighted_degrees)) if weighted_degrees else 0.0, 4),
        "avg_pagerank": round(float(np.mean(list(pagerank.values()))) if pagerank else 0.0, 6),
        "max_pagerank": round(float(np.max(list(pagerank.values()))) if pagerank else 0.0, 4),
        "avg_betweenness": round(float(np.mean(list(betweenness.values()))) if betweenness else 0.0, 4),
        "max_betweenness": round(float(np.max(list(betweenness.values()))) if betweenness else 0.0, 4),
        "avg_clustering": round(float(clustering_unweighted), 4),
        "avg_clustering_weighted": round(float(clustering_weighted), 4),
        "connected_components": int(nx.number_connected_components(graph)) if n_nodes > 0 else 0,
        "isolated_nodes": int(len(isolates)),
        "isolated_fraction": round(float(len(isolates) / n_nodes) if n_nodes > 0 else 0.0, 4),
        "top_pagerank": [(str(k), round(float(v), 4)) for k, v in top_pagerank],
        "top_betweenness": [(str(k), round(float(v), 4)) for k, v in top_betweenness],
        "node_pagerank": pagerank,
        "node_betweenness": betweenness,
    }


def compute_directed_dag_metrics(dag: nx.DiGraph) -> dict[str, object]:
    """Compute network metrics on the reference AL-CPL transitively reduced DAG."""
    if not nx.is_directed_acyclic_graph(dag):
        raise ValueError("Expected a directed acyclic graph.")
    n_nodes = dag.number_of_nodes()
    n_edges = dag.number_of_edges()
    in_degs = [d for _, d in dag.in_degree()]
    out_degs = [d for _, d in dag.out_degree()]
    tot_degs = [d for _, d in dag.degree()]
    isolates = list(nx.isolates(dag))
    pagerank = nx.pagerank(dag) if n_edges > 0 else {n: 1.0 / n_nodes for n in dag.nodes()}
    betweenness = nx.betweenness_centrality(dag, normalized=True) if n_edges > 0 else {n: 0.0 for n in dag.nodes()}
    clustering = nx.average_clustering(dag.to_undirected()) if n_edges > 0 else 0.0
    longest_path = nx.dag_longest_path_length(dag) if n_edges > 0 else 0

    return {
        "nodes": int(n_nodes),
        "edges": int(n_edges),
        "density": round(float(nx.density(dag)), 4),
        "avg_degree": round(float(np.mean(tot_degs)), 4),
        "avg_in_degree": round(float(np.mean(in_degs)), 4),
        "avg_out_degree": round(float(np.mean(out_degs)), 4),
        "max_in_degree": int(np.max(in_degs)),
        "max_out_degree": int(np.max(out_degs)),
        "avg_clustering_undirected": round(float(clustering), 4),
        "weakly_connected_components": int(nx.number_weakly_connected_components(dag)),
        "isolated_nodes": int(len(isolates)),
        "isolated_fraction": round(float(len(isolates) / n_nodes), 4),
        "longest_dag_path_length": int(longest_path),
        "top_pagerank": [
            (str(k), round(float(v), 4))
            for k, v in sorted(pagerank.items(), key=lambda kv: (-kv[1], str(kv[0])))[:5]
        ],
        "top_betweenness": [
            (str(k), round(float(v), 4))
            for k, v in sorted(betweenness.items(), key=lambda kv: (-kv[1], str(kv[0])))[:5]
        ],
    }


def _labels_from_communities(node_order: list[str], communities: list[set[str]]) -> list[int]:
    node_to_comm: dict[str, int] = {}
    for cid, comm in enumerate(communities):
        for node in comm:
            node_to_comm[node] = cid
    return [node_to_comm[n] for n in node_order]


def run_louvain_and_stability(
    graph: nx.Graph,
    node_order: list[str],
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    resolution: float = 1.0,
    ground_truth_labels: list[str] | None = None,
) -> dict[str, object]:
    """Run Louvain community detection across multiple seeds and measure stability (+ ARI/NMI if provided)."""
    if graph.number_of_edges() == 0:
        singleton_labels = list(range(len(node_order)))
        ari = adjusted_rand_score(ground_truth_labels, singleton_labels) if ground_truth_labels else None
        nmi = normalized_mutual_info_score(ground_truth_labels, singleton_labels) if ground_truth_labels else None
        return {
            "num_communities_mean": float(len(node_order)),
            "modularity_mean": 0.0,
            "modularity_std": 0.0,
            "stability_pairwise_ari_mean": 1.0,
            "stability_pairwise_ari_min": 1.0,
            "ari_vs_topics": round(float(ari), 4) if ari is not None else None,
            "nmi_vs_topics": round(float(nmi), 4) if nmi is not None else None,
            "primary_labels": singleton_labels,
        }

    partitions: list[list[int]] = []
    modularities: list[float] = []
    num_comms: list[int] = []

    for seed in seeds:
        comms = nx.community.louvain_communities(
            graph,
            weight="weight",
            resolution=resolution,
            seed=seed,
        )
        # Sort communities deterministically by smallest node ID
        comms_sorted = sorted((set(c) for c in comms), key=lambda c: min(str(x) for x in c))
        mod = nx.community.modularity(graph, comms_sorted, weight="weight", resolution=resolution)
        partitions.append(_labels_from_communities(node_order, comms_sorted))
        modularities.append(float(mod))
        num_comms.append(len(comms_sorted))

    pairwise_aris: list[float] = []
    for i in range(len(partitions)):
        for j in range(i + 1, len(partitions)):
            pairwise_aris.append(float(adjusted_rand_score(partitions[i], partitions[j])))

    primary = partitions[0]
    ari_gt = (
        round(float(adjusted_rand_score(ground_truth_labels, primary)), 4)
        if ground_truth_labels is not None
        else None
    )
    nmi_gt = (
        round(float(normalized_mutual_info_score(ground_truth_labels, primary)), 4)
        if ground_truth_labels is not None
        else None
    )

    return {
        "num_communities_primary": int(num_comms[0]),
        "num_communities_mean": round(float(np.mean(num_comms)), 2),
        "modularity_primary": round(float(modularities[0]), 4),
        "modularity_mean": round(float(np.mean(modularities)), 4),
        "modularity_std": round(float(np.std(modularities)), 4),
        "stability_pairwise_ari_mean": round(float(np.mean(pairwise_aris)), 4),
        "stability_pairwise_ari_min": round(float(np.min(pairwise_aris)), 4),
        "ari_vs_topics": ari_gt,
        "nmi_vs_topics": nmi_gt,
        "primary_labels": primary,
    }
