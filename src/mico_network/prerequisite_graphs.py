"""Directed graph construction and cycle repair for P5."""

from __future__ import annotations

from collections import defaultdict

import networkx as nx

from mico_network.prerequisites import directed_edge


def prediction_graph(concepts: dict[str, str], records: list[dict]) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from((key, {"label": name}) for key, name in concepts.items())
    for record in records:
        result = record["result"]
        edge = directed_edge(result, record["a"], record["b"])
        if edge:
            graph.add_edge(*edge, **{key: result[key] for key in ("strength", "confidence", "explanation")})
    return graph


def strength_graph(raw: nx.DiGraph, strength: str) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(raw.nodes(data=True))
    graph.add_edges_from((u, v, attrs) for u, v, attrs in raw.edges(data=True) if attrs["strength"] == strength)
    return graph


def repair_cycles(raw: nx.DiGraph) -> tuple[nx.DiGraph, list[dict]]:
    dag = nx.DiGraph()
    dag.add_nodes_from(raw.nodes(data=True))
    removed = []
    edges = sorted(raw.edges(data=True), key=lambda edge: (
        edge[2]["strength"] != "required", -edge[2]["confidence"], edge[0], edge[1]
    ))
    for a, b, attrs in edges:
        if nx.has_path(dag, b, a):
            removed.append({"source": a, "target": b, **attrs,
                            "reason": "would_close_cycle",
                            "path_from_target_to_source": nx.shortest_path(dag, b, a)})
        else:
            dag.add_edge(a, b, **attrs)
    return dag, removed


def directed_summary(graph: nx.DiGraph) -> dict:
    components = sorted((sorted(part) for part in nx.strongly_connected_components(graph)),
                        key=lambda part: (-len(part), part))
    cycles = [part for part in components if len(part) > 1 or graph.has_edge(part[0], part[0])]
    return {
        "nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
        "weak_components": nx.number_weakly_connected_components(graph),
        "strong_components": len(components),
        "isolates": sorted(nx.isolates(graph)),
        "in_degree": dict(sorted(graph.in_degree())),
        "out_degree": dict(sorted(graph.out_degree())),
        "cyclic_components": cycles,
        "max_path_edges": nx.dag_longest_path_length(graph) if not cycles and graph else None,
    }


def hierarchy(graph: nx.DiGraph) -> dict[str, dict]:
    depths = {}
    layers = defaultdict(list)
    for vertex in nx.lexicographical_topological_sort(graph):
        depths[vertex] = max((depths[parent] + 1 for parent in graph.predecessors(vertex)), default=0)
        layers[depths[vertex]].append(vertex)
    return {
        vertex: {"position": {"x": (index - (len(layer) - 1) / 2) * 265.0, "y": -depth * 95.0, "z": 0.0},
                 "size": 8.0, "color": {"r": 171, "g": 212, "b": 231, "a": 1.0}}
        for depth, layer in layers.items() for index, vertex in enumerate(layer)
    }


def compare_edges(raw: nx.DiGraph, reference_rows: list[dict]) -> nx.DiGraph:
    labels = {
        (row["source_concept_id"], row["target_concept_id"]): row["label"]
        for row in reference_rows
    }
    graph = nx.DiGraph()
    graph.add_nodes_from(raw.nodes(data=True))
    colors = {
        "confirmed": (48, 132, 98),
        "labeled_error": (187, 56, 48),
        "missed": (115, 91, 174),
        "unlabeled_prediction": (118, 130, 142),
    }
    for a, b in sorted(set(raw.edges) | {edge for edge, label in labels.items() if label == "positive"}):
        if raw.has_edge(a, b):
            status = {"positive": "confirmed", "negative": "labeled_error"}.get(
                labels.get((a, b)), "unlabeled_prediction"
            )
        else:
            status = "missed"
        r, g, blue = colors[status]
        graph.add_edge(a, b, status=status, viz={"color": {"r": r, "g": g, "b": blue, "a": 0.8}})
    return graph
