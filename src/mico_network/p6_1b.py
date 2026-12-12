"""Directed comparisons on the frozen P5 subset. No LLM calls."""

from collections import Counter

import networkx as nx

from mico_network.prerequisite_graphs import compare_edges, directed_summary, repair_cycles, strength_graph
from mico_network.prerequisites import binary_metrics, ratio


def structure(graph):
    s = directed_summary(graph)
    strengths = Counter(nx.get_edge_attributes(graph, "strength").values())
    return dict(s, density=nx.density(graph), mean_in_degree=s["edges"] / s["nodes"],
                mean_out_degree=s["edges"] / s["nodes"],
                required=strengths["required"] if strengths else None,
                helpful=strengths["helpful"] if strengths else None)


def quality(graph, rows):
    labels = {(r["source_concept_id"], r["target_concept_id"]): r["label"] for r in rows}
    if len(labels) != len(rows) or not set(labels.values()) <= {"positive", "negative"}:
        raise ValueError("Invalid reference labels")
    comparison = compare_edges(graph, rows)
    status = dict.fromkeys(("confirmed", "labeled_error", "missed", "unlabeled_prediction"), 0)
    for _, _, attrs in comparison.edges(data=True):
        status[attrs["status"]] += 1
    metrics = binary_metrics([v == "positive" for v in labels.values()], [e in graph.edges for e in labels])
    return dict(metrics=metrics, counts=status)


def overlap(gpt, giga):
    if set(gpt) != set(giga):
        raise ValueError("Node sets differ")
    a, b = set(gpt.edges), set(giga.edges)
    return dict(shared=sorted(a & b), gpt_only=sorted(a - b), giga_only=sorted(b - a),
                reversed_from_gpt=sorted((u, v) for u, v in a if (v, u) in b),
                union=len(a | b), jaccard=ratio(len(a & b), len(a | b)))


def variants(raw):
    graphs = {"raw": raw, "required": strength_graph(raw, "required"),
              "helpful": strength_graph(raw, "helpful")}
    removed = {}
    for kind, source in (("full", raw), ("strict", graphs["required"])):
        dag, removed[kind] = repair_cycles(source)
        graphs[kind] = dag
        graphs[kind + "_reduction"] = nx.transitive_reduction(dag)
        graphs[kind + "_closure"] = nx.transitive_closure_dag(dag)
    if graphs["strict"].edges != strength_graph(graphs["full"], "required").edges:
        raise ValueError("Inconsistent strict DAG")
    return graphs, removed


def analyze(graphs, rows):
    result = {}
    for name, g in graphs.items():
        stats = structure(g)
        if name.endswith(("_closure", "_reduction")):
            # Derived edges are not additional LLM strength judgements.
            stats["required"] = stats["helpful"] = None
        result[name] = dict(structure=stats, **quality(g, rows))
    return result
