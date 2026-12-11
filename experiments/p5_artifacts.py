"""Produce the local P5 evaluation and graph artifacts from saved predictions."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
from collections import Counter
from statistics import median

import networkx as nx
import numpy as np

from mico_network.cloudru_chat import write_json
from mico_network.prerequisite_graphs import (
    compare_edges, directed_summary, hierarchy, prediction_graph, repair_cycles, strength_graph,
)
from mico_network.prerequisites import binary_metrics, evaluate_benchmark, order_sensitivity, pair_key
from run_p5 import (
    CACHE, DATA, OUTPUT, ROOT_DIR, SPEC, concept_names, digest, read_csv, read_json, read_predictions,
    reference_graph, split_pairs, split_path,
)

GRAPH_DIR = ROOT_DIR / "outputs/graphs/p5"


def scores():
    matrix = np.load(ROOT_DIR / "outputs/metrics/similarity/alcpl_dm_qwen3_embedding_similarity.npy")
    ids = list(concept_names())
    return {
        pair_key(a, b): float(matrix[i, j])
        for i, a in enumerate(ids) for j, b in enumerate(ids) if i < j
    }


def baselines(rows: list[dict], dev: list[dict], similarity: dict) -> dict:
    dev_keys = [(row["source_concept_id"], row["target_concept_id"]) for row in dev]
    dev_scores = [similarity[pair_key(*key)] for key in dev_keys]
    dev_labels = [row["label"] == "positive" for row in dev]
    thresholds = sorted({1.00001, *dev_scores})
    threshold = max(thresholds, key=lambda value: (
        binary_metrics(dev_labels, [score >= value for score in dev_scores])["f1"], value
    ))
    keys = [(row["source_concept_id"], row["target_concept_id"]) for row in rows]
    labels = [row["label"] == "positive" for row in rows]
    rng = random.Random(42)
    random_edges = {pair if rng.randrange(2) == 0 else pair[::-1] for pair in split_pairs(rows)}
    return {
        "all_negative": binary_metrics(labels, [False] * len(labels)),
        "all_positive": binary_metrics(labels, [True] * len(labels)),
        "random_direction": binary_metrics(labels, [edge in random_edges for edge in keys]),
        "semantic": binary_metrics(labels, [similarity[pair_key(*key)] >= threshold for key in keys]),
        "semantic_threshold": threshold,
    }


def benchmark(stage: str) -> dict:
    predictions = OUTPUT / f"{stage}_predictions.json"
    if not predictions.exists():
        raise FileNotFoundError(f"Run {stage} before scoring")
    dev = read_csv(split_path("dev"))
    rows = read_csv(split_path(stage))
    similarity = scores()
    bounds = list(np.quantile([similarity[key] for key in split_pairs(dev)], [0.25, 0.5, 0.75]))
    metrics, detail = evaluate_benchmark(rows, read_predictions(stage), similarity, bounds)
    metrics["baselines"] = baselines(rows, dev, similarity)
    metrics["similarity_quartiles_dev"] = bounds
    write_json(OUTPUT / f"{stage}_metrics.json", metrics)
    if stage == "dev" and (OUTPUT / "order_predictions.json").exists():
        write_json(OUTPUT / "order_sensitivity.json",
                   order_sensitivity(read_predictions("smoke"), read_predictions("order")))
    with (OUTPUT / f"{stage}_directions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=detail[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(detail)
    return metrics


def freeze() -> None:
    target = SPEC / "eval-lock.json"
    if target.exists():
        raise RuntimeError("The evaluation protocol is already frozen")
    benchmark("dev")
    smoke = read_predictions("smoke")
    order = read_predictions("order")
    if len(smoke) != 12 or sum(row["result"] is not None for row in smoke) < 11:
        raise RuntimeError("Review at least 11 valid Cloud.ru smoke responses before freezing eval")
    if len(order) != 12 or len(read_predictions("dev")) != len(split_pairs(read_csv(split_path("dev")))):
        raise RuntimeError("Complete the predetermined dev and order stages before freezing eval")
    write_json(target, {
        "config_sha256": digest(SPEC / "config.json"),
        "selection_sha256": digest(SPEC / "selection.json"),
        "protocol_sha256": digest(SPEC / "protocol.md"),
        "dev_predictions_sha256": digest(OUTPUT / "dev_predictions.json"),
        "order_sensitivity_sha256": digest(OUTPUT / "order_sensitivity.json"),
    })


def export(graph: nx.Graph, name: str, positions: dict | None = None) -> None:
    ordered = graph.__class__()
    ordered.graph.update(graph.graph)
    ordered.add_nodes_from(sorted(graph.nodes(data=True)))
    edges = graph.edges(data=True)
    if not graph.is_directed():
        edges = [(*pair_key(a, b), attrs) for a, b, attrs in edges]
    ordered.add_edges_from(sorted(edges, key=lambda edge: edge[:2]))
    if positions:
        nx.set_node_attributes(ordered, positions, "viz")
    nx.write_gexf(ordered, GRAPH_DIR / f"{name}.gexf")


def fragment_nodes(reduced: nx.DiGraph) -> list[str]:
    selected = read_json(SPEC / "selection.json")["seed_path"].copy()
    neighbors = reduced.to_undirected()
    while len(selected) < 12:
        frontier = {v for u in selected for v in neighbors[u]} - set(selected)
        selected.append(min(frontier, key=lambda item: (-reduced.degree(item), item)))
    return selected


def exports(contour: str, concepts: dict, reference_rows: list[dict] | None = None) -> dict:
    stage = "graph" if contour == "alcpl" else "mico"
    predictions = read_predictions(stage)
    raw = prediction_graph(concepts, predictions)
    strict = strength_graph(raw, "required")
    helpful = strength_graph(raw, "helpful")
    dag, removed = repair_cycles(raw)
    positions = hierarchy(dag)
    summary = {}
    for graph, name in ((raw, "raw"), (strict, "required"), (helpful, "helpful"), (dag, "predicted_dag")):
        export(graph, f"{contour}_{name}", positions)
        summary[name] = directed_summary(graph)
    summary["removed_edges"] = removed
    summary["outcomes"] = dict(Counter(
        record["result"]["relation"] if record["result"] else "TECHNICAL_ERROR"
        for record in predictions
    ))
    if reference_rows is not None:
        comparison = compare_edges(raw, reference_rows)
        export(comparison, "alcpl_comparison", positions)
        summary["comparison"] = dict(Counter(attrs["status"] for *_, attrs in comparison.edges(data=True)))
        reference = reference_graph(concepts, reference_rows)
        reduced = nx.transitive_reduction(reference)
        reduced.add_nodes_from(reference.nodes(data=True))
        summary["reference_dag"] = directed_summary(reduced)
        fragment = dag.subgraph(fragment_nodes(reduced)).copy()
        readable = nx.transitive_reduction(fragment)
        readable.add_nodes_from(fragment.nodes(data=True))
        readable.add_edges_from((u, v, fragment[u][v]) for u, v in list(readable.edges))
        export(readable, "alcpl_defense", hierarchy(readable))
        summary["defense"] = directed_summary(readable)
    return summary


def reference_exports() -> tuple[dict, list[dict]]:
    plan = read_json(SPEC / "selection.json")
    concepts = {row["id"]: row["name"] for row in plan["graph_concepts"]}
    rows = [
        row for row in read_csv(DATA / "prerequisites.csv")
        if row["source_concept_id"] in concepts and row["target_concept_id"] in concepts
    ]
    reference = reference_graph(concepts, rows)
    reduced = nx.transitive_reduction(reference)
    reduced.add_nodes_from(reference.nodes(data=True))
    positions = hierarchy(reduced)
    export(reduced, "alcpl_reference_dag", positions)
    fragment = reduced.subgraph(fragment_nodes(reduced)).copy()
    export(fragment, "alcpl_reference_fragment", hierarchy(fragment))
    semantic = nx.read_gexf(ROOT_DIR / "outputs/graphs/alcpl_dm/alcpl_dm_qwen3_embedding_union_knn.gexf")
    semantic = semantic.subgraph(concepts).copy()
    nx.set_node_attributes(semantic, concepts, "label")
    export(semantic, "alcpl_semantic_graph")
    write_json(OUTPUT / "p6_inputs.json", {
        "concepts": plan["graph_concepts"],
        "reference_dag": "outputs/graphs/p5/alcpl_reference_dag.gexf",
        "semantic_graph": "outputs/graphs/p5/alcpl_semantic_graph.gexf",
        "predicted_dag": ("outputs/graphs/p5/alcpl_predicted_dag.gexf"
                          if (OUTPUT / "graph_predictions.json").exists() else None),
        "reference_summary": directed_summary(reduced),
        "semantic_nodes": semantic.number_of_nodes(),
        "semantic_edges": semantic.number_of_edges(),
    })
    return concepts, rows


def usage_report() -> None:
    ledger_path = CACHE / "usage_log.jsonl"
    log = ledger_path.read_bytes()
    ledger = [json.loads(line) for line in log.splitlines() if line.strip()]
    states = {row["request_id"]: row for row in ledger}
    settled = [row for row in states.values() if row["state"] == "settled"]
    reserved = [row for row in states.values() if row["state"] == "reserved"]
    records = {path.stem: read_json(path) for path in sorted(CACHE.glob("*.json"))}
    attempts = [attempt for record in records.values() for attempt in record["attempts"]]
    relevant = [a for record in records.values() if record["prompt_version"] == read_json(SPEC / "config.json")["prompt_version"]
                for a in record["attempts"]]
    status = Counter(str(attempt.get("status", attempt["state"])) for attempt in attempts)
    reasoning = [row["reasoning_tokens"] for row in settled if row["reasoning_tokens"] is not None]
    write_json(OUTPUT / "api_usage.json", {
        "attempts": len(states), "usage_received": len(settled), "attempt_status": dict(status),
        "prompt_tokens": sum(row["prompt_tokens"] for row in settled),
        "completion_tokens_including_reasoning": sum(row["completion_tokens"] for row in settled),
        "reasoning_tokens_reported": sum(reasoning),
        "reasoning_breakdown_response_count": len(reasoning),
        "visible_completion_tokens_reported": sum(row["visible_completion_tokens"] for row in settled
                                                 if row["visible_completion_tokens"] is not None),
        "cost_rub_from_usage": round(sum(row["cost_rub"] for row in settled), 8),
        "reserve_rub_without_usage": round(sum(row["cost_rub"] for row in reserved), 8),
        "median_valid_latency_sec": median(valid) if (valid := [
            a["elapsed_sec"] for a in relevant if a["state"] == "valid"
        ]) else None,
    })
    archive = json.dumps({"ledger": ledger, "records": records}, ensure_ascii=False, allow_nan=False)
    (OUTPUT / "api_cache.json.gz").write_bytes(gzip.compress(archive.encode(), mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "reference", "usage", "dev", "eval", "graphs", "restore"))
    stage = parser.parse_args().stage
    OUTPUT.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    if stage == "freeze":
        freeze()
    elif stage in {"dev", "eval"}:
        benchmark(stage)
    elif stage == "reference":
        reference_exports()
    elif stage == "graphs":
        graph_metrics = {"alcpl": exports("alcpl", *reference_exports())}
        if (OUTPUT / "mico_predictions.json").exists():
            selected = set(read_json(SPEC / "selection.json")["mico_selection"])
            concepts = {
                row["card_id"]: row["concept"]
                for row in read_csv(ROOT_DIR / "data/raw/cards.csv") if row["card_id"] in selected
            }
            graph_metrics["mico"] = exports("mico", concepts)
        write_json(OUTPUT / "graph_metrics.json", graph_metrics)
    elif stage == "usage":
        usage_report()
    else:
        archive = json.loads(gzip.decompress((OUTPUT / "api_cache.json.gz").read_bytes()))
        CACHE.mkdir(parents=True, exist_ok=True)
        if any(CACHE.iterdir()):
            raise RuntimeError("Cache restore requires an empty destination to preserve the existing ledger")
        for key, record in archive["records"].items():
            write_json(CACHE / f"{key}.json", record)
        (CACHE / "usage_log.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in archive["ledger"]), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
