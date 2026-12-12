"""Rebuild P6.1b offline, checking the P6 strategy inputs without running scenarios."""

import gzip
import json
from collections import Counter
from statistics import mean, median

import networkx as nx

from experiments.p6_1b.collect import OLD, OUT, ROOT, LOG, collect, inputs, p5
from mico_network.p6_1b import analyze, overlap, variants
from experiments.p6_1b.work_inputs import load_work_graphs
from mico_network.cloudru_chat import write_json
from mico_network.p6.evaluator import strict_ancestors
from mico_network.p6.inputs import load_inputs
from mico_network.p6.strategy import strategies
from mico_network.prerequisite_graphs import prediction_graph


def usage(predictions):
    calls = [json.loads(line) for line in LOG.read_text().splitlines()]
    reserved = [r for r in calls if r["state"] == "reserved"]
    records = json.load(gzip.open(OUT / "responses.json.gz"))
    attempts = [a for r in records.values() for a in r["attempts"]]
    if (len(reserved) > 500 or any(r["cost_rub"] != 0 for r in calls)
            or sorted(r["request_id"] for r in reserved if "cache_key" in r)
            != sorted(a["request_id"] for a in attempts)):
        raise ValueError("Check ledger")
    latency = [a["elapsed_sec"] for a in attempts if a["state"] == "valid"]
    cached = [(a.get("response", {}).get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
              for a in attempts]
    return dict(cached_tokens_reported=sum(cached), pairs=len(predictions), reused=sum(p["source"] == "p6_1a" for p in predictions),
                new_pairs=len(records), attempts=len(reserved), generation_attempts=len(attempts),
                model_checks=sum("tag" in r for r in reserved),
                attempt_states=dict(Counter(a["state"] for a in attempts)),
                versions=dict(Counter(a["response"]["model"] for a in attempts if "response" in a)),
                usage_received=sum("usage" in a for a in attempts), cost_rub=0,
                mean_valid_sec=mean(latency), median_valid_sec=median(latency),
                **{k: sum(a.get("usage", {}).get(k, 0) for a in attempts)
                   for k in ("prompt_tokens", "completion_tokens", "total_tokens")})


def export_work(graphs, semantic, matrix):
    frozen = p5.read_json(p5.OUTPUT / "p6_inputs.json")
    spec = {k: frozen[k] for k in ("concepts", "reference_dag", "semantic_graph")}
    for name in ("raw", "required", "helpful", "full", "strict"):
        path = OUT / f"gigachat_{name}.gexf"
        nx.write_gexf(graphs[name], path)
        if name in ("full", "strict"):
            spec["predicted_dag" if name == "full" else "strict_dag"] = str(path.relative_to(ROOT))
    spec["sha256"] = {p: p5.digest(ROOT / p) for p in
                      [spec[k] for k in ("predicted_dag", "strict_dag", "reference_dag", "semantic_graph")]
                      + [str(p.relative_to(ROOT)) for p in (OLD, OUT / "predictions.json",
                         ROOT / "experiments/p6_1a/config.json", p5.SPEC / "config.json",
                         p5.SPEC / "selection.json", p5.DATA / "prerequisites.csv")]}
    write_json(OUT / "p6_1c_inputs.json", spec)
    full, strict = load_work_graphs()
    if full.edges != graphs["full"].edges or strict.edges != graphs["strict"].edges:
        raise ValueError("GEXF round trip")
    strategies(full, strict, semantic, matrix)
    strict_ancestors(strict)


def build():
    if not (OUT / "responses.json.gz").is_file():
        raise FileNotFoundError("P6.1b collection incomplete")
    collect()
    concepts, _, _ = inputs()
    reference, historical, strict, semantic, matrix, _ = load_inputs()
    labels = p5.DATA / "prerequisites.csv"
    if p5.digest(labels) != p5.read_json(p5.SPEC / "selection.json")["input_sha256"][str(labels.relative_to(ROOT))]:
        raise ValueError("Changed labels")
    rows = [r for r in p5.read_csv(labels)
            if r["source_concept_id"] in concepts and r["target_concept_id"] in concepts]
    predictions = p5.read_json(OUT / "predictions.json")
    write_json(OUT / "usage.json", usage(predictions))
    models = {}
    removed = {}
    metrics = {}
    for model, records in (("gpt", p5.read_predictions("graph")), ("giga", predictions)):
        models[model], removed[model] = variants(prediction_graph(concepts, records))
        metrics[model] = analyze(models[model], rows)
        metrics[model]["outcomes"] = dict(Counter(r["result"]["relation"] for r in records))
    if (models["gpt"]["full"].edges != historical.edges or models["gpt"]["strict"].edges != strict.edges
            or metrics["gpt"]["raw"]["counts"] != p5.read_json(p5.OUTPUT / "graph_metrics.json")["alcpl"]["comparison"]):
        raise ValueError("P5 graph mismatch")
    metrics["reference"] = analyze({"dag": reference, "closure": nx.transitive_closure_dag(reference)}, rows)
    metrics["labels"] = dict(Counter(r["label"] for r in rows))
    comparison = {key: overlap(graph, models["giga"][key]) for key, graph in models["gpt"].items()}
    gpt, giga = models["gpt"]["full"], models["giga"]["full"]
    comparison["full"]["strength_gpt_to_giga"] = dict(Counter(
        gpt[a][b]["strength"] + "_to_" + giga[a][b]["strength"]
        for a, b in comparison["full"]["shared"]
    ))
    for key in ("full", "strict"):
        for own, other in (("gpt", "giga"), ("giga", "gpt")):
            unique = set(models[own][key].edges) - set(models[other][key].edges)
            implied = unique & set(models[other][key + "_closure"].edges)
            redundant = unique - set(models[own][key + "_reduction"].edges)
            comparison[key][own + "_only_breakdown"] = {
                "redundant_in_own": len(redundant),
                "reachable_in_other": len(implied),
                "not_reachable_in_other": len(unique - implied),
            }
    write_json(OUT / "graphs.json", metrics)
    write_json(OUT / "overlap.json", comparison)
    write_json(OUT / "removed_edges.json", removed)
    export_work(models["giga"], semantic, matrix)


if __name__ == "__main__":
    build()
