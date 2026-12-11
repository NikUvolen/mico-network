"""Run approved P5 stages. Paid calls require an explicit budget argument."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import networkx as nx

from mico_network.cloudru_chat import ATTEMPTS, CloudRuChatClient, generation_attempts, write_json
from mico_network.data_io import ROOT_DIR
from mico_network.prerequisites import pair_key, validate_response

SPEC = ROOT_DIR / "experiments/p5"
DATA = ROOT_DIR / "data/processed/al_cpl"
OUTPUT = ROOT_DIR / "outputs/p5"
CACHE = ROOT_DIR / "outputs/cache/cloudru_p5"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_path(stage: str) -> Path:
    return DATA / f"splits/data_mining_{stage}_fast.csv"


def split_pairs(rows: list[dict]) -> list[tuple[str, str]]:
    return sorted({pair_key(row["source_concept_id"], row["target_concept_id"]) for row in rows})


def reference_graph(concepts, rows):
    graph = nx.DiGraph()
    graph.add_nodes_from((key, {"label": name}) for key, name in concepts.items())
    graph.add_edges_from(
        (row["source_concept_id"], row["target_concept_id"])
        for row in rows if row["label"] == "positive"
    )
    return graph


def concept_names() -> dict[str, str]:
    return {
        row["concept_id"]: row["concept_name"]
        for row in read_csv(DATA / "concepts.csv") if row["domain"] == "data_mining"
    }


def make_plan() -> dict:
    names = concept_names()
    ref = reference_graph(names, [
        row for row in read_csv(DATA / "prerequisites.csv") if row["domain"] == "data_mining"
    ])
    reduced = nx.transitive_reduction(ref)
    ordered = list(nx.lexicographical_topological_sort(reduced))
    path = nx.dag_longest_path(reduced, topo_order=ordered)
    nearby = reduced.to_undirected()
    selected = list(path)
    while len(selected) < 30:
        frontier = {v for u in selected for v in nearby[u]} - set(selected)
        selected.append(min(frontier, key=lambda v: (-nearby.degree(v), v)))
    dev_rows = read_csv(split_path("dev"))
    randomizer = random.Random(42)
    smoke = []
    for field, value in (("dependency_type", "direct"), ("dependency_type", "transitive"),
                         ("negative_type", "independent_negative")):
        smoke.extend(randomizer.sample(split_pairs([r for r in dev_rows if r[field] == value]), 4))
    return {
        "seed": 42,
        "graph_selection": "longest path in reference transitive reduction, then connected frontier by descending reduced undirected degree and ascending ID",
        "seed_path": path,
        "graph_concepts": [{"id": key, "name": names[key]} for key in sorted(selected)],
        "smoke_pairs": [list(pair) for pair in sorted(smoke)],
        "reversed_order_pairs": [list(pair) for pair in sorted(smoke)],
        "mico_selection": [
            row["card_id"] for row in read_csv(ROOT_DIR / "data/raw/cards.csv")
            if row["card_id"].startswith("PY")
        ],
        "input_sha256": {
            str(path.relative_to(ROOT_DIR)): digest(path)
            for path in (split_path("dev"), split_path("eval"), DATA / "concepts.csv",
                         DATA / "prerequisites.csv", ROOT_DIR / "data/raw/cards.csv")
        },
    }


def payload(config: dict, first: str, second: str, stage: str = "dev") -> dict:
    course = "Python programming course" if stage == "mico" else "data mining course"
    return {
        "model": config["model"],
        **config["generation"],
        "messages": [
            {"role": "system", "content": config["system_prompt"].format(course=course)},
            {"role": "user", "content": json.dumps({"A": first, "B": second}, ensure_ascii=False)},
        ],
    }


def stage_inputs(stage: str, plan: dict) -> tuple[list[tuple[str, str]], dict[str, str]]:
    names = concept_names()
    if stage in {"dev", "eval"}:
        pairs = split_pairs(read_csv(split_path(stage)))
    elif stage in {"smoke", "order"}:
        pairs = [tuple(pair) for pair in plan["smoke_pairs" if stage == "smoke" else "reversed_order_pairs"]]
        if stage == "order":
            pairs = [(b, a) for a, b in pairs]
    elif stage == "graph":
        pairs = list(itertools.combinations([item["id"] for item in plan["graph_concepts"]], 2))
    else:
        selected = set(plan["mico_selection"])
        names = {
            row["card_id"]: "\n".join(row[key] for key in ("concept", "question", "answer"))
            for row in read_csv(ROOT_DIR / "data/raw/cards.csv") if row["card_id"] in selected
        }
        pairs = list(itertools.combinations(sorted(names), 2))
    return pairs, names


def read_predictions(stage: str) -> list[dict]:
    path = OUTPUT / f"{stage}_predictions.json"
    result = read_json(path)
    if result["config_sha256"] != digest(SPEC / "config.json"):
        raise RuntimeError(f"{stage} predictions belong to a different experiment configuration")
    expected, _ = stage_inputs(stage, read_json(SPEC / "selection.json"))
    if [(row["a"], row["b"]) for row in result["predictions"]] != expected:
        raise RuntimeError(f"{stage} predictions do not cover the planned pairs")
    return result["predictions"]


def run(stage: str, budget: float | None = None, workers: int = 4) -> list[dict]:
    plan = read_json(SPEC / "selection.json")
    for filename, expected in plan["input_sha256"].items():
        if digest(ROOT_DIR / filename) != expected:
            raise RuntimeError(f"Frozen input changed: {filename}")
    freeze = SPEC / "eval-lock.json"
    config_path = SPEC / "config.json"
    if stage in {"eval", "graph", "mico"} and not freeze.is_file():
        raise RuntimeError("Freeze the dev-reviewed protocol before eval or graph prediction")
    if freeze.is_file():
        if (read_json(freeze)["config_sha256"] != digest(config_path)
                or read_json(freeze)["selection_sha256"] != digest(SPEC / "selection.json")
                or read_json(freeze)["protocol_sha256"] != digest(SPEC / "protocol.md")):
            raise RuntimeError("Frozen experiment protocol changed")
    if stage in {"order", "dev"} and not any(row["result"] for row in read_predictions("smoke")):
        raise RuntimeError("Obtain a valid smoke response before continuing on dev")
    if stage in {"graph", "mico"}:
        read_predictions("eval")
    if stage == "mico":
        read_predictions("graph")
    config = read_json(config_path)
    pairs, names = stage_inputs(stage, plan)
    client = CloudRuChatClient(CACHE, budget or 0)
    version = config["prompt_version"]
    requests = [payload(config, names[a], names[b], stage) for a, b in pairs]
    if budget is not None:
        maximum = client.preflight(requests, version)
        print(f"{stage}: {len(pairs)} pairs, remaining maximum {maximum:.4f} RUB", flush=True)
        if maximum and not client.check_model_available(config["model"]):
            raise RuntimeError("The configured model is unavailable on the Cloud.ru endpoint")

    def predict(item):
        (a, b), request = item
        record = (client.read(request, version) if budget is None
                  else client.classify(request, version, validate_response))
        if record is None or (record["result"] is None and generation_attempts(record) < ATTEMPTS):
            raise RuntimeError(f"Missing completed cache record for {a}, {b}")
        return {"a": a, "b": b, "result": record["result"], "attempts": len(record["attempts"])}

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(predict, zip(pairs, requests), buffersize=workers), 1):
            rows.append(result)
            if index % 20 == 0 or index == len(pairs):
                print(f"{stage}: {index}/{len(pairs)}", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / f"{stage}_predictions.json", {
        "config_sha256": digest(config_path), "predictions": rows,
    })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "smoke", "order", "dev", "eval", "graph", "mico"))
    parser.add_argument("--authorized-budget-rub", type=float)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    args = parser.parse_args()
    if args.stage == "plan":
        selection_path = SPEC / "selection.json"
        if selection_path.exists():
            if make_plan() != read_json(selection_path):
                raise RuntimeError("The regenerated experimental selection differs from the frozen plan")
        else:
            write_json(selection_path, make_plan())
    else:
        run(args.stage, args.authorized_budget_rub, args.workers)
