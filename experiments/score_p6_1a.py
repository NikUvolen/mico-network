"""Offline, paired P5 evaluation and usage accounting. Never sends requests."""

import argparse
import csv
import gzip
import json
from collections import Counter
from statistics import mean, median

import run_p5 as p5
from mico_network.cloudru_chat import write_json
from mico_network.prerequisites import evaluate_benchmark, order_sensitivity, validate_response
from p5_artifacts import scores
from run_p6_1a import CACHE, OUT, SPEC, STAGES, GigaChatClient, inputs


def archive():
    records = {p.stem: p5.read_json(p) for p in sorted(CACHE.glob("*.json"))}
    for record in records.values():
        for attempt in record["attempts"]:
            for choice in attempt.get("response", {}).get("choices", []):
                choice["message"].pop("reasoning", None)
    data = json.dumps(records, ensure_ascii=False, allow_nan=False).encode()
    (OUT / "responses.json.gz").write_bytes(gzip.compress(data, mtime=0))


def usage(records):
    attempts = [a for record in records for a in record["attempts"]]
    latency = [a["elapsed_sec"] for a in attempts if a["state"] == "valid"]
    return {
        "attempts": len(attempts), "states": dict(Counter(a["state"] for a in attempts)),
        "with_usage": sum("usage" in a for a in attempts),
        **{key: sum(a.get("usage", {}).get(key, 0) for a in attempts)
           for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
        "cost_rub_by_usage": round(sum(a.get("cost_rub", 0) for a in attempts), 8),
        "median_valid_sec": median(latency), "mean_valid_sec": mean(latency),
        "max_completion": max(a.get("usage", {}).get("completion_tokens", 0) for a in attempts),
    }


def compare(stage, gpt, giga):
    rows = p5.read_csv(p5.split_path(stage))
    similarity = scores()
    bounds = p5.read_json(p5.OUTPUT / f"{stage}_metrics.json")["similarity_quartiles_dev"]
    metrics, detail = evaluate_benchmark(rows, giga, similarity, bounds)
    ref, historical = evaluate_benchmark(rows, gpt, similarity, bounds)
    frozen = p5.read_json(p5.OUTPUT / f"{stage}_metrics.json")
    if any(v != frozen[k] for k, v in ref.items()):
        raise RuntimeError("P5 metric mismatch")
    paired = []
    for a, b in zip(historical, detail, strict=True):
        ok_a = a["predicted"] == a["positive"]
        ok_b = b["predicted"] == b["positive"]
        pair = {k: a[k] for k in ("source", "target", "source_name", "target_name", "positive",
                                 "dependency_type", "negative_type")}
        for model, row in (("gpt", a), ("giga", b)):
            pair[model] = row["status"]
            pair[model + "_predicted"] = row["predicted"]
        pair["correct"] = ("both" if ok_b else "gpt_only") if ok_a else ("giga_only" if ok_b else "neither")
        paired.append(pair)
    with (OUT / f"{stage}_paired.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=paired[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(paired)
    write_json(OUT / f"{stage}_metrics.json", dict(gpt=ref, giga=metrics,
               paired_directions=dict(Counter(p["correct"] for p in paired))))


def score():
    if p5.read_json(SPEC / "lock.json") != dict(config_sha256=p5.digest(SPEC / "config.json"),
                                                smoke_sha256=p5.digest(OUT / "smoke_predictions.json")):
        raise ValueError("Frozen experiment changed")
    data = json.load(gzip.open(OUT / "responses.json.gz"))
    gpt_data = json.load(gzip.open(p5.OUTPUT / "api_cache.json.gz"))["records"]
    client = GigaChatClient(CACHE, OUT / "usage_log.jsonl")
    stats = {"gpt": {}, "giga": {}}
    combined = {"gpt": {}, "giga": {}}
    giga = {}
    for stage in STAGES:
        version, tasks = inputs(stage)
        gpt = p5.read_predictions(stage)
        saved = p5.read_json(OUT / f"{stage}_predictions.json")
        if saved["config_sha256"] != p5.digest(SPEC / "config.json"):
            raise ValueError("Config mismatch")
        giga[stage] = saved["predictions"]
        for model, records, predictions in (("gpt", gpt_data, gpt), ("giga", data, giga[stage])):
            subset = {}
            for ((a, b), payload), row in zip(tasks, predictions, strict=True):
                if model == "gpt":
                    payload = dict(payload, model="openai/gpt-oss-120b", max_completion_tokens=512)
                key = client._path(payload, version).stem
                record = records[key]
                if (record["payload"] != payload or (a, b) != (row["a"], row["b"])
                        or record["result"] != row["result"]
                        or validate_response(record["attempts"][-1]["response"]) != row["result"]):
                    raise ValueError(f"Cache mismatch {stage} {model} {key}")
                subset[key] = record
            stats[model][stage] = usage(subset.values())
            combined[model].update(subset)
        if stage in ("dev", "eval"):
            compare(stage, gpt, giga[stage])
    for model, records in combined.items():
        stats[model]["unique"] = usage(records.values())
    write_json(OUT / "order_sensitivity.json", order_sensitivity(giga["smoke"], giga["order"]))
    ledger = [json.loads(line) for line in client.ledger.path.read_text().splitlines()]
    calls = [r for r in ledger if r["state"] == "reserved"]
    ids = [a["request_id"] for rec in data.values() for a in rec["attempts"]]
    if sorted(ids) != sorted(r["request_id"] for r in calls if "cache_key" in r):
        raise ValueError("Ledger mismatch")
    stats["giga"]["pilot_512"] = usage([r for r in data.values() if r["payload"]["max_completion_tokens"] == 512])
    stats["giga"]["all_chat"] = usage(data.values())
    stats["giga"]["model_checks"] = sum("tag" in r for r in calls)
    stats["giga"]["total_attempts"] = len(calls)
    write_json(OUT / "usage.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="Export local GigaChat cache first")
    if parser.parse_args().archive:
        archive()
    score()
