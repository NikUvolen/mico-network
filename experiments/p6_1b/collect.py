"""P6.1b collection. Offline unless --live is explicitly supplied."""

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor

from experiments import run_p5 as p5
from mico_network.cloudru_chat import write_json
from mico_network.gigachat import GigaChatClient, MODEL
from mico_network.prerequisites import validate_response

ROOT = p5.ROOT_DIR
OUT = ROOT / "outputs/p6_1b"
CACHE = ROOT / "outputs/cache/cloudru_p6_1b"
OLD = ROOT / "outputs/p6_1a/responses.json.gz"
LOG = OUT / "usage_log.jsonl"


def inputs():
    spec = ROOT / "experiments/p6_1a"
    if p5.digest(spec / "config.json") != p5.read_json(spec / "lock.json")["config_sha256"]:
        raise ValueError("P6.1a configuration changed")
    lock = p5.read_json(p5.SPEC / "eval-lock.json")
    for key in ("config", "selection"):
        if p5.digest(p5.SPEC / f"{key}.json") != lock[key + "_sha256"]:
            raise ValueError("P5 inputs changed")
    config = p5.read_json(p5.SPEC / "config.json")
    overrides = p5.read_json(spec / "config.json")
    if overrides != {"model": MODEL, "max_completion_tokens": 2048}:
        raise ValueError("Unexpected GigaChat configuration")
    config["model"] = MODEL
    config["generation"]["max_completion_tokens"] = overrides["max_completion_tokens"]
    plan = p5.read_json(p5.SPEC / "selection.json")
    pairs, names = p5.stage_inputs("graph", plan)
    concepts = {c["id"]: c["name"] for c in plan["graph_concepts"]}
    if (len(concepts) != 30 or len(set(pairs)) != len(pairs) or len(pairs) != 435
            or any(names[k] != v for k, v in concepts.items())
            or p5.read_json(p5.OUTPUT / "p6_inputs.json")["concepts"] != plan["graph_concepts"]):
        raise ValueError("Frozen graph subset mismatch")
    tasks = {(a, b): p5.payload(config, names[a], names[b], "graph") for a, b in pairs}
    return concepts, config["prompt_version"], tasks


def check(record, payload, version):
    if (record["payload"] != payload or record["prompt_version"] != version
            or not record["result"] or record["attempts"][-1]["state"] != "valid"
            or validate_response(record["attempts"][-1]["response"]) != record["result"]):
        raise ValueError("Mismatched or invalid response")


def collect(live=False):
    _, version, tasks = inputs()
    OUT.mkdir(exist_ok=True)
    client = GigaChatClient(CACHE, LOG)
    client.ledger.attempt_limit = 500
    archive = OUT / "responses.json.gz"
    old = json.load(gzip.open(OLD))
    requests = {client._path(q, version).stem: q for q in tasks.values()}
    if len(requests) != 435:
        raise ValueError("Duplicate payload")
    for key in requests.keys() & old.keys():
        check(old[key], requests[key], version)
    new = {k: q for k, q in requests.items() if k not in old}
    print(f"P6.1a hits {435-len(new)}, P6.1b requests {len(new)}", flush=True)
    if live:
        if archive.exists():
            raise RuntimeError("Collection already archived")
        pending = [q for q in new.values() if not (client.read(q, version) or {}).get("result")]

        def predict(q):
            record = client.classify(q, version, validate_response)
            check(record, q, version)

        for i in range(0, len(pending), 64):
            write_json(OUT / "model.json", client.verify_tariff())
            batch = pending[i:i+64]
            with ThreadPoolExecutor(max_workers=6) as pool:
                for n, _ in enumerate(pool.map(predict, batch, buffersize=6), 1):
                    if n % 16 == 0 or n == len(batch):
                        print(f"{i+n}/{len(pending)}", flush=True)
        records = {k: client.read(q, version) for k, q in new.items()}
        for k, r in records.items():
            check(r, new[k], version)
            for a in r["attempts"]:
                for choice in a.get("response", {}).get("choices", []):
                    choice["message"].pop("reasoning", None)
        archive.write_bytes(gzip.compress(json.dumps(records, ensure_ascii=False).encode(), mtime=0))
    if not archive.exists():
        return
    records = json.load(gzip.open(archive))
    if records.keys() != new.keys():
        raise ValueError("Incomplete or unexpected archive")
    rows = []
    for (a, b), q in tasks.items():
        key = client._path(q, version).stem
        record = old[key] if key in old else records[key]
        check(record, q, version)
        rows.append(dict(a=a, b=b, result=record["result"], cache_key=key,
                         source="p6_1a" if key in old else "p6_1b"))
    write_json(OUT / "predictions.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    collect(parser.parse_args().live)
