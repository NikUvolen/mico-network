"""P6.1a. Use only frozen P5 AL-CPL pairs. No graph tasks."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import run_p5 as p5
from mico_network.cloudru_chat import write_json
from mico_network.gigachat import GigaChatClient, MODEL
from mico_network.prerequisites import validate_response

SPEC = p5.ROOT_DIR / "experiments/p6_1a"
OUT = p5.ROOT_DIR / "outputs/p6_1a"
CACHE = p5.ROOT_DIR / "outputs/cache/cloudru_p6_1a"
STAGES = ("smoke", "eval", "dev", "order")


def inputs(stage):
    lock = p5.read_json(p5.SPEC / "eval-lock.json")
    for name in ("config", "selection"):
        if p5.digest(p5.SPEC / f"{name}.json") != lock[f"{name}_sha256"]:
            raise RuntimeError("P5 config or selection changed")
    plan = p5.read_json(p5.SPEC / "selection.json")
    for name, sha in plan["input_sha256"].items():
        if p5.digest(p5.ROOT_DIR / name) != sha:
            raise RuntimeError(f"Changed input {name}")
    config = p5.read_json(p5.SPEC / "config.json")
    overrides = p5.read_json(SPEC / "config.json")
    config["model"] = overrides["model"]
    config["generation"]["max_completion_tokens"] = overrides["max_completion_tokens"]
    if config["model"] != MODEL or stage not in STAGES:
        raise ValueError("Invalid experiment")
    pairs, names = p5.stage_inputs(stage, plan)
    return config["prompt_version"], [((a, b), p5.payload(config, names[a], names[b], stage)) for a, b in pairs]


def run(stage, probe=False):
    if (OUT / "responses.json.gz").exists():
        raise RuntimeError("P6.1a is archived. Use score_p6_1a.py offline.")
    version, tasks = inputs(stage)
    config_hash = p5.digest(SPEC / "config.json")
    if stage != "smoke":
        lock = p5.read_json(SPEC / "lock.json")
        if lock != dict(config_sha256=config_hash, smoke_sha256=p5.digest(OUT / "smoke_predictions.json")):
            raise RuntimeError("Smoke or config changed")
    client = GigaChatClient(CACHE, OUT / "usage_log.jsonl")
    write_json(OUT / "model.json", client.verify_tariff())

    def predict(task):
        (a, b), request = task
        record = client.classify(request, version, validate_response)
        if record["result"] is None:
            raise RuntimeError(f"Stop at {a}, {b}: {record['attempts'][-1]['state']}")
        return dict(a=a, b=b, result=record["result"], attempts=len(record["attempts"]))

    if probe:
        print(predict(tasks[0]))
        return
    rows = []
    workers = 2 if stage == "smoke" else 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(predict, tasks, buffersize=workers):
            rows.append(row)
            if len(rows) % 20 == 0 or len(rows) == len(tasks):
                print(stage, len(rows), flush=True)
    write_json(OUT / f"{stage}_predictions.json", dict(config_sha256=config_hash, predictions=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", *STAGES))
    args = parser.parse_args()
    run("smoke" if args.stage == "probe" else args.stage, args.stage == "probe")
