"""Offline P6 extension using the saved profiles and only two new policies."""
import csv
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.p6_1b.work_inputs import load_work_graphs
from mico_network.data_io import ROOT_DIR as ROOT, sha256_file
from mico_network.p6.evaluator import evaluate, strict_ancestors
from mico_network.p6.experiment import bits, output, scenario_mean, summarize
from mico_network.p6.inputs import load_inputs, require
from mico_network.p6.simulator import Profile, route
from mico_network.p6.strategy import prerequisite

P6 = ROOT / "outputs/p6"
OLD = P6 / "results"
OUT = ROOT / "outputs/p6_1c"
NAMES = ["GigaChat Full", "GigaChat Strict"]
BASE = ["Prerequisite Full", "Prerequisite Strict"]
OTHERS = ["Random", "Semantic Graph", "Semantic Full"]
KEY = ["scenario_id", "mode", "seed"]
DIMS = ["scenario_id", "kind", "distance", "mode", "subset", "strategy", "budget", "n_seeds"]


def profile(row, key, ids):
    require(row[:3] == key, "Profile key")
    missing, correct, order = row[3:]
    perm = tuple(order.split("|"))
    require(sorted(perm) == ids and len(missing) == len(correct) == len(ids)
            and set(missing+correct) <= {"0", "1"}, "Profile data")
    return Profile(frozenset(x for x, b in zip(ids, missing) if b == "1"),
                   dict(zip(ids, (b == "1" for b in correct))), perm)


def verify_routes(reader, key, start, p):
    names = set()
    for _ in range(5):
        row = next(reader)
        questions = row[4].split("|")
        require(row[:3] == key and questions[0] == start and len(set(questions)) == len(questions) == 12
                and bits(p.correct[q] for q in questions) == row[5], "P6 route mismatch")
        names.add(row[3])
    require(names == set(BASE + OTHERS), "Missing P6 policy")


def generate(out):
    for line in (P6 / "checksums.sha256").read_text().splitlines():
        digest, path = line.split()
        require(sha256_file(P6 / path) == digest, path)
    cfg = ROOT / "experiments/p6/config.json"
    frozen = json.loads((P6 / "design/inputs.json").read_text())
    require(sha256_file(cfg) == frozen["experiments/p6/config.json"], "Config mismatch")
    config = json.loads(cfg.read_text())
    _, _, strict, _, _, hashes = load_inputs()
    require(all(frozen[k] == v for k, v in hashes.items()), "P6 input mismatch")
    full, own = load_work_graphs()
    ids = sorted(full)
    require(ids == list(pd.read_csv(P6 / "design/qwen3.csv", index_col=0, nrows=0)), "ID order")
    ranks = [prerequisite(g) for g in (full, own)]
    common, alternate = map(strict_ancestors, (strict, own))
    metrics = list(evaluate([], (), set(), common)[0])
    extra = [c for c in metrics if c.startswith("strict_")]
    budgets, seeds = config["budgets"], config["seeds"]
    with (gzip.open(OLD / "profiles.csv.gz", "rt") as pf, gzip.open(OLD / "routes.csv.gz", "rt") as rf,
          (P6 / "design/scenarios.csv").open() as sf,
          output(out / "routes.csv.gz") as routes, output(out / "runs.csv.gz") as runs,
          output(out / "scenarios_mean.csv.gz") as means, output(out / "own_mean.csv.gz") as alt):
        profiles, archived = csv.reader(pf), csv.reader(rf)
        next(profiles)
        routes.writerow(next(archived))
        runs.writerow(KEY + ["strategy", "budget", "raw_ids", "strict_ids"] + metrics)
        means.writerow(DIMS + metrics)
        alt.writerow(DIMS + extra)
        for case in csv.DictReader(sf):
            sid, start = case["scenario_id"], case["start"]
            roots = tuple(filter(None, case["roots"].split("|")))
            band = case["distance"] or "-"
            if band != "-" and int(band) >= 3:
                band = "3+"
            for mode, params in config["modes"].items():
                if not roots and params["spread"] != 1:
                    continue
                values = np.empty((len(seeds), 2, len(budgets), len(metrics)+len(extra)))
                initial = []
                for j, seed in enumerate(seeds):
                    key = [sid, mode, str(seed)]
                    p = profile(next(profiles), key, ids)
                    verify_routes(archived, key, start, p)
                    initial.append(not p.correct[start])
                    for k, rank in enumerate(ranks):
                        steps = route(rank, start, p, max(budgets))
                        q, correct, random = zip(*steps)
                        prefix = key + [NAMES[k]]
                        routes.writerow(prefix + ["|".join(q), bits(correct), bits(random)])
                        for b, budget in enumerate(budgets):
                            args = steps[:budget], roots, p.missing
                            main, raw, filtered = evaluate(*args, common)
                            own_scores = evaluate(*args, alternate)[0]
                            row = list(main.values())
                            values[j,k,b] = row + [own_scores[c] for c in extra]
                            runs.writerow(prefix + [budget, "|".join(sorted(raw)), "|".join(sorted(filtered))] + row)
                for subset, data in [("all", values), ("initial_error", values[initial])]:
                    if not len(data):
                        continue
                    avg = scenario_mean(data)
                    for k, name in enumerate(NAMES):
                        for b, budget in enumerate(budgets):
                            keys = [sid, case["kind"], band, mode, subset, name, budget, len(data)]
                            vals = ["" if math.isnan(x) else x for x in avg[k,b].tolist()]
                            means.writerow(keys + vals[:len(metrics)])
                            alt.writerow(keys + vals[len(metrics):])
        require(next(profiles, None) is None and next(archived, None) is None, "Trailing P6 rows")
    summarize(out, metrics, NAMES)
    summary = pd.concat([pd.read_csv(d / "summary.csv") for d in (OLD, out)])
    summary.to_csv(out / "summary.csv", index=False, float_format="%.9f")
    own_frame = pd.read_csv(out / "own_mean.csv.gz")
    for scope, part in [("gaps", own_frame[own_frame.kind != "control"]),
                        ("control", own_frame[own_frame.kind == "control"])]:
        part.groupby(["mode","subset","budget","strategy"])[extra].mean().to_csv(
            out / f"own_{scope}.csv", float_format="%.9f")
    compare(out, metrics)


def compare(out, metrics):
    old = pd.read_csv(OLD / "scenarios_mean.csv.gz", dtype={"distance": str})
    new = pd.read_csv(out / "scenarios_mean.csv.gz", dtype={"distance": str})
    pairs = []
    for baseline, candidate in zip(BASE, NAMES):
        a = old[old.strategy == baseline]
        b = new[new.strategy == candidate]
        keys = [c for c in DIMS if c != "strategy"]
        require(a.set_index(keys).index.equals(b.set_index(keys).index), "Unpaired scenarios")
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            pd.concat([a,b]).to_csv(d / "scenarios_mean.csv.gz", index=False)
            summarize(d, metrics, [baseline,candidate])
            pairs.append(pd.read_csv(d / "paired.csv"))
    pd.concat(pairs).to_csv(out / "paired.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    with TemporaryDirectory(dir=OUT) as tmp:
        generate(Path(tmp))
        for file in Path(tmp).iterdir():
            file.replace(OUT / file.name)
