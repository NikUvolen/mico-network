"""Run once to Bmax, score prefixes, then aggregate paired outcomes by scenario."""

import csv
import gzip
import io
import math
from contextlib import contextmanager
from itertools import combinations

import numpy as np
import pandas as pd

from .evaluator import evaluate, strict_ancestors
from .simulator import route, simulate
from .strategy import strategies


@contextmanager
def output(path):
    with (
        gzip.GzipFile(filename=str(path), mode="xb", compresslevel=5, mtime=0) as stream,
        io.TextIOWrapper(stream, encoding="utf-8", newline="") as f,
    ):
        yield csv.writer(f, lineterminator="\n")


def scenario_mean(values):
    """Mean over seeds only. Empty without a single applicable value."""
    count = np.isfinite(values).sum(axis=0)
    return np.divide(
        np.nansum(values, axis=0), count, where=count > 0, out=np.full(count.shape, np.nan)
    )


def run(out, config, cases, full, strict, graph, matrix):
    rules = strategies(full, strict, graph, matrix)
    ancestors = strict_ancestors(strict)
    budgets = config["budgets"]
    seeds = config["seeds"]
    ids = sorted(full)
    columns = list(evaluate([], (), set(), ancestors)[0])
    key = ["scenario_id", "mode", "seed"]
    with (
        output(out / "profiles.csv.gz") as profiles,
        output(out / "routes.csv.gz") as routes,
        output(out / "runs.csv.gz") as runs,
        output(out / "scenarios_mean.csv.gz") as means,
    ):
        profiles.writerow(key + ["missing_bits", "correct_bits", "permutation"])
        routes.writerow(key + ["strategy", "questions", "correct_bits", "random_bits"])
        runs.writerow(key + ["strategy", "budget", "raw_ids", "strict_ids"] + columns)
        means.writerow(
            ["scenario_id", "kind", "distance", "mode", "subset", "strategy", "budget", "n_seeds"]
            + columns
        )
        for i, case in enumerate(cases, 1):
            if i % 100 == 0:
                print(f"{i}/{len(cases)}", flush=True)
            distance = case.record()["distance"]
            band = "3+" if distance and distance >= 3 else str(distance or "-")
            for mode, params in config["modes"].items():
                if not case.roots and params["spread"] != 1:
                    continue
                values = np.empty((len(seeds), len(rules), len(budgets), len(columns)))
                initial_error = []
                for j, seed in enumerate(seeds):
                    prefix = [case.scenario_id, mode, seed]
                    p = simulate(case, ids, seed, **params)
                    initial_error.append(not p.correct[case.start])
                    profiles.writerow(
                        prefix
                        + [
                            bits(x in p.missing for x in ids),
                            bits(p.correct[x] for x in ids),
                            "|".join(p.permutation),
                        ]
                    )
                    for k, (name, rank) in enumerate(rules.items()):
                        steps = route(rank, case.start, p, max(budgets))
                        q, answers, random = zip(*steps)
                        routes.writerow(prefix + [name, "|".join(q), bits(answers), bits(random)])
                        for b, budget in enumerate(budgets):
                            metrics, raw, filtered = evaluate(
                                steps[:budget],
                                case.roots,
                                p.missing,
                                ancestors,
                                random_policy=name == "Random",
                            )
                            row = list(metrics.values())
                            values[j, k, b] = row
                            runs.writerow(
                                prefix
                                + [name, budget, "|".join(sorted(raw)), "|".join(sorted(filtered))]
                                + row
                            )
                for subset, data in [("all", values), ("initial_error", values[initial_error])]:
                    if not len(data):
                        continue
                    averages = scenario_mean(data)
                    for k, name in enumerate(rules):
                        for b, budget in enumerate(budgets):
                            means.writerow(
                                [
                                    case.scenario_id,
                                    case.kind,
                                    band,
                                    mode,
                                    subset,
                                    name,
                                    budget,
                                    len(data),
                                ]
                                + ["" if math.isnan(v) else v for v in averages[k, b].tolist()]
                            )
    summarize(out, columns, list(rules))


def bits(values):
    return "".join("1" if v else "0" for v in values)


def summarize(out, metrics, names):
    frame = pd.read_csv(out / "scenarios_mean.csv.gz", dtype={"distance": str})
    gaps = frame[frame.kind != "control"]
    dimensions = ["scope", "mode", "subset", "budget"]
    stacked = pd.concat(
        [
            frame.assign(scope="all"),
            gaps.assign(scope="gaps"),
            frame.assign(scope=frame.kind),
            gaps.assign(scope="d" + gaps.distance),
        ],
        ignore_index=True,
    )
    by_strategy = stacked.groupby(dimensions + ["strategy"], sort=True)
    summary = by_strategy[metrics].mean()
    summary.insert(0, "n_profiles", by_strategy.n_seeds.sum())
    summary.insert(0, "n_scenarios", by_strategy.size())
    summary["n_root_scenarios"] = by_strategy.root_recall.count()
    summary.to_csv(out / "summary.csv", float_format="%.9f")
    # Match the scenario, mode, start condition and budget BEFORE taking differences.
    index = dimensions + ["scenario_id"]
    wide = stacked.set_index(index + ["strategy"])[metrics].unstack("strategy")
    pairs = []
    for left, right in combinations(names, 2):
        delta = wide.xs(right, level=1, axis=1) - wide.xs(left, level=1, axis=1)
        diff = delta.root_recall
        for outcome, mask in [("wins", diff > 0), ("ties", diff == 0), ("losses", diff < 0)]:
            delta[outcome] = mask.where(diff.notna()).astype(float)
        paired = delta.groupby(level=dimensions).mean()
        paired["n_root_scenarios"] = diff.groupby(level=dimensions).count()
        pairs.append(paired.assign(left=right, right=left))
    pd.concat(pairs).to_csv(out / "paired.csv", float_format="%.9f")
