"""Cross-check archived P6 rows without invoking the simulator or the scoring code."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from contextlib import contextmanager
from math import isclose

import networkx as nx

from mico_network.data_io import ROOT_DIR

ARCHIVE = ROOT_DIR / "outputs/p6"


@contextmanager
def rows(name):
    with gzip.open(ARCHIVE / "results" / (name + ".csv.gz"), "rt") as f:
        yield csv.DictReader(f)


def key(row):
    return row["scenario_id"], row["mode"], int(row["seed"])


def audit():
    if not __debug__:
        raise RuntimeError("Run the audit without -O")
    config = json.loads((ROOT_DIR / "experiments/p6/config.json").read_text())
    with (ARCHIVE / "design/scenarios.csv").open() as f:
        cases = {r["scenario_id"]: r for r in csv.DictReader(f)}
    with (ARCHIVE / "design/qwen3.csv").open() as f:
        ids = next(csv.reader(f))[1:]
    strict = nx.read_gexf(ROOT_DIR / "outputs/graphs/p5/alcpl_required.gexf")
    order = nx.transitive_closure_dag(strict)
    names = {
        "Random",
        "Semantic Graph",
        "Semantic Full",
        "Prerequisite Full",
        "Prerequisite Strict",
    }
    expected = {
        (sid, mode, seed)
        for sid, case in cases.items()
        for mode in config["modes"]
        if case["roots"] or not mode.startswith("C")
        for seed in config["seeds"]
    }
    totals = Counter()
    primary = defaultdict(list)
    with rows("profiles") as profiles, rows("routes") as routes, rows("runs") as runs:
        for p in profiles:
            totals["profiles"] += 1
            expected.remove(key(p))
            case = cases[p["scenario_id"]]
            roots = set(case["roots"].split("|")) - {""}
            truth = dict(zip(ids, p["correct_bits"], strict=True))
            state = dict(zip(ids, p["missing_bits"], strict=True))
            permutation = p["permutation"].split("|")
            assert sorted(permutation) == ids
            assert all(state[x] == "1" for x in roots)
            if not roots:
                assert "1" not in p["missing_bits"]
            if p["mode"] == "A":
                assert all(state[x] != truth[x] for x in ids)
            strategies = set()
            control_any = set()
            for _ in names:
                route = next(routes)
                totals["routes"] += 1
                assert key(route) == key(p)
                name = route["strategy"]
                strategies.add(name)
                q = route["questions"].split("|")
                assert q[0] == case["start"] and len(q) == len(set(q)) == max(config["budgets"])
                assert route["correct_bits"] == "".join(truth[x] for x in q)
                seen, wrong = set(), set()
                for i, (x, rand) in enumerate(zip(q, route["random_bits"], strict=True)):
                    if i and (not wrong or name == "Random"):
                        assert rand == "1"
                    if rand == "1":
                        assert i and x == next(z for z in permutation if z not in seen)
                    seen.add(x)
                    if truth[x] == "0":
                        wrong.add(x)
                    if i + 1 not in config["budgets"]:
                        continue
                    r = next(runs)
                    totals["prefixes"] += 1
                    assert key(r) == key(p) and r["strategy"] == name and int(r["budget"]) == i + 1
                    filtered = {x for x in wrong if not any((y, x) in order.edges for y in wrong)}
                    assert r["strict_ids"] == "|".join(sorted(filtered))
                    assert r["raw_ids"] == "|".join(sorted(wrong))
                    assert int(r["strict_false"]) == len(filtered - roots)
                    assert int(r["outside"]) == sum(state[z] == "0" for z in seen)
                    if roots:
                        recall = len(roots & wrong) / len(roots)
                        assert float(r["root_recall"]) == recall
                        assert float(r["visited"]) == len(roots & seen) / len(roots)
                        if i + 1 == 8 and r["mode"] == "A":
                            primary[name].append(recall)
                    else:
                        assert not r["root_recall"] and not r["first_capped"]
                        assert bool(filtered) == bool(wrong) == bool(int(r["strict_any_false"]))
                        if i + 1 == 8:
                            control_any.add(bool(filtered))
            assert strategies == names and len(control_any) <= 1
        assert not expected and next(routes, None) is None and next(runs, None) is None
    with (ARCHIVE / "results/summary.csv").open() as f:
        for r in csv.DictReader(f):
            if (r["mode"], r["scope"], r["subset"], r["budget"]) == ("A", "gaps", "all", "8"):
                # Exactly 20 replicates for every case here, hence equal scenario weights.
                values = primary.pop(r["strategy"])
                assert len(values) == 396 * 20
                assert isclose(sum(values) / len(values), float(r["root_recall"]), abs_tol=1e-9)
    assert not primary
    print(dict(totals))


if __name__ == "__main__":
    audit()
