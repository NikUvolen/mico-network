"""Post-hoc route maps only. Fixed grid for each pair, no reference edges."""

import argparse
import csv
import gzip
import itertools
import json
import re
from pathlib import Path

import networkx as nx

from mico_network.data_io import ROOT_DIR

# Layout cells use AL-DM suffixes. Blank cells separate alternative branches.
GRIDS = {
    "G016": [[11, 17, 21, 23, 26], [12, 0, 22, 0, 114], [19, 71, 24, 5, 0], [110, 83, 0, 0, 0]],
    "G001": [[22, 23, 66, 101, 102], [31, 9, 5, 0, 110], [8, 83, 19, 99, 112]],
    "G284": [[114, 21, 17, 67], [12, 11, 22, 23], [24, 66, 9, 26]],
}
PAIRS = {"G016": "Random", "G001": "Semantic Graph", "G284": "Semantic Graph"}
SHORT = {
    5: "Anomaly",
    8: "Neural net",
    9: "Rules",
    11: "Bayes",
    12: "Bayes net",
    17: "Centr. tend.",
    19: "Clusters",
    21: "Cond. indep.",
    22: "Cond. prob.",
    23: "Cond. distr.",
    24: "Interval",
    26: "Correlation",
    31: "Mining",
    66: "Scale",
    67: "Likelihood",
    71: "ML",
    83: "Naive Bayes",
    99: "Forest",
    101: "Regression",
    102: "Sample",
    110: "Classif.",
    112: "Testing",
    114: "Population",
}
COLORS = {
    "root": (119, 76, 195),
    "wrong": (239, 118, 59),
    "correct": (32, 164, 151),
    "idle": (188, 198, 211),
}


def extract():
    folder = ROOT_DIR / "outputs/p6"
    with (folder / "design/scenarios.csv").open() as f:
        cases = {r["scenario_id"]: r for r in csv.DictReader(f)}
    selected = {}
    for table in ("routes", "runs"):
        with gzip.open(folder / f"results/{table}.csv.gz", "rt") as f:
            for row in csv.DictReader(f):
                sid = row["scenario_id"]
                if sid > max(GRIDS) and sid.startswith("G"):
                    break
                if (
                    sid in GRIDS
                    and row["mode"] == "A"
                    and row["seed"] == "42"
                    and row["strategy"] in ("Prerequisite Full", PAIRS[sid])
                    and row.get("budget", "8") == "8"
                ):
                    selected.setdefault((sid, row["strategy"]), {}).update(row)
    if len(selected) != 6:
        raise ValueError("Incomplete comparison")
    return cases, selected


def export(out):
    names = {
        x["id"]: x["name"]
        for x in json.loads((ROOT_DIR / "outputs/p5/p6_inputs.json").read_text())["concepts"]
    }
    cases, selected = extract()
    out.mkdir(parents=True, exist_ok=False)
    for (sid, strategy), r in selected.items():
        questions = r["questions"].split("|")[:8]
        roots = cases[sid]["roots"].split("|")
        h = r["strict_ids"].split("|")
        graph = nx.DiGraph()
        for y, line in enumerate(GRIDS[sid]):
            for x, code in enumerate(line):
                if not code:
                    continue
                node = f"AL-DM-{code:03}"
                step = questions.index(node) + 1 if node in questions else 0
                answer = (
                    ("correct" if r["correct_bits"][step - 1] == "1" else "wrong")
                    if step
                    else "idle"
                )
                color = COLORS["root" if node in roots else answer]
                style = {
                    "position": {"x": x * 210.0, "y": -y * 135.0, "z": 0.0},
                    "color": dict(zip(("r", "g", "b", "a"), (*color, 1.0))),
                    "size": 33.0 if node in h else (22.0 if step else 13.0),
                }
                label = (f"{step} " if step else "") + SHORT[code]
                graph.add_node(
                    node,
                    label=label,
                    concept=names[node],
                    scenario=sid,
                    strategy=strategy,
                    step=step,
                    answer=answer,
                    random_step=bool(step and r["random_bits"][step - 1] == "1"),
                    true_root=node in roots,
                    hypothesis=node in h,
                    viz=style,
                )
        if not set(questions + roots).issubset(graph):
            raise ValueError("Missing position")
        graph.add_edges_from(itertools.pairwise(questions))
        path = out / (sid + "_" + strategy.replace(" ", "_") + ".gexf")
        xml = "\n".join(nx.generate_gexf(graph)) + "\n"
        xml = re.sub(r' lastmodifieddate="[^"]+"', "", xml)
        path.write_text(xml)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    export(parser.parse_args().out)
