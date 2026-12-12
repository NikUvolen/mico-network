import json
from collections import Counter

import networkx as nx
import pandas as pd
import pytest

from mico_network.data_io import ROOT_DIR
from mico_network.p6.evaluator import evaluate, hypotheses, strict_ancestors
from mico_network.p6.inputs import load_inputs
from mico_network.p6.simulator import Profile, Scenario, route, scenarios, simulate
from mico_network.p6.strategy import choose, prerequisite, similarity, strategies


def toy():
    g = nx.DiGraph([("a", "c"), ("b", "c"), ("c", "d"), ("e", "f")])
    case = Scenario("1", "shared", ("a", "b"), "d", (2, 2), frozenset("cd"))
    return g, case


def test_frozen_design():
    ref, full, strict, semantic, matrix, _ = load_inputs()
    config = json.loads((ROOT_DIR / "experiments/p6/config.json").read_text())
    cases = scenarios(ref, config)
    gaps, controls = cases[:396], cases[396:]
    assert len(controls) == 396 and all(not c.roots for c in controls)
    assert [s.start for s in gaps] == [s.start for s in controls]
    assert Counter(s.kind for s in gaps) == {
        "local": 18,
        "cascade": 64,
        "independent": 142,
        "shared": 172,
    }
    assert len({s.roots for s in gaps}) == 22 + 48
    for s in gaps:
        assert s.start not in s.roots and s.start in s.descendants
        assert all(not nx.has_path(ref, x, y) for x in s.roots for y in s.roots if x != y)
        if len(s.roots) == 2:
            a, b = s.roots
            assert bool(nx.descendants(ref, a) & nx.descendants(ref, b)) == (s.kind == "shared")
        assert {k.start for k in gaps if k.roots == s.roots} == s.descendants
    for g in (full, strict, semantic):
        assert all(not d for _, d in g.nodes(data=True))
        assert all(set(d) <= {"weight"} for _, _, d in g.edges(data=True))
    assert set(matrix) == set(ref) and len(config["seeds"]) == len(set(config["seeds"])) == 20


def test_spread_state_and_noise():
    g, case = toy()

    def model(p=1, s=0, q=0):
        return simulate(case, g, 42, spread=p, slip=s, guess=q)

    assert model().missing == set("abcd")
    assert model(0).missing == set("ab")
    assert model().correct == {x: x in "ef" for x in g}
    assert not any(model(s=1).correct.values())
    assert all(model(q=1).correct.values())
    assert model(0.5).missing <= model(0.75).missing <= model().missing
    assert model(0.5, 0.05, 0.05) == simulate(
        case, reversed(list(g)), 42, spread=0.5, slip=0.05, guess=0.05
    )
    assert model().permutation == model(0, 1, 1).permutation
    assert model().missing == model(s=1, q=1).missing
    assert any(
        len(simulate(case, g, seed, spread=0.5, slip=0, guess=0).missing) == 3 for seed in range(20)
    )


def test_direction_support_distance_and_id():
    graph = nx.DiGraph(
        [("a", "b"), ("b", "x"), ("b", "y"), ("c", "y"), ("d", "x"), ("x", "z"), ("e", "a")]
    )
    rank = prerequisite(graph)
    assert rank(frozenset("xy")) == ("b", "c", "d", "a", "e")
    assert choose(rank, set("bxy"), {"x", "y"}) == "c"
    assert choose(rank, set("a"), {"a"}) == "e"
    assert choose(rank, {"x"}, set()) is None


def test_similarity_all_errors_and_fallback():
    rank = similarity({"x": {"a": 0.98, "b": 0.9}, "y": {"b": 0.91, "c": 0.95}})
    assert choose(rank, set("xy"), set("xy")) == "a"
    assert choose(rank, set("xya"), set("xy")) == "c"
    assert choose(rank, set("xyabc"), set("xy")) is None


def test_equal_potential_answers_and_no_early_stop():
    g, case = toy()
    profile = simulate(case, g, 45, spread=1, slip=0, guess=0)
    sparse = nx.Graph()
    sparse.add_nodes_from(g)
    sparse.add_edge("d", "b", weight=0.9)
    matrix = pd.DataFrame(0.5, index=list(g), columns=list(g))
    rules = strategies(g, g, sparse, matrix)
    for rank in rules.values():
        trace = route(rank, "d", profile, 6)
        assert trace[0] == ("d", False, False)
        assert len(trace) == len({x for x, _, _ in trace}) == 6
        assert {x: ok for x, ok, _ in trace} == profile.correct
        assert route(rank, "d", profile, 3) == trace[:3]
    with pytest.raises(ValueError):
        route(rules["Random"], "d", profile, 7)


def test_strategy_only_receives_observations_and_is_blind_to_future():
    g, case = toy()
    profile = simulate(case, g, 45, spread=1, slip=0, guess=0)
    other = Profile(frozenset(), {x: x != "d" for x in g}, profile.permutation)
    history = []

    def spy(errors):
        assert isinstance(errors, frozenset)
        history.append(errors)
        return ("c", "a")

    a = route(spy, "d", profile, 3)
    assert history == [frozenset("d"), frozenset("dc")]
    b = route(spy, "d", other, 3)
    assert history[-1] == frozenset("d")
    assert a[1][0] == b[1][0] and a[1][1] != b[1][1]
    assert route(prerequisite(g), "d", profile, 2)[1][0] == "c"
    assert route(prerequisite(g), "d", other, 2)[1][0] == "c"


def test_guess_and_two_root_metrics():
    g, case = toy()
    ancestors = strict_ancestors(g)
    steps = [("d", False, False), ("a", True, False), ("e", True, True), ("b", False, False)]
    m, raw, h = evaluate(steps, case.roots, set("abcd"), ancestors)
    assert (raw, h) == (set("db"), {"b"})
    assert m["visited"] == m["root_hit"] == 1 and m["root_recall"] == 0.5
    assert m["all_found"] == 0 and m["all_success"] is None
    assert m["first_success"] == m["all_capped"] == 4
    assert m["outside"] == m["fallback"] == 1
    assert m["strict_precision"] == 1 and m["strict_f1"] == pytest.approx(2 / 3)
    assert m["raw_recall"] == m["raw_precision"] == m["raw_f1"] == 0.5
    steps[1] = ("a", False, False)
    m, _, h = evaluate(steps, case.roots, set("abcd"), ancestors)
    assert m["first_success"] == 2 and m["all_success"] == 4 and m["all_found"] == 1
    assert h == set("ab") and m["strict_f1"] == 1
    assert hypotheses(set("ad"), ancestors) == {"a"}


def test_miss_control_and_false_hypotheses():
    g, case = toy()
    steps = [("d", False, False), ("c", False, True)]
    m, _, _ = evaluate(steps, case.roots, set("abcd"), strict_ancestors(g))
    assert m["root_recall"] == m["root_hit"] == 0 and m["miss"] == 1
    assert m["first_capped"] == m["all_capped"] == 2 and m["first_success"] is None
    m, _, _ = evaluate(steps, (), set(), strict_ancestors(g), random_policy=True)
    assert all(
        m[k] is None
        for k in (
            "visited",
            "root_hit",
            "root_recall",
            "miss",
            "all_found",
            "first_capped",
            "all_success",
            "strict_f1",
            "raw_precision",
        )
    )
    assert m["raw_false"] == 2 and m["strict_false"] == m["strict_any_false"] == 1
    assert m["fallback"] == 0 and m["random_steps"] == 1
    p = Profile(frozenset(), dict.fromkeys(g, True), tuple(sorted(g)))
    assert route(prerequisite(g), "d", p, 3) == [
        ("d", True, False),
        ("a", True, True),
        ("b", True, True),
    ]


def test_scenario_means_before_pairing(tmp_path):
    import numpy as np

    from mico_network.p6.experiment import scenario_mean, summarize

    m = scenario_mean(np.array([[0.5, np.nan, np.nan], [0, 2, np.nan]]))
    assert m[0] == 0.25 and m[1] == 2 and np.isnan(m[2])
    rows = []
    for i, (n, a, b) in enumerate([(1, 0.0, 1.0), (19, 0.5, 0.0)]):
        for strategy, recall in [("A", a), ("B", b)]:
            rows.append(
                {
                    "scenario_id": i,
                    "strategy": strategy,
                    "kind": "local",
                    "mode": "C50",
                    "subset": "initial_error",
                    "budget": 8,
                    "distance": "1",
                    "n_seeds": n,
                    "root_recall": recall,
                }
            )
    pd.DataFrame(rows).to_csv(tmp_path / "scenarios_mean.csv.gz", index=False)
    summarize(tmp_path, ["root_recall"], ["A", "B"])
    pair = pd.read_csv(tmp_path / "paired.csv").query("scope == 'gaps'").iloc[0]
    assert pair.left == "B" and pair.right == "A" and pair.root_recall == 0.25
    assert pair.wins == pair.losses == 0.5 and pair.n_root_scenarios == 2


def test_real_strategies_identical_given_same_history():
    full, case = toy()
    sparse = nx.Graph()
    sparse.add_nodes_from(full)
    sparse.add_edge("c", "d", weight=0.8)
    matrix = pd.DataFrame(0.1, index=list(full), columns=list(full))
    matrix.loc["d", "c"] = matrix.loc["c", "d"] = 0.9
    rules = strategies(full, full, sparse, matrix)
    for rank in rules.values():
        versions = []
        for hidden in ("abcd", "ade", "d"):
            # First answer is held fixed, even when roots and future answers differ.
            profile = Profile(frozenset(hidden), {x: x not in hidden for x in full}, tuple(full))
            versions.append(route(rank, case.start, profile, 2)[1][0])
        assert len(set(versions)) == 1


def test_p6_maps_and_layout():
    from zipfile import ZipFile

    base = ROOT_DIR / "outputs/graphs/p6"
    with ZipFile(base / "routes.gephi") as project:
        assert project.testzip() is None
    for sid in ("G016", "G001", "G284"):
        graphs = [nx.read_gexf(path) for path in base.glob(sid + "_*.gexf")]
        assert len(graphs) == 2
        positions = []
        for g in graphs:
            positions.append({x: d["viz"]["position"] for x, d in g.nodes(data=True)})
            order = {d["step"]: x for x, d in g.nodes(data=True) if d["step"]}
            assert set(order) == set(range(1, 9))
            assert set(g.edges) == {(order[i], order[i + 1]) for i in range(1, 8)}
            assert all(d["answer"] == "wrong" for _, d in g.nodes(data=True) if d["hypothesis"])
        assert positions[0] == positions[1]
