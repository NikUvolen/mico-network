"""Ground truth and potential outcomes. No strategy code."""

from dataclasses import dataclass
from itertools import combinations
from random import Random

import networkx as nx


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    kind: str
    roots: tuple[str, ...]
    start: str
    distances: tuple[int | None, ...]
    descendants: frozenset[str]

    def record(self):
        return {
            "scenario_id": self.scenario_id,
            "kind": self.kind,
            "roots": "|".join(self.roots),
            "start": self.start,
            "distances": "|".join(str(d or "-") for d in self.distances),
            "distance": min(filter(None, self.distances), default=None),
            "n_descendants": len(self.descendants),
        }


def scenarios(reference, config):
    paths = dict(nx.all_pairs_shortest_path_length(reference))
    desc = {x: frozenset(paths[x]) - {x} for x in sorted(reference) if len(paths[x]) > 1}
    cases = []

    def add(kind, roots):
        region = frozenset().union(*(desc[x] for x in roots))
        for start in sorted(region):
            distances = tuple(paths[x].get(start) for x in roots)
            cases.append(Scenario(f"G{len(cases) + 1:03}", kind, roots, start, distances, region))

    for x, children in desc.items():
        add("local" if len(children) <= config["local_max"] else "cascade", (x,))
    rng = Random(config["scenario_seed"])
    for shared, kind in [(False, "independent"), (True, "shared")]:
        pool = [
            (x, y)
            for x, y in combinations(desc, 2)
            if x not in desc[y] and y not in desc[x] and bool(desc[x] & desc[y]) == shared
        ]
        for pair in sorted(rng.sample(pool, config["pairs_per_stratum"])):
            add(kind, pair)
    controls = [
        Scenario("D" + s.scenario_id[1:], "control", (), s.start, (), frozenset()) for s in cases
    ]
    return cases + controls


@dataclass(frozen=True)
class Profile:
    missing: frozenset[str]
    correct: dict[str, bool]
    permutation: tuple[str, ...]


def simulate(case, ids, seed, *, spread, slip, guess):
    """Common uniform draws across noise levels, per ID in canonical order."""
    ids = sorted(ids)
    state, noise, choice = (
        Random(f"p6/{stream}/{case.scenario_id}/{seed}") for stream in ("state", "noise", "choice")
    )
    missing = frozenset(case.roots).union(
        x for x in ids if state.random() < spread and x in case.descendants
    )
    correct = {x: (noise.random() < guess if x in missing else noise.random() >= slip) for x in ids}
    choice.shuffle(ids)
    return Profile(missing, correct, tuple(ids))


def route(rank, start, profile, budget):
    from .strategy import choose

    if not 1 <= budget <= len(profile.correct):
        raise ValueError("Invalid budget")
    seen, errors, steps = set(), set(), []
    for i in range(budget):
        x = choose(rank, seen, errors) if i else start
        random_step = x is None
        if random_step:
            x = next(a for a in profile.permutation if a not in seen)
        if x in seen:
            raise ValueError("Repeated question")
        seen.add(x)
        correct = profile.correct[x]
        if not correct:
            errors.add(x)
        steps.append((x, correct, random_step))
    return steps
