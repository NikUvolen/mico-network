"""Pure choice rules. None requests a uniform draw from the simulator."""

from functools import lru_cache

import networkx as nx


def prerequisite(dag):
    # Candidate -> error in the original DAG. Shortest distances on the reverse.
    ancestors = {
        x: {a: d for a, d in row.items() if d}
        for x, row in nx.all_pairs_shortest_path_length(dag.reverse(copy=False))
    }

    @lru_cache(maxsize=8192)
    def rank(errors):
        support = {}
        for x in errors:
            for a, d in ancestors[x].items():
                support.setdefault(a, []).append(d)

        def key(a):
            ds = support[a]
            return (1 not in ds, -len(ds), sum(ds), a)

        return tuple(sorted(support, key=key))

    return rank


def similarity(weights):
    @lru_cache(maxsize=8192)
    def rank(errors):
        best = {}
        for x in errors:
            for a, w in weights[x].items():
                if a not in best or w > best[a]:
                    best[a] = w
        return tuple(sorted(best, key=lambda a: (-best[a], a)))

    return rank


def strategies(full, strict, graph, matrix):
    sparse = {x: {a: d["weight"] for a, d in graph[x].items()} for x in graph}
    return {
        "Random": lambda errors: (),
        "Semantic Graph": similarity(sparse),
        "Semantic Full": similarity(matrix.to_dict(orient="index")),
        "Prerequisite Full": prerequisite(full),
        "Prerequisite Strict": prerequisite(strict),
    }


def choose(rank, seen, errors):
    return next((x for x in rank(frozenset(errors)) if x not in seen), None)
