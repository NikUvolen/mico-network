"""Hypothesis construction and retrospective scoring, never called during choice."""

import networkx as nx


def strict_ancestors(strict):
    return {x: nx.ancestors(strict, x) for x in strict}


def hypotheses(errors, ancestors):
    return {x for x in errors if errors.isdisjoint(ancestors[x])}


def evaluate(steps, roots, missing, ancestors, *, random_policy=False):
    budget = len(steps)
    errors = {x for x, correct, _ in steps if not correct}
    filtered = hypotheses(errors, ancestors)
    random_steps = sum(r for _, _, r in steps)
    found = [i for i, (x, ok, _) in enumerate(steps, 1) if not ok and x in roots]
    first = found[0] if found else None
    last = found[-1] if found and len(found) == len(roots) else None
    metrics = {
        "root_hit": int(bool(found)) if roots else None,
        "root_recall": len(found) / len(roots) if roots else None,
        "all_found": int(last is not None) if roots else None,
        "visited": sum(x in roots for x, _, _ in steps) / len(roots) if roots else None,
        "miss": int(not found) if roots else None,
        "first_success": first,
        "all_success": last,
        "first_capped": (first or budget) if roots else None,
        "all_capped": (last or budget) if roots else None,
        "outside": sum(x not in missing for x, _, _ in steps),
        "random_steps": random_steps,
        "fallback": 0 if random_policy else random_steps,
    }
    for name, candidates in (("raw", errors), ("strict", filtered)):
        tp = len(candidates.intersection(roots))
        fp = len(candidates) - tp
        metrics[name + "_precision"] = tp / (len(candidates) or 1) if roots else None
        metrics[name + "_recall"] = tp / len(roots) if roots else None
        metrics[name + "_f1"] = 2 * tp / (len(candidates) + len(roots)) if roots else None
        metrics[name + "_false"] = fp
        metrics[name + "_any_false"] = int(fp > 0)
    return metrics, errors, filtered
