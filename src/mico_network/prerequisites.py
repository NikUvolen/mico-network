"""Directed prerequisite predictions and benchmark evaluation."""

from __future__ import annotations

import json
import math

DIRECTIONAL = {"A_TO_B", "B_TO_A"}
RELATIONS = DIRECTIONAL | {"NONE", "UNCERTAIN"}


def pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def validate_response(response: dict) -> dict:
    choice, = response["choices"]
    if choice["finish_reason"] != "stop":
        raise ValueError("Completion did not stop normally")

    def unique_keys(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Repeated JSON key")
        return fields

    result = json.loads(choice["message"]["content"], object_pairs_hook=unique_keys)
    if not isinstance(result, dict) or set(result) != {"relation", "strength", "confidence", "explanation"}:
        raise ValueError("Unexpected prerequisite response fields")
    relation, strength = result["relation"], result["strength"]
    if relation not in RELATIONS:
        raise ValueError("Unknown relation")
    if relation in DIRECTIONAL and strength not in {"required", "helpful"}:
        raise ValueError("Missing or invalid strength")
    if relation not in DIRECTIONAL and strength is not None:
        raise ValueError("Strength is only defined for directed relations")
    confidence = result["confidence"]
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1 or not math.isfinite(confidence):
        raise ValueError("Invalid confidence")
    explanation = result["explanation"]
    if not isinstance(explanation, str) or not explanation.strip() or len(explanation) > 500:
        raise ValueError("Invalid explanation")
    return result


def directed_edge(result: dict | None, a: str, b: str) -> tuple[str, str] | None:
    if result and result["relation"] == "A_TO_B":
        return a, b
    if result and result["relation"] == "B_TO_A":
        return b, a
    return None


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def binary_metrics(truth: list[bool], predictions: list[bool]) -> dict:
    tp = fp = fn = tn = 0
    for actual, predicted in zip(truth, predictions, strict=True):
        if actual and predicted:
            tp += 1
        elif predicted:
            fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    return {
        "n": len(truth), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": ratio(tp, tp + fp) if tp + fp else (0.0 if tp + fn else None),
        "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": ratio(tp + tn, len(truth)),
        "balanced_accuracy": ((recall + specificity) / 2
                              if recall is not None and specificity is not None else None),
    }


def result_status(result: dict | None) -> str:
    return result["relation"] if result is not None else "TECHNICAL_ERROR"


def evaluate_benchmark(rows: list[dict], predictions: list[dict], similarity, boundaries) -> tuple[dict, list[dict]]:
    by_pair = {pair_key(record["a"], record["b"]): record for record in predictions}
    details = []
    for row in rows:
        a, b = row["source_concept_id"], row["target_concept_id"]
        key = pair_key(a, b)
        record = by_pair[key]
        result = record["result"]
        edge = directed_edge(result, record["a"], record["b"])
        details.append({
            "source": a, "target": b, "source_name": row["source_name"], "target_name": row["target_name"],
            "positive": row["label"] == "positive", "predicted": edge == (a, b),
            "dependency_type": row["dependency_type"], "negative_type": row["negative_type"],
            "status": result_status(result), "edge": edge,
            "strength": result["strength"] if result else None,
            "confidence": result["confidence"] if result else None,
            "explanation": result["explanation"] if result else None,
            "similarity": float(similarity[key]),
        })

    def metrics(subset):
        return binary_metrics([row["positive"] for row in subset], [row["predicted"] for row in subset])

    resolved = [row for row in details if row["status"] in DIRECTIONAL | {"NONE"}]
    positives = [row for row in details if row["positive"]]
    asserted = [row for row in positives if row["edge"] is not None]
    independent = {
        pair_key(row["source"], row["target"]): row for row in details
        if row["negative_type"] == "independent_negative"
    }
    per_dependency = {}
    for kind in ("direct", "transitive"):
        group = [row for row in positives if row["dependency_type"] == kind]
        keys = {pair_key(row["source"], row["target"]) for row in group}
        per_dependency[kind] = metrics([
            row for row in details if pair_key(row["source"], row["target"]) in keys
        ])
    bins = [-math.inf, *boundaries, math.inf]
    uncertain = sum(result_status(row["result"]) == "UNCERTAIN" for row in predictions)
    technical_errors = sum(row["result"] is None for row in predictions)
    return {
        "overall": metrics(details), "conditional": metrics(resolved),
        "coverage_directions": ratio(len(resolved), len(details)),
        "accuracy_abstentions_wrong": ratio(sum(row["positive"] == row["predicted"] for row in resolved), len(details)),
        "pairs": len(by_pair),
        "uncertain_pairs": uncertain, "uncertain_rate": ratio(uncertain, len(predictions)),
        "technical_error_pairs": technical_errors, "technical_error_rate": ratio(technical_errors, len(predictions)),
        "coverage_pairs": ratio(sum(result_status(row["result"]) in DIRECTIONAL | {"NONE"}
                                    for row in predictions), len(predictions)),
        "direction": {
            "known_positive_pairs": len(positives),
            "asserted_directions": len(asserted),
            "correct_directions": sum(row["predicted"] for row in asserted),
            "reversed_directions": sum(not row["predicted"] for row in asserted),
            "accuracy_all": ratio(sum(row["predicted"] for row in asserted), len(positives)),
            "accuracy_when_asserted": ratio(sum(row["predicted"] for row in asserted), len(asserted)),
        },
        "independent_negative_pairs": {
            "n": len(independent),
            "explicit_none": sum(row["status"] == "NONE" for row in independent.values()),
            "explicit_none_rate": ratio(sum(row["status"] == "NONE" for row in independent.values()), len(independent)),
            "incorrect_direction": sum(row["edge"] is not None for row in independent.values()),
            "incorrect_direction_rate": ratio(sum(row["edge"] is not None for row in independent.values()), len(independent)),
        },
        "by_dependency": per_dependency,
        "by_negative_type": {
            kind: metrics([row for row in details if row["negative_type"] == kind])
            for kind in ("reversed_positive", "independent_negative")
        },
        "by_similarity": [
            {
                "minimum": None if not math.isfinite(low) else low,
                "maximum_exclusive": None if not math.isfinite(high) else high,
                **metrics([row for row in details if low <= row["similarity"] < high]),
            }
            for low, high in zip(bins, bins[1:])
        ],
        "confusion_by_status": {
            status: metrics([row for row in details if row["status"] == status])
            for status in sorted(RELATIONS | {"TECHNICAL_ERROR"})
        },
    }, details


def order_sensitivity(canonical: list[dict], reversed_order: list[dict]) -> dict:
    primary = {pair_key(row["a"], row["b"]): row for row in canonical}
    defined, matches, all_matches, flips = 0, 0, 0, 0
    pairs = []
    for row in reversed_order:
        key = pair_key(row["a"], row["b"])
        original = primary[key]
        before = directed_edge(original["result"], original["a"], original["b"]) or result_status(original["result"])
        after = directed_edge(row["result"], row["a"], row["b"]) or result_status(row["result"])
        all_matches += before == after
        if before not in ("UNCERTAIN", "TECHNICAL_ERROR") and after not in ("UNCERTAIN", "TECHNICAL_ERROR"):
            defined += 1
            matches += before == after
        flipped = isinstance(before, tuple) and isinstance(after, tuple) and before == after[::-1]
        flips += flipped
        pairs.append({"pair": key, "original_normalized": before, "swapped_normalized": after, "direction_flipped": flipped})
    return {
        "n": len(pairs), "agreement_all": ratio(all_matches, len(pairs)), "matching_all": all_matches,
        "defined_in_both": defined, "agreement_defined": ratio(matches, defined),
        "direction_flips": flips, "pairs": pairs,
    }
