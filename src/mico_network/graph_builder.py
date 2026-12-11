"""P3: Undirected weighted semantic graph builders, dev tuning, eval, and similarity-vs-prereq analysis."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score


@dataclass
class EvalMetrics:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    tn: int
    total_edges: int
    unlabeled_predicted: int


def _top_k_sets(sim: np.ndarray, k: int) -> list[set[int]]:
    n = sim.shape[0]
    if k <= 0:
        return [set() for _ in range(n)]
    top_sets: list[set[int]] = []
    for i in range(n):
        row = sim[i].copy()
        row[i] = -np.inf
        # Deterministic tie-breaking by negative index via stable sort
        order = np.argsort(-row, kind="mergesort")
        chosen = {int(j) for j in order[: min(k, n - 1)] if row[j] > 0.0}
        top_sets.append(chosen)
    return top_sets


def build_semantic_graph(
    sim: np.ndarray,
    node_ids: list[str],
    builder: str,
    tau: float | None = None,
    k: int | None = None,
    node_attrs: dict[str, dict[str, object]] | None = None,
) -> nx.Graph:
    """Build an undirected weighted semantic graph from a cosine similarity matrix."""
    n = len(node_ids)
    graph = nx.Graph()
    for nid in node_ids:
        attrs = dict(node_attrs[nid]) if node_attrs and nid in node_attrs else {}
        graph.add_node(nid, **attrs)

    if builder == "threshold":
        if tau is None:
            raise ValueError("tau is required for threshold builder")
        for i in range(n):
            for j in range(i + 1, n):
                w = float(sim[i, j])
                if w >= tau and w > 0.0:
                    graph.add_edge(node_ids[i], node_ids[j], weight=w)
    elif builder == "union_knn":
        if k is None:
            raise ValueError("k is required for union_knn builder")
        top_sets = _top_k_sets(sim, k)
        for i in range(n):
            for j in range(i + 1, n):
                if j in top_sets[i] or i in top_sets[j]:
                    w = float(sim[i, j])
                    if w > 0.0:
                        graph.add_edge(node_ids[i], node_ids[j], weight=w)
    elif builder == "mutual_knn":
        if k is None:
            raise ValueError("k is required for mutual_knn builder")
        top_sets = _top_k_sets(sim, k)
        for i in range(n):
            for j in range(i + 1, n):
                if j in top_sets[i] and i in top_sets[j]:
                    w = float(sim[i, j])
                    if w > 0.0:
                        graph.add_edge(node_ids[i], node_ids[j], weight=w)
    elif builder == "hybrid_knn_threshold":
        if k is None or tau is None:
            raise ValueError("k and tau are required for hybrid_knn_threshold builder")
        top_sets = _top_k_sets(sim, k)
        for i in range(n):
            for j in range(i + 1, n):
                if (j in top_sets[i] or i in top_sets[j]) and float(sim[i, j]) >= tau:
                    w = float(sim[i, j])
                    if w > 0.0:
                        graph.add_edge(node_ids[i], node_ids[j], weight=w)
    else:
        raise ValueError(f"Unknown graph builder: {builder}")

    return graph


def evaluate_graph_on_mico_pairs(
    graph: nx.Graph,
    pairs_df: pd.DataFrame,
    all_labeled_pairs: set[tuple[str, str]],
) -> EvalMetrics:
    tp = fp = fn = tn = 0
    for _, row in pairs_df.iterrows():
        a, b = str(row["card_a"]), str(row["card_b"])
        predicted = graph.has_edge(a, b)
        is_pos = str(row["label"]) == "positive"
        if predicted and is_pos:
            tp += 1
        elif predicted and not is_pos:
            fp += 1
        elif not predicted and is_pos:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    unlabeled_pred = 0
    for u, v in graph.edges():
        pair = (u, v) if u < v else (v, u)
        if pair not in all_labeled_pairs:
            unlabeled_pred += 1

    return EvalMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        total_edges=graph.number_of_edges(),
        unlabeled_predicted=unlabeled_pred,
    )


def tune_on_mico_dev(
    sim: np.ndarray,
    node_ids: list[str],
    dev_df: pd.DataFrame,
    tau_grid: list[float] | None = None,
    k_grid: list[int] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Grid-search builder hyperparameters strictly on MICO dev split."""
    dev_pairs = {
        tuple(sorted((a, b))) for a, b in zip(dev_df["card_a"], dev_df["card_b"])
    }
    if tau_grid is None:
        low_grid = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03]
        tau_grid = low_grid + [round(float(x), 3) for x in np.arange(0.04, 0.941, 0.02)]
    if k_grid is None:
        k_grid = [2, 3, 4, 5, 6]

    grid_rows: list[dict[str, object]] = []
    best_by_builder: dict[str, dict[str, object]] = {}

    def _record(builder: str, k_val: int | None, tau_val: float | None, metrics: EvalMetrics) -> None:
        row = {
            "builder": builder,
            "k": k_val,
            "tau": tau_val,
            "dev_precision": round(metrics.precision, 4),
            "dev_recall": round(metrics.recall, 4),
            "dev_f1": round(metrics.f1, 4),
            "dev_tp": metrics.tp,
            "dev_fp": metrics.fp,
            "dev_fn": metrics.fn,
            "dev_tn": metrics.tn,
            "total_edges": metrics.total_edges,
            "outside_dev_predicted": metrics.unlabeled_predicted,
        }
        grid_rows.append(row)

    for tau in tau_grid:
        g = build_semantic_graph(sim, node_ids, "threshold", tau=tau)
        m = evaluate_graph_on_mico_pairs(g, dev_df, dev_pairs)
        _record("threshold", None, tau, m)

    for k in k_grid:
        for builder in ("union_knn", "mutual_knn"):
            g = build_semantic_graph(sim, node_ids, builder, k=k)
            m = evaluate_graph_on_mico_pairs(g, dev_df, dev_pairs)
            _record(builder, k, None, m)

        for tau in tau_grid:
            g = build_semantic_graph(sim, node_ids, "hybrid_knn_threshold", k=k, tau=tau)
            m = evaluate_graph_on_mico_pairs(g, dev_df, dev_pairs)
            _record("hybrid_knn_threshold", k, tau, m)

    grid_df = pd.DataFrame(grid_rows)
    for builder, group in grid_df.groupby("builder", sort=False):
        # Stable grid order resolves ties after dev metrics and edges outside dev.
        sorted_grp = group.sort_values(
            by=["dev_f1", "dev_recall", "dev_precision", "outside_dev_predicted"],
            ascending=[False, False, False, True],
            kind="mergesort",
        )
        best_row = sorted_grp.iloc[0].to_dict()
        best_by_builder[str(builder)] = best_row

    return grid_df, best_by_builder


def analyze_alcpl_similarity_vs_prerequisites(
    sim: np.ndarray,
    concept_ids: list[str],
    dm_prereqs_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Analyze how cosine similarity differs across AL-CPL prerequisite categories.

    This is NOT semantic Precision/Recall evaluation; it investigates the empirical relationship
    between semantic similarity and directed pedagogical prerequisites.
    """
    id_to_idx = {cid: idx for idx, cid in enumerate(concept_ids)}

    direct_pairs: set[tuple[str, str]] = set()
    transitive_pairs: set[tuple[str, str]] = set()
    pos_unordered: set[tuple[str, str]] = set()
    indep_neg_unordered: set[tuple[str, str]] = set()

    for _, row in dm_prereqs_df.iterrows():
        u, v = str(row["source_concept_id"]), str(row["target_concept_id"])
        pair = (u, v) if u < v else (v, u)
        if row["label"] == "positive":
            pos_unordered.add(pair)
            if row["dependency_type"] == "direct":
                direct_pairs.add(pair)
            else:
                transitive_pairs.add(pair)
        elif row["negative_type"] == "independent_negative":
            indep_neg_unordered.add(pair)

    # Remove any pair that happens to overlap (none expected since DAG is asymmetric)
    indep_neg_unordered -= pos_unordered

    all_unordered = {
        (concept_ids[i], concept_ids[j])
        for i in range(len(concept_ids))
        for j in range(i + 1, len(concept_ids))
    }
    unlabeled_unordered = all_unordered - pos_unordered - indep_neg_unordered

    groups = {
        "direct_prerequisite": sorted(direct_pairs),
        "transitive_prerequisite": sorted(transitive_pairs),
        "all_positive_prerequisite": sorted(pos_unordered),
        "independent_negative": sorted(indep_neg_unordered),
        "unlabeled_pairs": sorted(unlabeled_unordered),
    }

    rows = []
    group_scores: dict[str, np.ndarray] = {}
    for name, pairs in groups.items():
        scores = np.array([sim[id_to_idx[u], id_to_idx[v]] for u, v in pairs], dtype=np.float64)
        group_scores[name] = scores
        rows.append(
            {
                "category": name,
                "count": int(len(scores)),
                "min": round(float(np.min(scores)), 4),
                "p25": round(float(np.percentile(scores, 25)), 4),
                "median": round(float(np.median(scores)), 4),
                "mean": round(float(np.mean(scores)), 4),
                "std": round(float(np.std(scores)), 4),
                "p75": round(float(np.percentile(scores, 75)), 4),
                "max": round(float(np.max(scores)), 4),
            }
        )

    pos_scores = group_scores["all_positive_prerequisite"]
    neg_scores = group_scores["independent_negative"]
    y_true = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_score = np.concatenate([pos_scores, neg_scores])
    roc_auc = float(roc_auc_score(y_true, y_score))
    u_stat, p_val = mannwhitneyu(pos_scores, neg_scores, alternative="two-sided")

    stats_summary = {
        "roc_auc_pos_vs_indep_neg": round(roc_auc, 4),
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p_value": float(p_val),
        "mean_diff_pos_minus_neg": round(float(np.mean(pos_scores) - np.mean(neg_scores)), 4),
        "mean_diff_direct_minus_transitive": round(
            float(
                np.mean(group_scores["direct_prerequisite"])
                - np.mean(group_scores["transitive_prerequisite"])
            ),
            4,
        ),
    }
    return pd.DataFrame(rows), stats_summary
