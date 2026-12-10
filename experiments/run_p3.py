"""Run P3: Semantic graph construction, MICO evaluation, and AL-CPL similarity-vs-prerequisite analysis."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from mico_network.data_io import (
    ROOT_DIR,
    create_frozen_mico_semantic_splits,
    load_alcpl_data_mining,
    load_mico_cards,
    load_mico_semantic_relations,
)
from mico_network.graph_builder import (
    analyze_alcpl_similarity_vs_prerequisites,
    build_semantic_graph,
    evaluate_graph_on_mico_pairs,
    tune_on_mico_dev,
)

METHODS = ("tfidf", "e5_small", "qwen3_embedding")
BUILDERS = ("threshold", "union_knn", "mutual_knn", "hybrid_knn_threshold")
METHOD_LABELS = {
    "tfidf": "TF-IDF",
    "e5_small": "multilingual-e5-small",
    "qwen3_embedding": "Qwen3-Embedding-0.6B",
}


def _plot_mico_eval_bars(eval_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 5.0), constrained_layout=True)
    x = np.arange(len(BUILDERS))
    width = 0.25
    colors = {"tfidf": "#4C78A8", "e5_small": "#F58518", "qwen3_embedding": "#54A24B"}

    for idx, method in enumerate(METHODS):
        sub = eval_df[eval_df["method"] == method].set_index("builder").loc[list(BUILDERS)]
        vals = sub["eval_f1"].to_numpy()
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=METHOD_LABELS[method], color=colors[method])
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(["Threshold", "Union kNN", "Mutual kNN", "Hybrid (kNN+τ)"])
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("F1 на отложенном подмножестве MICO eval")
    ax.set_title("P3: Качество восстановления размеченных семантических связей MICO (предварительно)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=3, frameon=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_alcpl_sim_vs_prereq(
    alcpl_sims: dict[str, np.ndarray],
    concept_ids: list[str],
    dm_prereqs: pd.DataFrame,
    out_path: Path,
) -> None:
    id_to_idx = {cid: i for i, cid in enumerate(concept_ids)}
    direct_pairs: set[tuple[str, str]] = set()
    transitive_pairs: set[tuple[str, str]] = set()
    pos_unordered: set[tuple[str, str]] = set()
    indep_neg: set[tuple[str, str]] = set()

    for _, row in dm_prereqs.iterrows():
        u, v = str(row["source_concept_id"]), str(row["target_concept_id"])
        pair = (u, v) if u < v else (v, u)
        if row["label"] == "positive":
            pos_unordered.add(pair)
            if row["dependency_type"] == "direct":
                direct_pairs.add(pair)
            else:
                transitive_pairs.add(pair)
        elif row["negative_type"] == "independent_negative":
            indep_neg.add(pair)
    indep_neg -= pos_unordered

    cats = [
        ("Прямые\nпредпосылки", sorted(direct_pairs)),
        ("Транзитивные\nпредпосылки", sorted(transitive_pairs)),
        ("Независимые\nотрицательные", sorted(indep_neg)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.5), constrained_layout=True)
    for ax, method in zip(axes, METHODS):
        sim = alcpl_sims[method]
        data = [[sim[id_to_idx[u], id_to_idx[v]] for u, v in pairs] for _, pairs in cats]
        ax.boxplot(data, tick_labels=[c[0] for c in cats], showfliers=False)
        ax.set_title(METHOD_LABELS[method], fontsize=11)
        ax.set_ylabel("Косинусное сходство")
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", labelsize=8)

    fig.suptitle(
        "Связь семантического сходства и учебных предпосылок в AL-CPL Data Mining (не оценка качества семантики)",
        fontsize=12,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_p3() -> dict[str, object]:
    metrics_dir = ROOT_DIR / "outputs/metrics"
    sim_dir = metrics_dir / "similarity"
    graphs_dir = ROOT_DIR / "outputs/graphs"
    figures_dir = ROOT_DIR / "outputs/figures"
    (graphs_dir / "mico").mkdir(parents=True, exist_ok=True)
    (graphs_dir / "alcpl_dm").mkdir(parents=True, exist_ok=True)

    cards_df = load_mico_cards()
    mico_ids = list(cards_df["card_id"])
    mico_node_attrs = {
        str(r["card_id"]): {
            "label": f"{r['card_id']}: {r['concept']}",
            "concept": str(r["concept"]),
            "topic": str(r["topic"]),
            "difficulty": str(r["difficulty"]),
        }
        for _, r in cards_df.iterrows()
    }

    dev_df, eval_df = create_frozen_mico_semantic_splits(seed=42)
    all_sem_df = load_mico_semantic_relations()
    all_labeled_pairs = {
        (str(r["card_a"]), str(r["card_b"]))
        if str(r["card_a"]) < str(r["card_b"])
        else (str(r["card_b"]), str(r["card_a"]))
        for _, r in all_sem_df.iterrows()
    }

    dev_grid_frames: list[pd.DataFrame] = []
    eval_summary_rows: list[dict[str, object]] = []
    all_knn_sweep_rows: list[dict[str, object]] = []

    for method in METHODS:
        sim = np.load(sim_dir / f"mico_{method}_similarity.npy")
        grid_df, best_by_builder = tune_on_mico_dev(sim, mico_ids, dev_df, all_labeled_pairs)
        grid_df.insert(0, "method", method)
        dev_grid_frames.append(grid_df)

        # Save dev-tuned winner evaluation on eval_df and all_sem_df
        for builder in BUILDERS:
            best = best_by_builder[builder]
            k_val = None if pd.isna(best["k"]) else int(best["k"])
            tau_val = None if pd.isna(best["tau"]) else float(best["tau"])
            graph = build_semantic_graph(
                sim,
                mico_ids,
                builder,
                tau=tau_val,
                k=k_val,
                node_attrs=mico_node_attrs,
            )
            nx.write_gexf(graph, graphs_dir / "mico" / f"mico_{method}_{builder}.gexf")

            m_dev = evaluate_graph_on_mico_pairs(graph, dev_df, all_labeled_pairs)
            m_eval = evaluate_graph_on_mico_pairs(graph, eval_df, all_labeled_pairs)
            m_all = evaluate_graph_on_mico_pairs(graph, all_sem_df, all_labeled_pairs)

            eval_summary_rows.append(
                {
                    "method": method,
                    "builder": builder,
                    "tuned_k": k_val,
                    "tuned_tau": tau_val,
                    "dev_precision": round(m_dev.precision, 4),
                    "dev_recall": round(m_dev.recall, 4),
                    "dev_f1": round(m_dev.f1, 4),
                    "eval_precision": round(m_eval.precision, 4),
                    "eval_recall": round(m_eval.recall, 4),
                    "eval_f1": round(m_eval.f1, 4),
                    "eval_tp": m_eval.tp,
                    "eval_fp": m_eval.fp,
                    "eval_fn": m_eval.fn,
                    "eval_tn": m_eval.tn,
                    "all_labeled_precision": round(m_all.precision, 4),
                    "all_labeled_recall": round(m_all.recall, 4),
                    "all_labeled_f1": round(m_all.f1, 4),
                    "total_edges": m_eval.total_edges,
                    "unlabeled_predicted": m_eval.unlabeled_predicted,
                    "evaluation_scope": "preliminary_labeled_subset",
                }
            )

        # Also save all k=2..6 results on eval_df for union_knn and mutual_knn (not only best)
        for k in (2, 3, 4, 5, 6):
            for builder in ("union_knn", "mutual_knn"):
                g = build_semantic_graph(sim, mico_ids, builder, k=k)
                m_ev = evaluate_graph_on_mico_pairs(g, eval_df, all_labeled_pairs)
                all_knn_sweep_rows.append(
                    {
                        "method": method,
                        "builder": builder,
                        "k": k,
                        "eval_precision": round(m_ev.precision, 4),
                        "eval_recall": round(m_ev.recall, 4),
                        "eval_f1": round(m_ev.f1, 4),
                        "eval_tp": m_ev.tp,
                        "eval_fp": m_ev.fp,
                        "eval_fn": m_ev.fn,
                        "eval_tn": m_ev.tn,
                        "total_edges": m_ev.total_edges,
                        "unlabeled_predicted": m_ev.unlabeled_predicted,
                        "evaluation_scope": "preliminary_labeled_subset",
                    }
                )

    pd.concat(dev_grid_frames, ignore_index=True).to_csv(metrics_dir / "p3_mico_dev_grid.csv", index=False)
    eval_summary_df = pd.DataFrame(eval_summary_rows)
    eval_summary_df.to_csv(metrics_dir / "p3_mico_eval_results.csv", index=False)
    pd.DataFrame(all_knn_sweep_rows).to_csv(metrics_dir / "p3_mico_knn_sweep_eval.csv", index=False)
    _plot_mico_eval_bars(eval_summary_df, figures_dir / "p3_mico_eval_comparison.png")

    # Contour B: AL-CPL Data Mining similarity-vs-prerequisite analysis + semantic graphs for P4 topology
    dm_concepts, dm_prereqs = load_alcpl_data_mining()
    alcpl_ids = list(dm_concepts["concept_id"])
    alcpl_attrs = {
        str(r["concept_id"]): {
            "label": str(r["concept_name"]),
            "concept_key": str(r["concept_key"]),
        }
        for _, r in dm_concepts.iterrows()
    }

    alcpl_sims: dict[str, np.ndarray] = {}
    dist_frames: list[pd.DataFrame] = []
    alcpl_stats: dict[str, object] = {}

    for method in METHODS:
        sim = np.load(sim_dir / f"alcpl_dm_{method}_similarity.npy")
        alcpl_sims[method] = sim
        dist_df, stats_dict = analyze_alcpl_similarity_vs_prerequisites(sim, alcpl_ids, dm_prereqs)
        dist_df.insert(0, "method", method)
        dist_frames.append(dist_df)
        alcpl_stats[method] = stats_dict

        # Build comparable AL-CPL semantic graphs (for P4 network topology analysis; threshold = 75th off-diag percentile)
        iu = np.triu_indices(len(alcpl_ids), k=1)
        tau_p75 = float(np.percentile(sim[iu], 75))
        tau_p90 = float(np.percentile(sim[iu], 90))
        for b_name, kw in [
            ("threshold", {"tau": tau_p90}),
            ("union_knn", {"k": 3}),
            ("mutual_knn", {"k": 3}),
            ("hybrid_knn_threshold", {"k": 4, "tau": tau_p75}),
        ]:
            g = build_semantic_graph(sim, alcpl_ids, b_name, node_attrs=alcpl_attrs, **kw)
            nx.write_gexf(g, graphs_dir / "alcpl_dm" / f"alcpl_dm_{method}_{b_name}.gexf")

    pd.concat(dist_frames, ignore_index=True).to_csv(
        metrics_dir / "p3_alcpl_sim_vs_prereq_distributions.csv", index=False
    )
    (metrics_dir / "p3_alcpl_sim_vs_prereq_stats.json").write_text(
        json.dumps(alcpl_stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _plot_alcpl_sim_vs_prereq(alcpl_sims, alcpl_ids, dm_prereqs, figures_dir / "p3_alcpl_sim_vs_prereq.png")

    return {
        "mico_eval_rows": len(eval_summary_df),
        "alcpl_stats": alcpl_stats,
    }


if __name__ == "__main__":
    res = run_p3()
    print(pd.read_csv(ROOT_DIR / "outputs/metrics/p3_mico_eval_results.csv").to_string(index=False))
    print("\nAL-CPL similarity vs prerequisite stats:")
    print(json.dumps(res["alcpl_stats"], indent=2, ensure_ascii=False))
