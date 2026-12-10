"""Run P4: Network metrics, Louvain community detection, stability, ARI/NMI, and reference DAG analysis."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from mico_network.data_io import ROOT_DIR, load_alcpl_data_mining, load_mico_cards
from mico_network.network_analysis import (
    compute_directed_dag_metrics,
    compute_network_metrics,
    run_louvain_and_stability,
)

METHODS = ("tfidf", "e5_small", "qwen3_embedding")
BUILDERS = ("threshold", "union_knn", "mutual_knn", "hybrid_knn_threshold")
METHOD_LABELS = {
    "tfidf": "TF-IDF",
    "e5_small": "multilingual-e5-small",
    "qwen3_embedding": "Qwen3-Embedding-0.6B",
}


def _plot_ari_nmi(mico_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), constrained_layout=True)
    x = np.arange(len(BUILDERS))
    width = 0.25
    colors = {"tfidf": "#4C78A8", "e5_small": "#F58518", "qwen3_embedding": "#54A24B"}

    for ax, col, title in [
        (axes[0], "ari_vs_topics", "ARI относительно 3 тем MICO"),
        (axes[1], "nmi_vs_topics", "NMI относительно 3 тем MICO"),
    ]:
        for idx, method in enumerate(METHODS):
            sub = mico_df[mico_df["method"] == method].set_index("builder").loc[list(BUILDERS)]
            vals = sub[col].to_numpy()
            bars = ax.bar(x + (idx - 1) * width, vals, width, label=METHOD_LABELS[method], color=colors[method])
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    max(0.0, float(v)) + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(["Threshold", "Union kNN", "Mutual kNN", "Hybrid"])
        ax.set_ylim(-0.05, 1.15)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("P4: Соответствие сообществ Louvain тематическим группам MICO", fontsize=12, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_network_structure(mico_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), constrained_layout=True)
    x = np.arange(len(BUILDERS))
    width = 0.25
    colors = {"tfidf": "#4C78A8", "e5_small": "#F58518", "qwen3_embedding": "#54A24B"}

    for ax, col, title in [
        (axes[0], "modularity_mean", "Модулярность (Louvain)"),
        (axes[1], "avg_clustering", "Средний коэфф. кластеризации"),
        (axes[2], "isolated_fraction", "Доля изолированных узлов"),
    ]:
        for idx, method in enumerate(METHODS):
            sub = mico_df[mico_df["method"] == method].set_index("builder").loc[list(BUILDERS)]
            vals = sub[col].to_numpy()
            ax.bar(x + (idx - 1) * width, vals, width, label=METHOD_LABELS[method], color=colors[method])
        ax.set_xticks(x)
        ax.set_xticklabels(["Threshold", "Union kNN", "Mutual kNN", "Hybrid"], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        if col == "modularity_mean":
            ax.legend(fontsize=8)

    fig.suptitle("P4: Сетевые характеристики семантических графов MICO (45 карточек)", fontsize=12, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_p4() -> dict[str, object]:
    graphs_dir = ROOT_DIR / "outputs/graphs"
    metrics_dir = ROOT_DIR / "outputs/metrics"
    figures_dir = ROOT_DIR / "outputs/figures"

    cards_df = load_mico_cards()
    mico_ids = list(cards_df["card_id"])
    mico_topics = list(cards_df["topic"])
    card_concept = dict(zip(cards_df["card_id"], cards_df["concept"]))

    mico_rows: list[dict[str, object]] = []
    top_nodes_report: dict[str, object] = {}

    for method in METHODS:
        for builder in BUILDERS:
            gexf_path = graphs_dir / "mico" / f"mico_{method}_{builder}.gexf"
            graph = nx.read_gexf(gexf_path)
            topo = compute_network_metrics(graph)
            comm = run_louvain_and_stability(
                graph,
                node_order=mico_ids,
                seeds=(42, 43, 44, 45, 46),
                resolution=1.0,
                ground_truth_labels=mico_topics,
            )

            # Attach computed Louvain community, PageRank, and Betweenness to GEXF for Gephi visualization
            node_comm = dict(zip(mico_ids, comm["primary_labels"]))
            for nid in mico_ids:
                graph.nodes[nid]["louvain_community"] = f"C{node_comm[nid]}"
                graph.nodes[nid]["pagerank"] = float(topo["node_pagerank"][nid])
                graph.nodes[nid]["betweenness"] = float(topo["node_betweenness"][nid])
            nx.write_gexf(graph, gexf_path)

            key = f"mico_{method}_{builder}"
            top_nodes_report[key] = {
                "top_pagerank": [
                    {"id": nid, "concept": card_concept.get(nid, nid), "score": sc}
                    for nid, sc in topo["top_pagerank"]
                ],
                "top_betweenness": [
                    {"id": nid, "concept": card_concept.get(nid, nid), "score": sc}
                    for nid, sc in topo["top_betweenness"]
                ],
            }

            mico_rows.append(
                {
                    "method": method,
                    "builder": builder,
                    "nodes": topo["nodes"],
                    "edges": topo["edges"],
                    "density": topo["density"],
                    "avg_degree": topo["avg_degree"],
                    "avg_weighted_degree": topo["avg_weighted_degree"],
                    "avg_pagerank": topo["avg_pagerank"],
                    "max_pagerank": topo["max_pagerank"],
                    "avg_betweenness": topo["avg_betweenness"],
                    "max_betweenness": topo["max_betweenness"],
                    "avg_clustering": topo["avg_clustering"],
                    "avg_clustering_weighted": topo["avg_clustering_weighted"],
                    "connected_components": topo["connected_components"],
                    "isolated_nodes": topo["isolated_nodes"],
                    "isolated_fraction": topo["isolated_fraction"],
                    "num_communities_mean": comm["num_communities_mean"],
                    "modularity_mean": comm["modularity_mean"],
                    "modularity_std": comm["modularity_std"],
                    "stability_pairwise_ari_mean": comm["stability_pairwise_ari_mean"],
                    "stability_pairwise_ari_min": comm["stability_pairwise_ari_min"],
                    "ari_vs_topics": comm["ari_vs_topics"],
                    "nmi_vs_topics": comm["nmi_vs_topics"],
                }
            )

    mico_df = pd.DataFrame(mico_rows)
    mico_df.to_csv(metrics_dir / "p4_mico_network_metrics.csv", index=False)
    _plot_ari_nmi(mico_df, figures_dir / "p4_mico_communities_ari_nmi.png")
    _plot_network_structure(mico_df, figures_dir / "p4_mico_network_metrics.png")

    # Contour B: AL-CPL Data Mining semantic graphs (NO ARI/NMI because no topic labels exist)
    dm_concepts, dm_prereqs = load_alcpl_data_mining()
    alcpl_ids = list(dm_concepts["concept_id"])
    alcpl_name = dict(zip(dm_concepts["concept_id"], dm_concepts["concept_name"]))

    alcpl_rows: list[dict[str, object]] = []
    for method in METHODS:
        for builder in BUILDERS:
            gexf_path = graphs_dir / "alcpl_dm" / f"alcpl_dm_{method}_{builder}.gexf"
            graph = nx.read_gexf(gexf_path)
            topo = compute_network_metrics(graph)
            comm = run_louvain_and_stability(
                graph,
                node_order=alcpl_ids,
                seeds=(42, 43, 44, 45, 46),
                resolution=1.0,
                ground_truth_labels=None,
            )
            alcpl_rows.append(
                {
                    "method": method,
                    "builder": builder,
                    "nodes": topo["nodes"],
                    "edges": topo["edges"],
                    "density": topo["density"],
                    "avg_degree": topo["avg_degree"],
                    "avg_weighted_degree": topo["avg_weighted_degree"],
                    "max_pagerank": topo["max_pagerank"],
                    "max_betweenness": topo["max_betweenness"],
                    "avg_clustering": topo["avg_clustering"],
                    "connected_components": topo["connected_components"],
                    "isolated_nodes": topo["isolated_nodes"],
                    "isolated_fraction": topo["isolated_fraction"],
                    "num_communities_mean": comm["num_communities_mean"],
                    "modularity_mean": comm["modularity_mean"],
                    "stability_pairwise_ari_mean": comm["stability_pairwise_ari_mean"],
                }
            )

    pd.DataFrame(alcpl_rows).to_csv(metrics_dir / "p4_alcpl_semantic_network_metrics.csv", index=False)

    # Reference AL-CPL Data Mining DAG (transitively reduced minimal partial-order representation, all 120 nodes)
    pos_df = dm_prereqs[dm_prereqs["label"] == "positive"]
    full_dag = nx.DiGraph()
    for _, r in dm_concepts.iterrows():
        full_dag.add_node(
            str(r["concept_id"]),
            label=str(r["concept_name"]),
            concept_key=str(r["concept_key"]),
            has_positive_edges=bool(not r["is_isolate_in_pos_dag"]),
        )
    full_dag.add_edges_from(zip(pos_df["source_concept_id"], pos_df["target_concept_id"]))
    tr_dag = nx.transitive_reduction(full_dag)
    for nid in full_dag.nodes():
        tr_dag.nodes[nid].update(full_dag.nodes[nid])

    dag_metrics = compute_directed_dag_metrics(tr_dag)
    pr_dag = nx.pagerank(tr_dag)
    btw_dag = nx.betweenness_centrality(tr_dag, normalized=True)
    for nid in tr_dag.nodes():
        tr_dag.nodes[nid]["pagerank"] = float(pr_dag[nid])
        tr_dag.nodes[nid]["betweenness"] = float(btw_dag[nid])
        tr_dag.nodes[nid]["in_degree"] = int(tr_dag.in_degree(nid))
        tr_dag.nodes[nid]["out_degree"] = int(tr_dag.out_degree(nid))
        tr_dag.nodes[nid]["total_degree"] = int(tr_dag.degree(nid))

    nx.write_gexf(tr_dag, graphs_dir / "alcpl_dm" / "alcpl_dm_reference_dag_tr.gexf")

    top_nodes_report["alcpl_dm_reference_dag_tr"] = {
        "representation_note": "Математически минимальное представление строгого частичного порядка (транзитивная редукция, 120 вершин, 112 рёбер).",
        "top_pagerank": [
            {"id": nid, "concept": alcpl_name.get(nid, nid), "score": sc}
            for nid, sc in dag_metrics["top_pagerank"]
        ],
        "top_betweenness": [
            {"id": nid, "concept": alcpl_name.get(nid, nid), "score": sc}
            for nid, sc in dag_metrics["top_betweenness"]
        ],
    }

    (metrics_dir / "p4_alcpl_reference_dag_metrics.json").write_text(
        json.dumps(dag_metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (metrics_dir / "p4_top_central_nodes.json").write_text(
        json.dumps(top_nodes_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "mico_rows": len(mico_df),
        "alcpl_rows": len(alcpl_rows),
        "dag_metrics": dag_metrics,
    }


if __name__ == "__main__":
    res = run_p4()
    print("=== P4 MICO Network Metrics ===")
    print(pd.read_csv(ROOT_DIR / "outputs/metrics/p4_mico_network_metrics.csv").to_string(index=False))
    print("\n=== P4 AL-CPL Reference DAG (Transitive Reduction) ===")
    print(json.dumps(res["dag_metrics"], indent=2, ensure_ascii=False))
