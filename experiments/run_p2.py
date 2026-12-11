"""Run P2: Vector representations, cosine similarity matrices, and heatmaps."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from mico_network.cloudru_client import CloudRuEmbeddingClient
from mico_network.data_io import (
    ROOT_DIR,
    build_mico_card_texts,
    create_frozen_mico_semantic_splits,
    load_alcpl_data_mining,
    load_mico_cards,
    record_input_checksums,
)
from mico_network.vectorization import (
    E5_MODEL_ID,
    E5_REVISION,
    VectorizationResult,
    save_vectorization_artifacts,
    vectorize_e5_small,
    vectorize_qwen3_cloudru,
    vectorize_tfidf,
)

METHOD_LABELS = {
    "tfidf": "TF-IDF",
    "e5_small": "multilingual-e5-small",
    "qwen3_embedding": "Qwen3-Embedding-0.6B",
}


def _plot_heatmaps(
    results: list[VectorizationResult],
    contour: str,
    title: str,
    out_path: Path,
    topic_boundaries: list[int] | None = None,
) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4.6), constrained_layout=True)
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        im = ax.imshow(res.similarity_matrix, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_title(f"{METHOD_LABELS[res.method]}\nmean={res.distribution_stats['mean']:.3f}", fontsize=11)
        ax.set_xlabel("Индекс объекта")
        ax.set_ylabel("Индекс объекта")
        if topic_boundaries:
            for b in topic_boundaries:
                ax.axhline(b - 0.5, color="white", linestyle="--", linewidth=0.9, alpha=0.85)
                ax.axvline(b - 0.5, color="white", linestyle="--", linewidth=0.9, alpha=0.85)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_distributions(
    results: list[VectorizationResult],
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.6), constrained_layout=True)
    colors = {"tfidf": "#4C78A8", "e5_small": "#F58518", "qwen3_embedding": "#54A24B"}
    for res in results:
        n = res.similarity_matrix.shape[0]
        vals = res.similarity_matrix[np.triu_indices(n, k=1)]
        ax.hist(
            vals,
            bins=30,
            alpha=0.45,
            density=True,
            label=f"{METHOD_LABELS[res.method]} (μ={res.distribution_stats['mean']:.3f}, σ={res.distribution_stats['std']:.3f})",
            color=colors.get(res.method),
        )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Косинусное сходство (внедиагональные пары)")
    ax.set_ylabel("Плотность")
    ax.grid(alpha=0.25)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_p2() -> dict[str, object]:
    create_frozen_mico_semantic_splits(seed=42)
    record_input_checksums(ROOT_DIR / "data/processed/input_checksums.json")

    cards_df = load_mico_cards()
    mico_ids = list(cards_df["card_id"])
    mico_texts = build_mico_card_texts(cards_df)

    dm_concepts_df, _ = load_alcpl_data_mining()
    alcpl_ids = list(dm_concepts_df["concept_id"])
    alcpl_texts = list(dm_concepts_df["concept_name"])

    e5_model = SentenceTransformer(E5_MODEL_ID, revision=E5_REVISION)
    cloud_client = CloudRuEmbeddingClient(cache_dir=ROOT_DIR / "outputs/cache/cloudru_embeddings")

    embeddings_dir = ROOT_DIR / "outputs/embeddings"
    metrics_dir = ROOT_DIR / "outputs/metrics"
    figures_dir = ROOT_DIR / "outputs/figures"

    mico_results = [
        vectorize_tfidf(mico_texts, mico_ids, "mico"),
        vectorize_e5_small(mico_texts, mico_ids, "mico", model=e5_model),
        vectorize_qwen3_cloudru(mico_texts, mico_ids, "mico", client=cloud_client),
    ]
    alcpl_results = [
        vectorize_tfidf(alcpl_texts, alcpl_ids, "alcpl_dm"),
        vectorize_e5_small(alcpl_texts, alcpl_ids, "alcpl_dm", model=e5_model),
        vectorize_qwen3_cloudru(alcpl_texts, alcpl_ids, "alcpl_dm", client=cloud_client),
    ]

    summary_rows: list[dict[str, object]] = []
    for res in [*mico_results, *alcpl_results]:
        meta = save_vectorization_artifacts(res, embeddings_dir, metrics_dir)
        summary_rows.append(meta)

    _plot_heatmaps(
        mico_results,
        contour="mico",
        title="Матрицы косинусного сходства MICO (45 карточек; пунктир — границы тем PY / SQL / ALG)",
        out_path=figures_dir / "p2_heatmaps_mico.png",
        topic_boundaries=[15, 30],
    )
    _plot_heatmaps(
        alcpl_results,
        contour="alcpl_dm",
        title="Матрицы косинусного сходства AL-CPL Data Mining (120 понятий)",
        out_path=figures_dir / "p2_heatmaps_alcpl_dm.png",
    )
    _plot_distributions(
        mico_results,
        title="Распределение попарного косинусного сходства: MICO (45 карточек, 990 пар)",
        out_path=figures_dir / "p2_distributions_mico.png",
    )
    _plot_distributions(
        alcpl_results,
        title="Распределение попарного косинусного сходства: AL-CPL Data Mining (120 понятий, 7140 пар)",
        out_path=figures_dir / "p2_distributions_alcpl_dm.png",
    )

    flat_rows = []
    for row in summary_rows:
        dist = row["distribution"]
        flat_rows.append(
            {
                "contour": row["contour"],
                "method": row["method"],
                "num_items": row["num_items"],
                "dimension": row["dimension"],
                "elapsed_sec": row["elapsed_sec"],
                "prompt_tokens": row["prompt_tokens"],
                "cost_rub": row["cost_rub"],
                "cached": row["cached"],
                "min": round(dist["min"], 4),
                "p25": round(dist["p25"], 4),
                "median": round(dist["median"], 4),
                "mean": round(dist["mean"], 4),
                "std": round(dist["std"], 4),
                "p75": round(dist["p75"], 4),
                "max": round(dist["max"], 4),
            }
        )
    pd.DataFrame(flat_rows).to_csv(metrics_dir / "p2_vectorization_summary.csv", index=False)

    payload = {
        "total_cloudru_spent_rub": round(cloud_client.total_spent_rub(), 8),
        "runs": summary_rows,
    }
    (metrics_dir / "p2_vectorization_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    summary = run_p2()
    print(json.dumps({"total_cloudru_spent_rub": summary["total_cloudru_spent_rub"]}, indent=2))
    print(pd.read_csv(ROOT_DIR / "outputs/metrics/p2_vectorization_summary.csv").to_string(index=False))
