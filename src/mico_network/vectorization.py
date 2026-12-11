"""Vectorization methods (TF-IDF, multilingual-e5-small, Qwen3-Embedding-0.6B) and similarity validation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from mico_network.cloudru_client import CloudRuEmbeddingClient

E5_MODEL_ID = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
QWEN_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"


@dataclass
class VectorizationResult:
    contour: str
    method: str
    item_ids: list[str]
    embeddings: np.ndarray
    similarity_matrix: np.ndarray
    params: dict[str, object]
    elapsed_sec: float
    prompt_tokens: int
    cost_rub: float
    cached: bool
    distribution_stats: dict[str, float]


def validate_similarity_matrix(sim: np.ndarray, expected_n: int) -> None:
    if sim.shape != (expected_n, expected_n):
        raise ValueError(f"Expected similarity shape ({expected_n}, {expected_n}), got {sim.shape}")
    if not np.isfinite(sim).all():
        raise ValueError("Similarity matrix contains NaN or Inf values.")
    if not np.allclose(sim, sim.T, atol=1e-5):
        max_asym = float(np.max(np.abs(sim - sim.T)))
        raise ValueError(f"Similarity matrix is not symmetric (max diff={max_asym}).")
    diag = np.diag(sim)
    if not np.allclose(diag, 1.0, atol=1e-4):
        raise ValueError(f"Similarity matrix diagonal deviates from 1.0 (min={diag.min()}, max={diag.max()}).")


def compute_cosine_similarity(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = embeddings / np.clip(norms, 1e-12, None)
    sim = (normed @ normed.T).astype(np.float64)
    # Enforce exact symmetry and unit diagonal against floating-point drift
    sim = 0.5 * (sim + sim.T)
    np.fill_diagonal(sim, 1.0)
    return np.clip(sim, -1.0, 1.0)


def summarize_offdiag_distribution(sim: np.ndarray) -> dict[str, float]:
    n = sim.shape[0]
    iu = np.triu_indices(n, k=1)
    vals = sim[iu]
    return {
        "pairs_count": int(len(vals)),
        "min": float(np.min(vals)),
        "p10": float(np.percentile(vals, 10)),
        "p25": float(np.percentile(vals, 25)),
        "median": float(np.median(vals)),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "p75": float(np.percentile(vals, 75)),
        "p90": float(np.percentile(vals, 90)),
        "max": float(np.max(vals)),
    }


def vectorize_tfidf(
    texts: list[str],
    item_ids: list[str],
    contour: str,
) -> VectorizationResult:
    t0 = time.perf_counter()
    params = {
        "vectorizer": "TfidfVectorizer",
        "ngram_range": [1, 2],
        "sublinear_tf": True,
        "min_df": 1,
        "lowercase": True,
        "norm": "l2",
    }
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        lowercase=True,
        norm="l2",
    )
    matrix = vectorizer.fit_transform(texts).toarray().astype(np.float32)
    sim = compute_cosine_similarity(matrix)
    validate_similarity_matrix(sim, len(texts))
    elapsed = time.perf_counter() - t0
    params["vocab_size"] = int(matrix.shape[1])

    return VectorizationResult(
        contour=contour,
        method="tfidf",
        item_ids=item_ids,
        embeddings=matrix,
        similarity_matrix=sim,
        params=params,
        elapsed_sec=elapsed,
        prompt_tokens=0,
        cost_rub=0.0,
        cached=False,
        distribution_stats=summarize_offdiag_distribution(sim),
    )


def vectorize_e5_small(
    texts: list[str],
    item_ids: list[str],
    contour: str,
    model: SentenceTransformer | None = None,
    batch_size: int = 32,
) -> VectorizationResult:
    t0 = time.perf_counter()
    # Official multilingual-e5-small symmetric STS/clustering specification uses 'query: ' prefix.
    prefixed = [f"query: {t}" for t in texts]
    loaded_model = model or SentenceTransformer(E5_MODEL_ID, revision=E5_REVISION)
    embeddings = loaded_model.encode(
        prefixed,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    sim = compute_cosine_similarity(embeddings)
    validate_similarity_matrix(sim, len(texts))
    elapsed = time.perf_counter() - t0

    tokenizer = loaded_model.tokenizer
    token_count = int(sum(len(tokenizer.encode(t, add_special_tokens=True)) for t in prefixed))

    params = {
        "model_id": E5_MODEL_ID,
        "revision": getattr(loaded_model[0].auto_model.config, "_commit_hash", None),
        "prefix": "query: ",
        "normalize_embeddings": True,
        "dimension": int(embeddings.shape[1]),
        "batch_size": batch_size,
    }
    return VectorizationResult(
        contour=contour,
        method="e5_small",
        item_ids=item_ids,
        embeddings=embeddings,
        similarity_matrix=sim,
        params=params,
        elapsed_sec=elapsed,
        prompt_tokens=token_count,
        cost_rub=0.0,
        cached=False,
        distribution_stats=summarize_offdiag_distribution(sim),
    )


def vectorize_qwen3_cloudru(
    texts: list[str],
    item_ids: list[str],
    contour: str,
    client: CloudRuEmbeddingClient,
    batch_size: int = 32,
) -> VectorizationResult:
    # Official Qwen3-Embedding specification uses raw text without instruct prefix for documents/items
    # and applies L2 normalization.
    res = client.embed_texts(
        texts,
        model=QWEN_MODEL_ID,
        batch_size=batch_size,
        normalize=True,
        tag=f"{contour}_qwen3",
    )
    sim = compute_cosine_similarity(res.embeddings)
    validate_similarity_matrix(sim, len(texts))

    params = {
        "model_id": QWEN_MODEL_ID,
        "provider": "Cloud.ru Evolution Foundation Models",
        "prefix": None,
        "encoding_format": "float",
        "normalize_embeddings": True,
        "dimension": res.dimension,
        "batch_size": batch_size,
    }
    return VectorizationResult(
        contour=contour,
        method="qwen3_embedding",
        item_ids=item_ids,
        embeddings=res.embeddings,
        similarity_matrix=sim,
        params=params,
        elapsed_sec=res.elapsed_sec,
        prompt_tokens=res.prompt_tokens,
        cost_rub=res.cost_rub,
        cached=res.cached,
        distribution_stats=summarize_offdiag_distribution(sim),
    )


def save_vectorization_artifacts(
    result: VectorizationResult,
    embeddings_dir: Path,
    metrics_dir: Path,
) -> dict[str, object]:
    emb_dir = embeddings_dir / result.contour
    emb_dir.mkdir(parents=True, exist_ok=True)
    sim_dir = metrics_dir / "similarity"
    sim_dir.mkdir(parents=True, exist_ok=True)

    emb_path = emb_dir / f"{result.method}.npy"
    np.save(emb_path, result.embeddings)

    sim_npy_path = sim_dir / f"{result.contour}_{result.method}_similarity.npy"
    np.save(sim_npy_path, result.similarity_matrix)

    sim_df = pd.DataFrame(
        result.similarity_matrix,
        index=result.item_ids,
        columns=result.item_ids,
    )
    sim_csv_path = sim_dir / f"{result.contour}_{result.method}_similarity.csv"
    sim_df.to_csv(sim_csv_path)

    return {
        "contour": result.contour,
        "method": result.method,
        "num_items": len(result.item_ids),
        "dimension": int(result.embeddings.shape[1]),
        "elapsed_sec": round(result.elapsed_sec, 4),
        "prompt_tokens": result.prompt_tokens,
        "cost_rub": round(result.cost_rub, 8),
        "cached": result.cached,
        "params": result.params,
        "distribution": result.distribution_stats,
        "embeddings_file": str(emb_path),
        "similarity_csv": str(sim_csv_path),
    }
