"""Data loading, input text formatting, checksums, and frozen dev/eval splits."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_SEED = 42


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_input_checksums(output_path: Path | None = None) -> dict[str, str]:
    files = [
        ROOT_DIR / "data/raw/cards.csv",
        ROOT_DIR / "data/reference/topics.csv",
        ROOT_DIR / "data/reference/semantic_relations.csv",
        ROOT_DIR / "data/reference/prerequisites.csv",
        ROOT_DIR / "data/external/al-cpl/data/data_mining.pairs",
        ROOT_DIR / "data/external/al-cpl/data/data_mining.preqs",
        ROOT_DIR / "data/processed/al_cpl/concepts.csv",
        ROOT_DIR / "data/processed/al_cpl/prerequisites.csv",
    ]
    checksums = {
        str(p.relative_to(ROOT_DIR)): sha256_file(p)
        for p in files
        if p.is_file()
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(checksums, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return checksums


def load_mico_cards() -> pd.DataFrame:
    return pd.read_csv(ROOT_DIR / "data/raw/cards.csv")


def build_mico_card_texts(cards_df: pd.DataFrame) -> list[str]:
    """Format unified MICO card text using only concept, question, and answer.

    Metadata fields (topic, difficulty, card_id) are strictly excluded.
    """
    texts: list[str] = []
    for _, row in cards_df.iterrows():
        concept = str(row["concept"]).strip()
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()
        texts.append(f"{concept}. {question} {answer}")
    return texts


def load_mico_semantic_relations() -> pd.DataFrame:
    return pd.read_csv(ROOT_DIR / "data/reference/semantic_relations.csv")


def load_mico_prerequisites() -> pd.DataFrame:
    return pd.read_csv(ROOT_DIR / "data/reference/prerequisites.csv")


def load_alcpl_data_mining() -> tuple[pd.DataFrame, pd.DataFrame]:
    concepts = pd.read_csv(ROOT_DIR / "data/processed/al_cpl/concepts.csv")
    prereqs = pd.read_csv(ROOT_DIR / "data/processed/al_cpl/prerequisites.csv")
    dm_concepts = concepts[concepts["domain"] == "data_mining"].reset_index(drop=True)
    dm_prereqs = prereqs[prereqs["domain"] == "data_mining"].reset_index(drop=True)
    return dm_concepts, dm_prereqs


def create_frozen_mico_semantic_splits(
    seed: int = DEFAULT_SEED,
    dev_ratio: float = 0.40,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create and freeze stratified dev/eval splits for MICO semantic relations."""
    splits_dir = ROOT_DIR / "data/processed/mico/splits"
    dev_path = splits_dir / "semantic_dev.csv"
    eval_path = splits_dir / "semantic_eval.csv"

    if dev_path.is_file() and eval_path.is_file() and not overwrite:
        return pd.read_csv(dev_path), pd.read_csv(eval_path)

    sem = load_mico_semantic_relations()
    rng = random.Random(seed)

    dev_indices: list[int] = []
    eval_indices: list[int] = []

    for (_, _), group in sem.groupby(["label", "relation_scope"], sort=True):
        idxs = list(group.index)
        rng.shuffle(idxs)
        n_dev = max(1, round(len(idxs) * dev_ratio))
        dev_indices.extend(idxs[:n_dev])
        eval_indices.extend(idxs[n_dev:])

    dev_df = sem.loc[sorted(dev_indices)].reset_index(drop=True)
    eval_df = sem.loc[sorted(eval_indices)].reset_index(drop=True)

    splits_dir.mkdir(parents=True, exist_ok=True)
    dev_df.to_csv(dev_path, index=False)
    eval_df.to_csv(eval_path, index=False)
    return dev_df, eval_df
