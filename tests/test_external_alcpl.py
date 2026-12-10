import hashlib
import json
from pathlib import Path

import networkx as nx
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
EXTERNAL_DIR = ROOT_DIR / "data/external/al-cpl"
PROCESSED_DIR = ROOT_DIR / "data/processed/al_cpl"


def test_external_alcpl_checksums() -> None:
    checksums_path = EXTERNAL_DIR / "checksums.sha256"
    assert checksums_path.is_file()
    lines = [line.strip() for line in checksums_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 9

    for line in lines:
        expected_hash, rel_path = line.split(maxsplit=1)
        file_path = EXTERNAL_DIR / rel_path
        assert file_path.is_file(), f"Missing external file: {rel_path}"
        actual_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Checksum mismatch for {rel_path}"


def test_processed_alcpl_integrity_and_dag() -> None:
    concepts = pd.read_csv(PROCESSED_DIR / "concepts.csv")
    prereqs = pd.read_csv(PROCESSED_DIR / "prerequisites.csv")
    stats = json.loads((PROCESSED_DIR / "stats.json").read_text(encoding="utf-8"))

    assert concepts["concept_id"].is_unique
    assert (prereqs["source_concept_id"] != prereqs["target_concept_id"]).all()
    assert not prereqs.duplicated(subset=["domain", "source_concept_id", "target_concept_id"]).any()

    valid_ids = set(concepts["concept_id"])
    assert set(prereqs["source_concept_id"]).issubset(valid_ids)
    assert set(prereqs["target_concept_id"]).issubset(valid_ids)

    for domain, dom_stats in stats["domains"].items():
        assert dom_stats["is_dag"] is True
        assert dom_stats["duplicate_pairs"] == 0
        assert dom_stats["duplicate_preqs"] == 0
        assert dom_stats["self_loops"] == 0
        assert dom_stats["bidirectional_positive_pairs"] == 0

        dom_pos = prereqs[(prereqs["domain"] == domain) & (prereqs["label"] == "positive")]
        graph = nx.DiGraph(list(zip(dom_pos["source_concept_id"], dom_pos["target_concept_id"])))
        assert nx.is_directed_acyclic_graph(graph)


def test_data_mining_splits_no_unordered_leakage() -> None:
    splits_dir = PROCESSED_DIR / "splits"
    dev_full = pd.read_csv(splits_dir / "data_mining_dev_full.csv")
    eval_full = pd.read_csv(splits_dir / "data_mining_eval_full.csv")
    dev_fast = pd.read_csv(splits_dir / "data_mining_dev_fast.csv")
    eval_fast = pd.read_csv(splits_dir / "data_mining_eval_fast.csv")

    def _unordered_pairs(df: pd.DataFrame) -> set[tuple[str, str]]:
        return {
            (u, v) if u < v else (v, u)
            for u, v in zip(df["source_concept_id"], df["target_concept_id"])
        }

    assert _unordered_pairs(dev_full).isdisjoint(_unordered_pairs(eval_full))
    assert _unordered_pairs(dev_fast).isdisjoint(_unordered_pairs(eval_fast))
    assert len(dev_full) + len(eval_full) == 826
    assert len(dev_fast) == 120
    assert len(eval_fast) == 238
