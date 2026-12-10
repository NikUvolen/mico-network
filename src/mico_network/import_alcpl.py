"""Import untouched AL-CPL external dataset into internal processed tables and splits."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import networkx as nx
import pandas as pd

DOMAINS: tuple[str, ...] = ("data_mining", "geometry", "physics", "precalculus")
DOMAIN_PREFIX: dict[str, str] = {
    "data_mining": "AL-DM",
    "geometry": "AL-GEO",
    "physics": "AL-PHY",
    "precalculus": "AL-PRE",
}
DEFAULT_SEED = 42


def _clean_concept_name(concept_key: str) -> str:
    return concept_key.replace("_", " ").strip()


def _load_domain_raw(
    raw_dir: Path, domain: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    pairs_path = raw_dir / f"{domain}.pairs"
    preqs_path = raw_dir / f"{domain}.preqs"

    # AL-CPL format: column 2 is a prerequisite of column 1 (col2 -> col1).
    pairs_df = pd.read_csv(pairs_path, header=None, names=["target_key", "source_key"])
    preqs_df = pd.read_csv(preqs_path, header=None, names=["target_key", "source_key"])

    raw_pairs_count = len(pairs_df)
    raw_preqs_count = len(preqs_df)
    dup_pairs_count = int(pairs_df.duplicated(subset=["source_key", "target_key"]).sum())
    dup_preqs_count = int(preqs_df.duplicated(subset=["source_key", "target_key"]).sum())

    pairs_unique = pairs_df.drop_duplicates(subset=["source_key", "target_key"]).copy()
    preqs_unique = preqs_df.drop_duplicates(subset=["source_key", "target_key"]).copy()

    pair_set = set(zip(pairs_unique["source_key"], pairs_unique["target_key"]))
    preq_set = set(zip(preqs_unique["source_key"], preqs_unique["target_key"]))
    preqs_not_in_pairs = len(preq_set - pair_set)

    self_loops_pairs = int((pairs_unique["source_key"] == pairs_unique["target_key"]).sum())
    self_loops_preqs = int((preqs_unique["source_key"] == preqs_unique["target_key"]).sum())
    bidir_pos = sum(1 for u, v in preq_set if (v, u) in preq_set and u < v)

    concepts = sorted(
        set(pairs_unique["source_key"])
        | set(pairs_unique["target_key"])
        | set(preqs_unique["source_key"])
        | set(preqs_unique["target_key"])
    )

    graph = nx.DiGraph()
    graph.add_nodes_from(concepts)
    graph.add_edges_from(preq_set)

    is_dag = nx.is_directed_acyclic_graph(graph)
    if not is_dag:
        raise ValueError(f"Domain {domain} positive graph is not a DAG.")

    tr_graph = nx.transitive_reduction(graph)
    direct_edges = set(tr_graph.edges())
    transitive_edges = preq_set - direct_edges

    neg_set = pair_set - preq_set
    reversed_neg_count = sum(1 for u, v in neg_set if (v, u) in preq_set)
    indep_neg_count = len(neg_set) - reversed_neg_count

    prefix = DOMAIN_PREFIX[domain]
    key_to_id = {key: f"{prefix}-{idx:03d}" for idx, key in enumerate(concepts, start=1)}

    concept_rows = []
    for key in concepts:
        concept_rows.append(
            {
                "concept_id": key_to_id[key],
                "domain": domain,
                "concept_key": key,
                "concept_name": _clean_concept_name(key),
                "pos_in_degree": int(graph.in_degree(key)),
                "pos_out_degree": int(graph.out_degree(key)),
                "is_isolate_in_pos_dag": bool(graph.degree(key) == 0),
            }
        )

    edge_rows = []
    for src, tgt in sorted(pair_set | preq_set):
        is_pos = (src, tgt) in preq_set
        if is_pos:
            dep_type = "direct" if (src, tgt) in direct_edges else "transitive"
            neg_type = "none"
            label = "positive"
        else:
            dep_type = "none"
            neg_type = "reversed_positive" if (tgt, src) in preq_set else "independent_negative"
            label = "negative"

        edge_rows.append(
            {
                "domain": domain,
                "source_concept_id": key_to_id[src],
                "target_concept_id": key_to_id[tgt],
                "source_key": src,
                "target_key": tgt,
                "source_name": _clean_concept_name(src),
                "target_name": _clean_concept_name(tgt),
                "label": label,
                "dependency_type": dep_type,
                "negative_type": neg_type,
                "source_dataset": "al-cpl",
            }
        )

    wcc_sizes = sorted((len(c) for c in nx.weakly_connected_components(graph)), reverse=True)
    domain_stats = {
        "concepts_count": len(concepts),
        "raw_pairs_rows": raw_pairs_count,
        "unique_labeled_pairs": len(pair_set),
        "duplicate_pairs": dup_pairs_count,
        "raw_preqs_rows": raw_preqs_count,
        "unique_positive_pairs": len(preq_set),
        "duplicate_preqs": dup_preqs_count,
        "preqs_missing_in_pairs": preqs_not_in_pairs,
        "negative_pairs": len(neg_set),
        "negative_reversed_positive": reversed_neg_count,
        "negative_independent": indep_neg_count,
        "positive_ratio": round(len(preq_set) / len(pair_set), 4),
        "self_loops": self_loops_pairs + self_loops_preqs,
        "bidirectional_positive_pairs": bidir_pos,
        "is_dag": is_dag,
        "direct_reduction_edges": len(direct_edges),
        "transitive_edges": len(transitive_edges),
        "weakly_connected_components": len(wcc_sizes),
        "largest_wcc_nodes": wcc_sizes[0] if wcc_sizes else 0,
        "isolates_in_pos_dag": int(sum(1 for r in concept_rows if r["is_isolate_in_pos_dag"])),
    }

    return pd.DataFrame(concept_rows), pd.DataFrame(edge_rows), domain_stats


def _build_data_mining_splits(
    dm_edges: pd.DataFrame, seed: int = DEFAULT_SEED
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Build unordered-pair-grouped stratified dev/eval splits for data_mining."""
    rng = random.Random(seed)

    # Group by unordered concept pair so (A, B) and (B, A) stay in the same split.
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in dm_edges.to_dict(orient="records"):
        u, v = row["source_concept_id"], row["target_concept_id"]
        pair_key = (u, v) if u < v else (v, u)
        groups.setdefault(pair_key, []).append(row)

    strata: dict[str, list[tuple[str, str]]] = {
        "direct_pair": [],
        "transitive_pair": [],
        "independent_negative_pair": [],
    }
    for pair_key, rows in sorted(groups.items()):
        dep_types = {r["dependency_type"] for r in rows}
        if "direct" in dep_types:
            strata["direct_pair"].append(pair_key)
        elif "transitive" in dep_types:
            strata["transitive_pair"].append(pair_key)
        else:
            strata["independent_negative_pair"].append(pair_key)

    dev_full_keys: list[tuple[str, str]] = []
    eval_full_keys: list[tuple[str, str]] = []
    dev_fast_keys: list[tuple[str, str]] = []
    eval_fast_keys: list[tuple[str, str]] = []

    fast_dev_targets = {"direct_pair": 20, "transitive_pair": 20, "independent_negative_pair": 38}
    fast_eval_targets = {"direct_pair": 40, "transitive_pair": 40, "independent_negative_pair": 76}

    for stratum_name, keys in strata.items():
        shuffled = list(keys)
        rng.shuffle(shuffled)
        n_dev = round(len(shuffled) * 0.30)
        dev_slice = shuffled[:n_dev]
        eval_slice = shuffled[n_dev:]
        dev_full_keys.extend(dev_slice)
        eval_full_keys.extend(eval_slice)

        dev_fast_keys.extend(dev_slice[: fast_dev_targets[stratum_name]])
        eval_fast_keys.extend(eval_slice[: fast_eval_targets[stratum_name]])

    def _collect(keys: list[tuple[str, str]]) -> pd.DataFrame:
        rows = []
        for k in keys:
            rows.extend(groups[k])
        df = pd.DataFrame(rows)
        return df.sort_values(["source_concept_id", "target_concept_id"]).reset_index(drop=True)

    splits = {
        "data_mining_dev_full": _collect(dev_full_keys),
        "data_mining_eval_full": _collect(eval_full_keys),
        "data_mining_dev_fast": _collect(dev_fast_keys),
        "data_mining_eval_fast": _collect(eval_fast_keys),
    }

    split_stats = {}
    for name, df in splits.items():
        split_stats[name] = {
            "directed_pairs": len(df),
            "positive": int((df["label"] == "positive").sum()),
            "negative": int((df["label"] == "negative").sum()),
            "direct_positive": int((df["dependency_type"] == "direct").sum()),
            "transitive_positive": int((df["dependency_type"] == "transitive").sum()),
            "reversed_negative": int((df["negative_type"] == "reversed_positive").sum()),
            "independent_negative": int((df["negative_type"] == "independent_negative").sum()),
            "unique_concepts": int(
                len(set(df["source_concept_id"]) | set(df["target_concept_id"]))
            ),
        }

    return splits, split_stats


def run_import(external_dir: Path, output_dir: Path, seed: int = DEFAULT_SEED) -> dict[str, object]:
    raw_dir = external_dir / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = output_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    all_concepts: list[pd.DataFrame] = []
    all_edges: list[pd.DataFrame] = []
    stats_by_domain: dict[str, object] = {}

    for domain in DOMAINS:
        c_df, e_df, d_stats = _load_domain_raw(raw_dir, domain)
        all_concepts.append(c_df)
        all_edges.append(e_df)
        stats_by_domain[domain] = d_stats

    concepts_df = pd.concat(all_concepts, ignore_index=True)
    edges_df = pd.concat(all_edges, ignore_index=True)

    concepts_df.to_csv(output_dir / "concepts.csv", index=False)
    edges_df.to_csv(output_dir / "prerequisites.csv", index=False)

    dm_edges = edges_df[edges_df["domain"] == "data_mining"].copy()
    splits, split_stats = _build_data_mining_splits(dm_edges, seed=seed)
    for name, df in splits.items():
        df.to_csv(splits_dir / f"{name}.csv", index=False)

    summary = {
        "source_dataset": "al-cpl",
        "seed": seed,
        "domains": stats_by_domain,
        "data_mining_splits": split_stats,
    }
    (output_dir / "stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Import AL-CPL dataset into internal format.")
    parser.add_argument(
        "--external-dir",
        type=Path,
        default=Path("data/external/al-cpl"),
        help="Directory with untouched AL-CPL files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/al_cpl"),
        help="Output directory for processed tables and splits.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for splits.")
    args = parser.parse_args()
    summary = run_import(args.external_dir, args.output_dir, seed=args.seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
