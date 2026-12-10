from pathlib import Path

import networkx as nx
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
CARDS_PATH = ROOT_DIR / "data/raw/cards.csv"
TOPICS_PATH = ROOT_DIR / "data/reference/topics.csv"
SEMANTIC_PATH = ROOT_DIR / "data/reference/semantic_relations.csv"
PREREQS_PATH = ROOT_DIR / "data/reference/prerequisites.csv"


def _load_cards() -> pd.DataFrame:
    return pd.read_csv(CARDS_PATH)


def _load_topics() -> pd.DataFrame:
    return pd.read_csv(TOPICS_PATH)


def _load_semantic() -> pd.DataFrame:
    return pd.read_csv(SEMANTIC_PATH)


def _load_prereqs() -> pd.DataFrame:
    return pd.read_csv(PREREQS_PATH)


def test_cards_completeness_and_uniqueness() -> None:
    cards = _load_cards()
    expected_columns = ["card_id", "concept", "question", "answer", "topic", "difficulty"]
    assert list(cards.columns) == expected_columns
    assert len(cards) == 45

    for col in expected_columns:
        assert cards[col].notna().all(), f"Null value in column {col}"
        assert (cards[col].astype(str).str.strip() != "").all(), f"Empty value in column {col}"

    assert cards["card_id"].is_unique, "Duplicate card_id detected"
    assert cards["concept"].is_unique, "Duplicate concept detected"
    assert cards["question"].is_unique, "Duplicate question detected"
    assert set(cards["difficulty"]) == {"basic", "intermediate", "advanced"}


def test_topics_presence_and_counts() -> None:
    cards = _load_cards()
    topics = _load_topics()

    expected_topics = {"Python", "SQL", "Алгоритмы и структуры данных"}
    assert set(topics["topic"]) == expected_topics
    assert set(cards["topic"]) == expected_topics
    assert topics["topic_id"].is_unique

    topic_counts = cards["topic"].value_counts().to_dict()
    for _, row in topics.iterrows():
        assert topic_counts[row["topic"]] == int(row["expected_card_count"]) == 15


def test_semantic_relations_integrity() -> None:
    cards = _load_cards()
    sem = _load_semantic()
    card_topics = dict(zip(cards["card_id"], cards["topic"]))
    valid_ids = set(card_topics.keys())

    expected_cols = [
        "card_a",
        "card_b",
        "label",
        "relation_scope",
        "strength",
        "has_prerequisite",
        "rationale",
        "review_status",
    ]
    assert list(sem.columns) == expected_cols
    assert sem.notna().all().all()

    assert set(sem["card_a"]).issubset(valid_ids)
    assert set(sem["card_b"]).issubset(valid_ids)
    assert (sem["card_a"] != sem["card_b"]).all(), "Self-loop detected in semantic_relations.csv"
    assert (sem["card_a"] < sem["card_b"]).all(), "Pairs must be canonically ordered (card_a < card_b)"
    assert not sem.duplicated(subset=["card_a", "card_b"]).any(), "Duplicate pair in semantic_relations.csv"

    assert set(sem["label"]).issubset({"positive", "negative"})
    assert set(sem["strength"]).issubset({"strong", "moderate", "none"})
    assert set(sem["has_prerequisite"]).issubset({"yes", "no"})
    assert set(sem["review_status"]).issubset({"preliminary_agent", "verified_researcher"})

    for _, row in sem.iterrows():
        expected_scope = (
            "within_topic"
            if card_topics[row["card_a"]] == card_topics[row["card_b"]]
            else "cross_topic"
        )
        assert row["relation_scope"] == expected_scope, (
            f"Incorrect relation_scope for ({row['card_a']}, {row['card_b']})"
        )
        if row["label"] == "negative":
            assert row["strength"] == "none"
            assert row["has_prerequisite"] == "no"
        else:
            assert row["strength"] in {"strong", "moderate"}

    # Ensure there are positive semantic links without prerequisite
    sem_without_prereq = sem[(sem["label"] == "positive") & (sem["has_prerequisite"] == "no")]
    assert len(sem_without_prereq) >= 3


def test_prerequisites_integrity_and_dag() -> None:
    cards = _load_cards()
    prereqs = _load_prereqs()
    card_topics = dict(zip(cards["card_id"], cards["topic"]))
    valid_ids = set(card_topics.keys())

    expected_cols = [
        "source_card_id",
        "target_card_id",
        "label",
        "dependency_type",
        "relation_scope",
        "semantic_similarity_expected",
        "rationale",
        "review_status",
    ]
    assert list(prereqs.columns) == expected_cols
    assert prereqs.notna().all().all()

    assert set(prereqs["source_card_id"]).issubset(valid_ids)
    assert set(prereqs["target_card_id"]).issubset(valid_ids)
    assert (prereqs["source_card_id"] != prereqs["target_card_id"]).all(), "Self-loop in prerequisites.csv"
    assert not prereqs.duplicated(subset=["source_card_id", "target_card_id"]).any(), (
        "Duplicate directed edge in prerequisites.csv"
    )

    assert set(prereqs["label"]).issubset({"positive", "negative"})
    assert set(prereqs["dependency_type"]).issubset({"direct", "transitive", "none"})
    assert set(prereqs["semantic_similarity_expected"]).issubset({"high", "medium", "low"})
    assert set(prereqs["review_status"]).issubset({"preliminary_agent", "verified_researcher"})

    for _, row in prereqs.iterrows():
        expected_scope = (
            "within_topic"
            if card_topics[row["source_card_id"]] == card_topics[row["target_card_id"]]
            else "cross_topic"
        )
        assert row["relation_scope"] == expected_scope, (
            f"Incorrect relation_scope for {row['source_card_id']} -> {row['target_card_id']}"
        )
        if row["label"] == "positive":
            assert row["dependency_type"] in {"direct", "transitive"}
        else:
            assert row["dependency_type"] == "none"

    # Build strict direct prerequisite graph and combined positive graph
    direct_df = prereqs[(prereqs["label"] == "positive") & (prereqs["dependency_type"] == "direct")]
    transitive_df = prereqs[(prereqs["label"] == "positive") & (prereqs["dependency_type"] == "transitive")]
    pos_df = prereqs[prereqs["label"] == "positive"]

    direct_dag = nx.DiGraph()
    direct_dag.add_nodes_from(valid_ids)
    direct_dag.add_edges_from(zip(direct_df["source_card_id"], direct_df["target_card_id"]))

    full_pos_dag = nx.DiGraph()
    full_pos_dag.add_nodes_from(valid_ids)
    full_pos_dag.add_edges_from(zip(pos_df["source_card_id"], pos_df["target_card_id"]))

    assert nx.is_directed_acyclic_graph(direct_dag), "Direct prerequisite graph contains a cycle!"
    assert nx.is_directed_acyclic_graph(full_pos_dag), "Combined positive prerequisite graph contains a cycle!"

    # Check that no reversed pair exists among positive edges
    pos_pairs = set(zip(pos_df["source_card_id"], pos_df["target_card_id"]))
    for u, v in pos_pairs:
        assert (v, u) not in pos_pairs, f"Bidirectional prerequisite found: {u} <-> {v}"

    # Every transitive edge must correspond to a path of length >= 2 in direct_dag
    for _, row in transitive_df.iterrows():
        u, v = row["source_card_id"], row["target_card_id"]
        assert not direct_dag.has_edge(u, v), f"Edge {u} -> {v} marked both direct and transitive"
        assert nx.has_path(direct_dag, u, v), f"Transitive edge {u} -> {v} has no path in direct_dag"
        assert nx.shortest_path_length(direct_dag, u, v) >= 2

    # Ensure examples of low-similarity prerequisites exist
    low_sim_prereqs = pos_df[pos_df["semantic_similarity_expected"] == "low"]
    assert len(low_sim_prereqs) >= 3
