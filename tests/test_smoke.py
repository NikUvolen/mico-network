import importlib
from pathlib import Path

import networkx as nx


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_required_directories_exist() -> None:
    expected_dirs = [
        "data/raw",
        "data/processed",
        "data/reference",
        "src",
        "experiments",
        "tests",
        "outputs/graphs",
        "outputs/metrics",
        "outputs/figures",
        "docs/research",
        "docs/references",
    ]
    for rel_path in expected_dirs:
        assert (ROOT_DIR / rel_path).is_dir(), f"Missing directory: {rel_path}"


def test_core_libraries_importable() -> None:
    modules = [
        "networkx",
        "numpy",
        "pandas",
        "sklearn",
        "matplotlib",
        "sentence_transformers",
        "pytest",
    ]
    for name in modules:
        mod = importlib.import_module(name)
        assert mod is not None


def test_networkx_smoke_graph() -> None:
    graph = nx.DiGraph()
    graph.add_edge("c1", "c2", weight=1.0)
    graph.add_edge("c2", "c3", weight=0.8)
    assert graph.number_of_nodes() == 3
    assert graph.number_of_edges() == 2
    assert nx.is_directed_acyclic_graph(graph)
