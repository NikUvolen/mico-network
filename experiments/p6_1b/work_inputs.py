"""Adapter for the P6 strategy interface without replacing frozen P6 paths."""

import networkx as nx

from experiments.p6_1b.collect import OUT, ROOT, inputs, p5


def load_work_graphs(manifest=OUT / "p6_1c_inputs.json"):
    spec = p5.read_json(manifest)
    names = inputs()[0]
    frozen = p5.read_json(p5.OUTPUT / "p6_inputs.json")
    for key in ("concepts", "reference_dag", "semantic_graph"):
        if spec[key] != frozen[key]:
            raise ValueError(f"Changed P6 input {key}")
    for path, digest in spec["sha256"].items():
        if p5.digest(ROOT / path) != digest:
            raise ValueError(f"Hash mismatch for {path}")
    graphs = []
    for key in ("predicted_dag", "strict_dag"):
        path = ROOT / spec[key]
        if spec[key] not in spec["sha256"]:
            raise ValueError(f"Hash mismatch for {key}")
        graph = nx.read_gexf(path)
        if (not nx.is_directed_acyclic_graph(graph) or graph.is_multigraph()
                or set(graph) != set(names) or nx.get_node_attributes(graph, "label") != names
                or any(d.get("strength") not in {"required", "helpful"} for _, _, d in graph.edges(data=True))):
            raise ValueError(key)
        graphs.append(graph)
    full, strict = graphs
    required = {(u, v) for u, v, s in full.edges(data="strength") if s == "required"}
    if set(strict.edges) != required or any(d != "required" for *_, d in strict.edges(data="strength")):
        raise ValueError("Strict graph does not match required edges")

    def bare(g):
        result = nx.DiGraph()
        result.add_nodes_from(sorted(names))
        result.add_edges_from(sorted(g.edges))
        return result

    return bare(full), bare(strict)
