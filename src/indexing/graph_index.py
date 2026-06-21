"""Graph index quan hệ văn bản (NetworkX DiGraph) từ bảng relationships."""
import pickle

import networkx as nx

from src.config import settings


def build_graph(relationships) -> nx.DiGraph:
    G = nx.DiGraph()
    for r in relationships:
        src, dst = str(r["doc_id"]), str(r["other_doc_id"])
        if src and dst:
            G.add_edge(src, dst, rel_type=r.get("relationship", ""))
    settings.graph_path.parent.mkdir(parents=True, exist_ok=True)
    with open(settings.graph_path, "wb") as f:
        pickle.dump(G, f)
    return G


def load_graph() -> nx.DiGraph:
    with open(settings.graph_path, "rb") as f:
        return pickle.load(f)
