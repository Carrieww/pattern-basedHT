import os
import pickle

import networkx as nx

from config import ROOT_DIR


def paradise_prep(args):
    """
    Load the Paradise Papers graph prepared by dataprep/export_paradise.py.
    """
    graph_pickle_path = os.path.join(ROOT_DIR, "datasets", "paradise", "graph.pickle")
    if not os.path.isfile(graph_pickle_path):
        msg = (
            f"Paradise graph pickle not found at {graph_pickle_path}. "
            "Run `python dataprep/export_paradise.py --password <neo4j_password>` first."
        )
        print(msg)
        if getattr(args, "logger", None):
            args.logger.error(msg)
        raise FileNotFoundError(msg)

    print("Loading Paradise Papers dataset.")
    if getattr(args, "logger", None):
        args.logger.info("Loading Paradise Papers dataset.")
    with open(graph_pickle_path, "rb") as f:
        graph = pickle.load(f)

    if not isinstance(graph, nx.Graph):
        raise TypeError(
            f"Expected an undirected networkx.Graph, got {type(graph).__name__}."
        )
    return graph
