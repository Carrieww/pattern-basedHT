"""
Export the ICIJ Paradise Papers graph from Neo4j into a NetworkX pickle.

Prerequisites:
  1. Load data/icij-paradise-papers-40.dump into a local Neo4j instance.
  2. pip install neo4j networkx

Example:
  python dataprep/export_paradise.py \\
    --uri bolt://localhost:7687 \\
    --user neo4j \\
    --password <password>
"""

import argparse
import os
import pickle
import re
from datetime import datetime

import networkx as nx

from config import ROOT_DIR

LABEL_MAP = {
    "Entity": "entity",
    "Officer": "officer",
    "Intermediary": "intermediary",
    "Address": "address",
    "Other": "other",
}


def _parse_incorporation_year(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    match = re.search(r"(19|20)\d{2}", text)
    if not match:
        return None
    return int(match.group(0))


def _normalize_node_properties(label, props):
    attrs = {"label": label}
    for key, value in props.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            attrs[key] = ", ".join(str(v) for v in value if v is not None)
        else:
            attrs[key] = value
    if label == "entity":
        attrs["incorporation_year"] = _parse_incorporation_year(
            attrs.get("incorporation_date")
        )
    return attrs


def _fetch_nodes(session):
    query = """
    MATCH (n)
    RETURN id(n) AS nid, head(labels(n)) AS neo4j_label, properties(n) AS props
    """
    return list(session.run(query))


def _fetch_edges(session):
    query = """
    MATCH (a)-[r]->(b)
    RETURN id(a) AS src, id(b) AS dst, type(r) AS rel_type
    """
    return list(session.run(query))


def build_graph_from_neo4j(uri, user, password, database="neo4j"):
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise ImportError(
            "neo4j driver is required for export. Install with: pip install neo4j"
        ) from exc

    graph = nx.Graph()
    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        with driver.session(database=database) as session:
            node_records = _fetch_nodes(session)
            edge_records = _fetch_edges(session)
    finally:
        driver.close()

    for record in node_records:
        neo4j_label = record["neo4j_label"]
        label = LABEL_MAP.get(neo4j_label, neo4j_label.lower())
        nid = record["nid"]
        graph.add_node(nid, **_normalize_node_properties(label, dict(record["props"])))

    for record in edge_records:
        src = record["src"]
        dst = record["dst"]
        rel_type = record["rel_type"]
        if src not in graph.nodes or dst not in graph.nodes:
            continue
        if graph.has_edge(src, dst):
            rel_types = graph.edges[src, dst].setdefault("rel_types", [])
            if rel_type not in rel_types:
                rel_types.append(rel_type)
        else:
            graph.add_edge(src, dst, rel_types=[rel_type])

    return graph


def _add_derived_entity_features(graph):
    for node in graph.nodes():
        if graph.nodes[node].get("label") != "entity":
            continue
        officer_count = 0
        for neighbor in graph.neighbors(node):
            if graph.nodes[neighbor].get("label") != "officer":
                continue
            edge_data = graph.edges[node, neighbor]
            rel_types = edge_data.get("rel_types", [])
            if "OFFICER_OF" in rel_types:
                officer_count += 1
        graph.nodes[node]["officer_count"] = officer_count


def finalize_graph(graph):
    if not nx.is_connected(graph):
        largest_cc = max(nx.connected_components(graph), key=len)
        graph = graph.subgraph(largest_cc).copy()

    _add_derived_entity_features(graph)
    graph = nx.relabel.convert_node_labels_to_integers(
        graph, first_label=0, ordering="default"
    )
    return graph


def export_paradise_graph(
    uri,
    user,
    password,
    output_path,
    database="neo4j",
):
    print(f"Connecting to Neo4j at {uri} (database={database})")
    graph = build_graph_from_neo4j(uri, user, password, database=database)
    print(
        f"Loaded raw graph: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} edges"
    )

    graph = finalize_graph(graph)
    print(
        f"Final graph: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} edges"
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(graph, f)
    print(f"Saved graph pickle to {output_path}")
    return graph


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export ICIJ Paradise Papers from Neo4j to NetworkX pickle."
    )
    parser.add_argument("--uri", type=str, default="bolt://localhost:7687")
    parser.add_argument("--user", type=str, default="neo4j")
    parser.add_argument("--password", type=str, required=True)
    parser.add_argument("--database", type=str, default="neo4j")
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(ROOT_DIR, "datasets", "paradise", "graph.pickle"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    started = datetime.now()
    export_paradise_graph(
        uri=args.uri,
        user=args.user,
        password=args.password,
        output_path=args.output,
        database=args.database,
    )
    elapsed = (datetime.now() - started).total_seconds()
    print(f"Export completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
