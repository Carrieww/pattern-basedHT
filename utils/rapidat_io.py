"""
Export graph to RapidMatch / RapidsAtHKUST format for subgraph enumeration.

Format (vertex-labeled):
  t <N> <M>
  v <VertexID> <LabelId> <Degree>
  ...
  e <VertexID1> <VertexID2>

Vertex ID must be in [0, N-1]. LabelId encodes both node type (label) and
selected attributes so that patterns (e.g. venue_type='C', doc_type='Conference')
can be expressed as a single label in the query graph.
"""

import os

import networkx as nx

from config import ROOT_DIR


def _attr_signature(attrs):
    """Canonical tuple for (label, attribute) so we can deduplicate."""
    if not attrs:
        return ()
    # Keep original value types for matching (e.g., int 1 should stay int),
    # only normalize whitespace for string values.
    normalized = []
    for k, v in attrs.items():
        if isinstance(v, str):
            normalized.append((k, v.strip()))
        else:
            normalized.append((k, v))
    return tuple(sorted(normalized))


def _key_for_label_attrs(label, attr_tuple):
    """Build a single key string for (label, attr_tuple)."""
    if not attr_tuple:
        return label
    # Key is only used as an internal class name, so stringify here.
    return label + "_" + "_".join(f"{k}_{str(v)}" for k, v in attr_tuple)


def get_label_keys_from_pattern(pattern, graph):
    """
    Build label keys from hypothesis pattern and graph labels.

    - Iterate over all node labels that appear in the graph (pattern may not cover all).
    - For each label L: look at pattern nodes with label L. Each distinct (L, attribute) in the
      pattern is one class; add L_others for graph nodes that don't match any. If no pattern
      node has L, or only L with no attribute, use a single key L.
    - Returns (label_keys, key_to_attrs). key_to_attrs[key] = required attr dict for matching.
    """
    pattern_def = pattern.get("pattern") or pattern
    pattern_nodes = pattern_def.get("nodes", [])

    all_labels = sorted(set(graph.nodes[i].get("label") for i in graph.nodes()))
    label_keys = []
    key_to_attrs = {}

    for L in all_labels:
        nodes_with_L = [n for n in pattern_nodes if n.get("label") == L]
        if not nodes_with_L:
            label_keys.append(L)
            key_to_attrs[L] = {}
            continue

        distinct_attrs = set(_attr_signature(n.get("attribute") or {}) for n in nodes_with_L)
        has_empty = () in distinct_attrs
        if has_empty and len(distinct_attrs) == 1:
            label_keys.append(L)
            key_to_attrs[L] = {}
            continue

        if has_empty:
            label_keys.append(L)
            key_to_attrs[L] = {}
        for attr_tuple in sorted(distinct_attrs):
            if not attr_tuple:
                continue
            key = _key_for_label_attrs(L, attr_tuple)
            label_keys.append(key)
            key_to_attrs[key] = dict(attr_tuple)
        label_keys.append(L + "_others")
        key_to_attrs[L + "_others"] = {}

    return label_keys, key_to_attrs


def build_label_to_id(label_keys):
    """Build {key: id} from ordered label keys."""
    return {k: i for i, k in enumerate(label_keys)}


def _node_matches_attrs(node_data, required_attrs):
    """True if node_data satisfies required_attrs (substring match for strings)."""
    for k, v in required_attrs.items():
        val = node_data.get(k)
        if val is None:
            return False
        if isinstance(val, str):
            if str(v) not in val:
                return False
        else:
            if val != v:
                return False
    return True


def _compute_key(node_data, label_to_id, key_to_attrs):
    """
    Map node_data to one of the keys in label_to_id for the same label.
    Uses key_to_attrs for matching (substring); _others last.
    """
    label = node_data.get("label")
    if not label:
        return next(iter(label_to_id), "paper_others")
    candidate_keys = [k for k in label_to_id if k == label or k.startswith(label + "_")]
    others_key = label + "_others"
    for k in candidate_keys:
        if k == others_key:
            continue
        if _node_matches_attrs(node_data, key_to_attrs.get(k, {})):
            return k
    if others_key in label_to_id:
        return others_key
    if label in label_to_id:
        return label
    return next(iter(label_to_id), label)


def get_rapidat_label_id(node_data, label_to_id, key_to_attrs):
    """Map graph node data to LabelId using pattern-derived label_to_id and key_to_attrs."""
    key = _compute_key(node_data, label_to_id, key_to_attrs)
    return label_to_id.get(key, 0)


def relabel_graph_to_rapidat_order(graph):
    """
    Relabel graph nodes to 0..N-1 in sorted order of current node ids.
    Returns a new graph so that node indices match the RapidMatch output file
    and ground truth instance_list can use the same indices.
    """
    nodes = sorted(graph.nodes())
    mapping = {old: i for i, old in enumerate(nodes)}
    return nx.relabel_nodes(graph, mapping, copy=True)


def _pattern_node_to_label_id(pattern_node, label_to_id, key_to_attrs):
    """Convert pattern node dict to LabelId using the same label_to_id/key_to_attrs as the data graph."""
    node_data = {"label": pattern_node.get("label"), **pattern_node.get("attribute", {})}
    return get_rapidat_label_id(node_data, label_to_id, key_to_attrs)


def _save_pattern_for_rapidat(args, out_dir, label_to_id, key_to_attrs):
    """
    Save the hypothesis pattern as a RapidMatch query graph in the same format.
    Pattern nodes are numbered from 0, using the same LabelId mapping as the data graph.
    """
    pattern = args.hypothesis_pattern.get(args.condition_name, {})
    pattern_def = pattern.get("pattern") or pattern.get("subgraph")
    if not pattern_def:
        return
    nodes = pattern_def.get("nodes", [])
    edges = pattern_def.get("edges", [])
    if not nodes:
        return

    # Map pattern node id (e.g. 'n1') -> 0-based vertex id; order by list index so 0, 1, 2, ...
    pid_to_vid = {node["id"]: i for i, node in enumerate(nodes)}
    n, m = len(nodes), len(edges)

    # Degrees: count edges per vertex (undirected: each edge counts for both endpoints)
    degree = [0] * n
    edge_list = []
    for e in edges:
        u = pid_to_vid.get(e["from"])
        v = pid_to_vid.get(e["to"])
        if u is None or v is None:
            continue
        degree[u] += 1
        degree[v] += 1
        edge_list.append((u, v))

    out_path = os.path.join(out_dir, f"{args.condition_name}_query.graph")
    with open(out_path, "w") as f:
        f.write(f"t {n} {len(edge_list)}\n")
        for i, node in enumerate(nodes):
            label_id = _pattern_node_to_label_id(node, label_to_id, key_to_attrs)
            f.write(f"v {i} {label_id} {degree[i]}\n")
        for u, v in edge_list:
            f.write(f"e {u} {v}\n")

    if getattr(args, "logger", None):
        args.logger.info(f"RapidMatch-format pattern saved to {out_path} (N={n}, M={len(edge_list)})")
    print(f"RapidMatch-format pattern saved to {out_path} (N={n}, M={len(edge_list)})")

    return out_path


def save_graph_for_rapidat(graph, args):
    """
    Save the graph and the hypothesis pattern in RapidMatch vertex-labeled format under args.output_folder.

    Format:
      t N M
      v VertexID LabelId Degree
      e VertexID1 VertexID2

    Vertex IDs are written in [0, N-1]. LabelId is computed from node label + attributes
    (venue_type, fos_name, doc_type) per get_rapidat_label_id. Pattern uses the same LabelId mapping
    and pattern nodes are numbered from 0.

    Outputs:
      - {ROOT_DIR}/{args.output_folder}/{args.dataset}_{args.condition_name}_data.graph
      - {ROOT_DIR}/{args.output_folder}/{args.condition_name}_query.graph
    """
    out_dir = os.path.join(ROOT_DIR, args.output_folder)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.dataset}_{args.condition_name}_data.graph")

    # Label keys from pattern + all graph labels (each distinct (label, attr) in pattern = one class, + label_others)
    pattern = args.hypothesis_pattern.get(args.condition_name, {})
    label_keys, key_to_attrs = get_label_keys_from_pattern(pattern, graph)
    print("label_keys:", label_keys)
    label_to_id = build_label_to_id(label_keys)

    n = graph.number_of_nodes()
    m = graph.number_of_edges()

    # Caller must pass graph already relabeled to 0..n-1 (e.g. via relabel_graph_to_rapidat_order)
    with open(out_path, "w") as f:
        f.write(f"t {n} {m}\n")
        for i in range(n):
            data = graph.nodes[i]
            label_id = get_rapidat_label_id(data, label_to_id, key_to_attrs)
            deg = graph.degree(i)
            f.write(f"v {i} {label_id} {deg}\n")
        for u, v in graph.edges():
            f.write(f"e {u} {v}\n")

    if getattr(args, "logger", None):
        args.logger.info(f"RapidMatch-format graph saved to {out_path} (N={n}, M={m})")
    print(f"RapidMatch-format graph saved to {out_path} (N={n}, M={m})")

    # Save pattern as query graph (same format, nodes from 0, same LabelIds)
    query_path = _save_pattern_for_rapidat(args, out_dir, label_to_id, key_to_attrs)
    return out_path, query_path


class _NodeMap(dict):
    """dict that is also callable, like a NetworkX NodeView."""

    def __call__(self):
        return iter(self.keys())


class _EdgeMap(dict):
    """Undirected lookup: graph.edges[(u, v)] matches either endpoint order."""

    def __getitem__(self, key):
        try:
            return dict.__getitem__(self, key)
        except KeyError:
            u, v = key
            return dict.__getitem__(self, (v, u))


class MappedSubgraph:
    """Attribute view keyed by RapidMatch ids 0..n-1. Not a NetworkX graph."""

    def __init__(self, node_attrs, edge_attrs):
        self.nodes = _NodeMap(node_attrs)
        self.edges = _EdgeMap(edge_attrs)


def export_induced_rapidat(graph, nodes, induced_edges, args):
    """Write the induced subgraph on ``nodes`` without copying a NetworkX graph.

    Vertex ids are sorted original ids, matching ``relabel_graph_to_rapidat_order``.
    ``induced_edges`` may include endpoints outside ``nodes`` (a longer sample);
    those edges are dropped so a budget prefix stays exact.
    """
    order = sorted(nodes)
    n = len(order)
    index = {old: i for i, old in enumerate(order)}
    directed = graph.is_directed()
    node_attrs = {i: graph.nodes[old] for i, old in enumerate(order)}

    deg = [0] * n
    mapped_edges = []
    edge_attrs = {}
    seen = set()
    for u, v in induced_edges:
        iu = index.get(u)
        iv = index.get(v)
        if iu is None or iv is None:
            continue
        if directed:
            key = (iu, iv)
        elif iu <= iv:
            key = (iu, iv)
        else:
            key = (iv, iu)
        if key in seen:
            continue
        seen.add(key)
        mapped_edges.append(key)
        if key[0] == key[1]:
            deg[key[0]] += 2
        else:
            deg[key[0]] += 1
            deg[key[1]] += 1
        try:
            edge_attrs[key] = graph.edges[u, v]
        except (KeyError, TypeError):
            edge_attrs[key] = {}

    m = len(mapped_edges)
    mapped = MappedSubgraph(node_attrs, edge_attrs)
    pattern = args.hypothesis_pattern.get(args.condition_name, {})
    label_keys, key_to_attrs = get_label_keys_from_pattern(pattern, mapped)
    label_to_id = build_label_to_id(label_keys)

    out_dir = os.path.join(ROOT_DIR, args.output_folder)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.dataset}_{args.condition_name}_data.graph")
    with open(out_path, "w", buffering=1024 * 1024) as f:
        f.write(f"t {n} {m}\n")
        chunk = []
        for i in range(n):
            label_id = get_rapidat_label_id(node_attrs[i], label_to_id, key_to_attrs)
            chunk.append(f"v {i} {label_id} {deg[i]}\n")
            if len(chunk) >= 100000:
                f.write("".join(chunk))
                chunk.clear()
        for a, b in mapped_edges:
            chunk.append(f"e {a} {b}\n")
            if len(chunk) >= 100000:
                f.write("".join(chunk))
                chunk.clear()
        if chunk:
            f.write("".join(chunk))

    if getattr(args, "logger", None):
        args.logger.info(f"RapidMatch-format graph saved to {out_path} (N={n}, M={m})")
    query_path = _save_pattern_for_rapidat(args, out_dir, label_to_id, key_to_attrs)
    return out_path, query_path, mapped, n, m
