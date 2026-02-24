from collections import defaultdict

import networkx as nx
import pandas as pd
from networkx.algorithms import isomorphism


def extract_attributes(args, instance_l, graph):
    """
    Extract target attribute values from a list of instances.
    This is used when instances are already extracted and we only need to get attributes.

    Args:
        args: Arguments containing hypothesis_pattern and target configuration
        instance_l: [{node_id in pattern: node_id in graph}]
        graph: The graph to extract attributes from

    Returns:
        list of extracted attribute values
    """

    pattern = args.hypothesis_pattern[args.condition_name]
    target_config = pattern["target"]

    attribute_l = []
    if "edge" in target_config:
        target_edge_attribute = target_config["edge"]["attribute"]
        target_edge_form = target_config["edge"]["ids"]["from"]
        target_edge_to = target_config["edge"]["ids"]["to"]
        for i in instance_l:
            attribute_l.append(
                graph.edges[(i[target_edge_form], i[target_edge_to])][
                    target_edge_attribute
                ]
            )

        return attribute_l

    elif "node" in target_config:
        target_node_id = target_config["node"]["id"]
        target_node_attr = target_config["node"]["attribute"]

        graph_node_ids = [d[target_node_id] for d in instance_l if target_node_id in d]
        attribute_l = [
            graph.nodes[node_id][target_node_attr] for node_id in graph_node_ids
        ]

        return attribute_l
    elif "node_diff" in target_config: # get two nodes' attribute values difference
        target_node_id1 = target_config["node_diff"]["nodes"][0]
        target_node_id2 = target_config["node_diff"]["nodes"][1]
        target_node_attr = target_config["node_diff"]["attribute"]

        graph_node_ids = [(d[target_node_id1], d[target_node_id2]) for d in instance_l]
        attribute_l = [
            abs(graph.nodes[node_id1][target_node_attr] - graph.nodes[node_id2][target_node_attr]) for node_id1, node_id2 in graph_node_ids
        ] 

        return attribute_l
    else:
        raise ValueError(f"Unsupported target configuration: {target_config}")


def extract_instances(args, new_graph):
    subgraph_type = args.hypothesis_pattern[args.condition_name]["type"]

    if "edge" in subgraph_type:
        instance_dict = getEdges(args, new_graph)
    elif "node" in subgraph_type:
        instance_dict = getNodes(args, new_graph)
    else:
        instance_dict = getAnySubgraph(args, new_graph)

    return instance_dict


def getNodes(args, graph):
    """
    given a graph, get the nodes according to the hypothesis

    Returns:
        list of dicts: [{node_id in pattern: node_id in graph}]
    """
    node_pattern = args.hypothesis_pattern[args.condition_name]["pattern"]["nodes"][0]
    node_id = node_pattern["id"]

    # find all nodes that match the pattern
    node_l = []
    for graph_node_id in graph.nodes():
        if checkCondition(
            graph,
            graph_node_id,
            node_pattern["label"],
            node_pattern.get("attribute", {}),
        ):
            node_l.append({node_id: graph_node_id})

    return node_l


def checkCondition(graph, input_node, node_label, node_attribute):
    """
    Check if a graph node matches the node pattern conditions.

    This is a helper function for node condition checking used in edge and path extraction.

    Args:
        graph: The graph
        input_node: Node ID in the graph to check or graph node object (dict)
        node_label: Expected node label
        node_attribute: Dictionary of expected attributes

    Returns:
        True if node matches the pattern, False otherwise
    """
    # if input_node is a dict, it is already graph.nodes[input_node]
    if isinstance(input_node, dict):
        graph_node = input_node
    else:
        graph_node = graph.nodes[input_node]

    # Check if label matches
    if graph_node["label"] != node_label:
        return False

    # Check if all attributes match
    for k, v in node_attribute.items():
        graph_val = graph_node.get(k)
        if graph_val is None:
            return False

        # For string values, check if v is contained in graph_val (vague match)
        # For other types, use exact match (==)
        if isinstance(graph_val, str):
            if v not in graph_val:
                return False
        else:
            if graph_val != v:
                return False

    return True


def getEdges(args, graph):
    """
    given a graph, get the edges according to the hypothesis

    Returns:
        list of dicts: [{from_node_id: graph_from_node_id, to_node_id: graph_to_node_id}]
    """
    node_pattern = args.hypothesis_pattern[args.condition_name]["pattern"]["nodes"]
    edge_pattern = args.hypothesis_pattern[args.condition_name]["pattern"]["edges"]
    assert len(edge_pattern) == 1, "Sorry we only support one edge pattern"
    edge_pattern = edge_pattern[0]
    from_node_id = edge_pattern["from"]
    to_node_id = edge_pattern["to"]

    # Create a dictionary for quick lookup: {node_id: node_info}
    node_dict = {node["id"]: node for node in node_pattern}

    # Extract from_node and to_node information
    from_node_info = node_dict[from_node_id]
    to_node_info = node_dict[to_node_id]
    from_node_label = from_node_info["label"]
    from_node_attribute = from_node_info["attribute"]
    to_node_label = to_node_info["label"]
    to_node_attribute = to_node_info["attribute"]

    matching_edges = []
    for u, v in graph.edges():
        if checkCondition(
            graph, u, from_node_label, from_node_attribute
        ) and checkCondition(graph, v, to_node_label, to_node_attribute):
            # u matches from_node, v matches to_node
            matching_edges.append({from_node_id: u, to_node_id: v})
        elif checkCondition(
            graph, v, from_node_label, from_node_attribute
        ) and checkCondition(graph, u, to_node_label, to_node_attribute):
            # v matches from_node, u matches to_node (reversed)
            matching_edges.append({from_node_id: v, to_node_id: u})

    return matching_edges


def find_paths(
    args, graph, path_info, current_path, current_node, depth, path_count_map
):
    if depth == len(path_info):
        str_current_path = [str(i) for i in current_path]
        key = ".".join(str_current_path)
        str_current_path.reverse()
        reverse_key = ".".join(str_current_path)
        args.total_valid += 1
        if path_count_map.get(key) is None and path_count_map.get(reverse_key) is None:
            args.total_minus_reverse += 1
            if len(set(current_path)) == len(current_path):
                path_count_map[key] = 1
        return

    current_label = path_info[depth]["type"]
    current_conditions = path_info[depth]["attribute"]

    for neighbor in graph.neighbors(current_node):
        neighbor_label = graph.nodes[neighbor]["label"]

        if neighbor_label == current_label:
            # Check conditions for the current node
            flag = True
            # for citation 3-1-1 vague match
            for k, v in current_conditions.items():
                if pd.isna(pd.isna(graph.nodes[neighbor][k])):
                    flag = False
                    break
                elif graph.nodes[neighbor][k] != v and (
                    v not in graph.nodes[neighbor][k] if isinstance(v, str) else True
                ):
                    flag = False
                    break

            if flag:
                # Recursively explore the next depth
                find_paths(
                    args,
                    graph,
                    path_info,
                    current_path + [neighbor],
                    neighbor,
                    depth + 1,
                    path_count_map,
                )


def getPaths(args, graph):
    """
    given a graph, get the paths according to the hypothesis

    Returns:
        dict: {condition_name: [list of path instances (node ID lists)]}
    """
    # TODO: implement this function
    return {}


def getAnySubgraph(args, graph):
    """
    given a graph, get any subgraph according to the hypothesis using VF2 isomorphism algorithm

    Returns:
        list of dicts: [{pattern_node_id: graph_node_id, pattern_node_id2: graph_node_id2, ...}]
    """
    pattern_structure = args.hypothesis_pattern[args.condition_name]["pattern"]
    pattern_nodes = pattern_structure["nodes"]
    pattern_edges = pattern_structure["edges"]

    # Build pattern graph from pattern_structure
    pattern_graph = nx.DiGraph() if graph.is_directed() else nx.Graph()

    # Add nodes to pattern graph with their attributes
    for node_info in pattern_nodes:
        node_id = node_info.get("id")
        if node_id is None:
            raise ValueError("Each node in pattern must have an 'id' field.")
        pattern_graph.add_node(node_id)

        # Store pattern node attributes for matching
        pattern_graph.nodes[node_id]["label"] = node_info.get("label")
        pattern_graph.nodes[node_id]["attribute"] = node_info.get("attribute", {})

    # Add edges to pattern graph
    for edge_info in pattern_edges:
        from_id = edge_info.get("from")
        to_id = edge_info.get("to")
        if from_id not in pattern_graph or to_id not in pattern_graph:
            raise ValueError(f"Edge references undefined node: {from_id} -> {to_id}")
        pattern_graph.add_edge(from_id, to_id)

    # Define node matching function
    def node_match(n1, n2):
        """
        Check if graph node n1 matches pattern node n2.

        Args:
            n1: Graph node data (contains 'label', etc.)
            n2: Pattern node data (contains 'label', 'attributes')
        """
        # n1 is graph node, n2 is pattern node
        node_label = n2["label"]
        node_attribute = n2["attribute"]
        # if n1["label"] != node_label:
        #     return False

        # for k, v in node_attribute.items():
        #     graph_val = n1.get(k)
        #     if graph_val is None:
        #         return False

        #     # For string values, check if v is contained in graph_val (vague match)
        #     # For other types, use exact match (==)
        #     if isinstance(graph_val, str):
        #         if v not in graph_val:
        #             return False
        #     else:
        #         if graph_val != v:
        #             return False

        # return True
        return checkCondition(graph, n1, node_label, node_attribute)

    def edge_match(e1, e2):
        """
        Check if graph edge e1 matches pattern edge e2.
        """
        # TODO: implement this function
        return True

    # Use VF2 matcher
    if graph.is_directed():
        matcher = isomorphism.DiGraphMatcher(
            graph, pattern_graph, node_match=node_match, edge_match=edge_match
        )
    else:
        matcher = isomorphism.GraphMatcher(
            graph, pattern_graph, node_match=node_match, edge_match=edge_match
        )

    # Find all subgraph isomorphisms
    matches = list(matcher.subgraph_isomorphisms_iter())

    # Convert matches to the desired format: {pattern_node_id: graph_node_id}
    # Note: matcher returns {graph_node_id: pattern_node_id}, so we need to reverse it
    result = []
    for match in matches:
        # match is a dict: {graph_node_id: pattern_node_id}
        # Reverse it to get {pattern_node_id: graph_node_id}
        reversed_match = {
            pattern_id: graph_id for graph_id, pattern_id in match.items()
        }
        result.append(reversed_match)

    # Remove duplicate matches for undirected graphs
    # In undirected graphs, the same subgraph can be matched multiple times
    # with different node mappings
    if not graph.is_directed():
        unique_matches = []
        seen_subgraphs = set()
        for match in result:
            # Extract the set of graph nodes (subgraph)
            graph_nodes = frozenset(match.values())
            if graph_nodes not in seen_subgraphs:
                seen_subgraphs.add(graph_nodes)
                unique_matches.append(match)
        result = unique_matches

    return result


def getSubgraphs(args, graph):
    """
    given a graph, get the subgraphs according to the hypothesis

    Args:
        args: Arguments containing hypothesis_pattern
        graph: The graph to search in

    Returns:
        dict: {condition_name: [list of subgraph instances (matching node mappings)]}
             Each instance is a dict: {graph_node_id: pattern_node_id}
    """
    total_result = defaultdict(list)

    if len(list(args.hypothesis_pattern)) != 1:
        raise Exception("Sorry we only support one condition_name")

    for condition_name, condition_dict in args.hypothesis_pattern.items():
        if "subgraph" not in condition_dict:
            raise ValueError(
                f"Subgraph hypothesis must contain 'subgraph' key in hypothesis_pattern."
            )

        subgraph_pattern = condition_dict["subgraph"]
        pattern_nodes = subgraph_pattern["nodes"]
        pattern_edges = subgraph_pattern["edges"]

        # Build pattern graph from hypothesis_pattern
        pattern_graph = nx.DiGraph() if graph.is_directed() else nx.Graph()

        # Add nodes to pattern graph with their attributes
        for node_info in pattern_nodes:
            node_id = node_info.get("id")
            if node_id is None:
                raise ValueError(
                    "Each node in subgraph pattern must have an 'id' field."
                )
            pattern_graph.add_node(node_id)

            # Store pattern node attributes for matching
            pattern_graph.nodes[node_id]["label"] = node_info.get("label")
            pattern_graph.nodes[node_id]["attribute"] = node_info.get("attribute", {})

        # Add edges to pattern graph
        for edge_info in pattern_edges:
            from_id = edge_info.get("from")
            to_id = edge_info.get("to")
            if from_id not in pattern_graph or to_id not in pattern_graph:
                raise ValueError(
                    f"Edge references undefined node: {from_id} -> {to_id}"
                )
            pattern_graph.add_edge(from_id, to_id)

        # Define node matching function
        def node_match(n1, n2):
            """
            Check if graph node n1 matches pattern node n2.

            Args:
                n1: Graph node data (contains 'label', etc.)
                n2: Pattern node data (contains 'label', 'attributes')
            """
            # n1 is graph node, n2 is pattern node
            label = n2.get("label")
            pattern_attrs = n2.get("attribute", {})

            # Check node type (label)
            if n1.get("label") != label:
                return False

            # Check node attributes
            for attr_key, attr_val in pattern_attrs.items():
                graph_val = n1.get(attr_key)
                if pd.isna(graph_val):
                    return False
                # Support vague match for string attributes (like citation dataset)
                if graph_val != attr_val and (
                    attr_val not in graph_val if isinstance(graph_val, str) else True
                ):
                    return False
            return True

        # Define edge matching function (for edge attributes if needed)
        def edge_match(e1, e2):
            """Check if graph edge e1 matches pattern edge e2."""
            # For now, we don't match edge attributes in the pattern
            # If needed, can be extended similar to node_match
            return True

        # Use VF2 matcher
        if graph.is_directed():
            matcher = isomorphism.DiGraphMatcher(
                graph, pattern_graph, node_match=node_match, edge_match=edge_match
            )
        else:
            matcher = isomorphism.GraphMatcher(
                graph, pattern_graph, node_match=node_match, edge_match=edge_match
            )

        # Find all subgraph isomorphisms
        matches = list(matcher.subgraph_isomorphisms_iter())

        # Remove duplicate matches for undirected graphs
        # In undirected graphs, the same subgraph can be matched multiple times
        # with different node mappings (e.g., {n1: A, n2: B, n3: C} and {n1: A, n2: C, n3: B})
        if not graph.is_directed():
            unique_matches = []
            seen_subgraphs = set()
            for match in matches:
                # match is a dict: {graph_node_id: pattern_node_id}
                # Extract the set of graph nodes (subgraph)
                graph_nodes = frozenset(match.keys())
                if graph_nodes not in seen_subgraphs:
                    seen_subgraphs.add(graph_nodes)
                    unique_matches.append(match)

        total_result[condition_name].append(unique_matches)

    return total_result
