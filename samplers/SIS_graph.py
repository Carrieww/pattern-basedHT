import random

import numpy as np
from littleballoffur.sampler import Sampler


def _build_neighbor_cache(graph, nodes):
    return {node: list(graph.neighbors(node)) for node in nodes}


class SIS(Sampler):
    """
    Sequential importance sampler that expands partial matches of a hypothesis pattern.

    Args:
        condition (dict): Hypothesis pattern containing "nodes" (ordered) and "edges".
        number_of_seeds (int): Number of seed nodes. Default is 100.
        number_of_nodes (int): Number of nodes to sample. Default is 100.
        seed (int): Random seed. Default is 42.
        M (int): Max neighbors to consider per step. Default is 30/100.
        logger: Optional logger (e.g. args.logger). If set, SIS will log progress.
    """

    def _log(self, msg: str, level: str = "info"):
        """Log message only if logger is set."""
        if self.logger is None:
            return
        if level == "info":
            self.logger.info(msg)
        elif level == "debug":
            if hasattr(self.logger, "debug"):
                self.logger.debug(msg)
        elif level == "warning":
            if hasattr(self.logger, "warning"):
                self.logger.warning(msg)
            else:
                self.logger.info(msg)

    def __init__(
        self,
        condition: list,
        number_of_seeds: int = 100,
        number_of_nodes: int = 100,
        seed: int = 42,
        M: int = 100,
        logger=None,
    ):
        self.number_of_seeds = number_of_seeds
        self.number_of_nodes = number_of_nodes
        self.seed = seed
        self.M = M
        self.epsilon = 0.1
        self.logger = logger
        self._set_seed()
        self.pattern = condition
        self.pattern_nodes = condition["nodes"]
        self.pattern_edges = condition.get("edges", [])
        self.pattern_node_order = [node["id"] for node in self.pattern_nodes]
        self.pattern_nodes_by_id = {node["id"]: node for node in self.pattern_nodes}
        self.pattern_edge_by_pair = {}
        self._pattern_neighbors = {}  # pattern_node_id -> set of adjacent pattern node ids
        for edge in self.pattern_edges:
            a, b = edge["from"], edge["to"]
            self.pattern_edge_by_pair[(a, b)] = edge
            self.pattern_edge_by_pair[(b, a)] = edge
            self._pattern_neighbors.setdefault(a, set()).add(b)
            self._pattern_neighbors.setdefault(b, set()).add(a)

    # def _degree(self, graph, node):
    #     """Return degree of node in graph."""
    #     return graph.degree(node) if hasattr(graph, "degree") else len(list(graph.neighbors(node)))

    def _check_node_condition(self, graph, node, pattern_node):
        node_label = pattern_node.get("label")
        node_attrs = pattern_node.get("attribute", {})
        if node_label is not None and graph.nodes[node].get("label") != node_label:
            return False
        for attr, value in node_attrs.items():
            if attr not in graph.nodes[node]:
                return False
            graph_val = graph.nodes[node][attr]
            if isinstance(graph_val, str):
                if value not in graph_val:
                    return False
            else:
                if graph_val != value:
                    return False
        return True

    def _check_edge_condition(self, graph, u, v, from_id, to_id):
        edge_pattern = self.pattern_edge_by_pair.get((from_id, to_id))
        if edge_pattern is None:
            return True
        edge_attrs = edge_pattern.get("attribute", {})
        if not graph.has_edge(u, v):
            return False
        graph_edge = graph.edges[u, v]
        for attr, value in edge_attrs.items():
            if attr not in graph_edge:
                return False
            if graph_edge[attr] != value:
                return False
        return True

    def _is_feasible_extension(self, graph, phi, p_t, v):
        """
        Multi-constraint feasibility: can we extend phi by mapping pattern node p_t to graph node v?
        1. v satisfies node predicate for p_t
        2. v not in phi.values() (injective)
        3. For all b in A_t (matched pattern neighbors of p_t): edge(phi[b], v) satisfies pattern edge
        """
        pattern_node_p_t = self.pattern_nodes_by_id[p_t]
        if not self._check_node_condition(graph, v, pattern_node_p_t):
            return False
        if v in phi.values(): 
            return False
        A_t = self._pattern_neighbors.get(p_t, set()) & set(phi.keys())
        for b in A_t:
            if not self._check_edge_condition(graph, phi[b], v, b, p_t):
                return False
        return True

    def _choose_next_pattern_node(self, matched):
        """
        Dynamically pick the next pattern node to expand.

        Prefer unmatched nodes with at least one already-matched pattern neighbor
        (connected-expansion). Falls back to any unmatched node for disconnected patterns.
        Returns None if all pattern nodes are matched.
        """
        unmatched = [p for p in self.pattern_nodes_by_id if p not in matched]
        if not unmatched:
            return None
        connected = [p for p in unmatched if self._pattern_neighbors.get(p, set()) & matched]
        if connected:
            return random.choice(connected)
        return random.choice(unmatched)

    def _choose_anchor(self, graph, phi, matched, p_t):
        """
        Choose anchor from matched: must have edge to p_t in pattern.
        If multiple, sort by degree of graph node (ascending), pick lowest; tie-break random.
        Returns (anchor_pattern_id, anchor_graph_node) or (None, None) if no candidate.
        """
        candidates = self._pattern_neighbors.get(p_t, set()) & matched
        if not candidates:
            return None, None
        # degree = graph.degree if hasattr(graph, "degree") else lambda u: len(list(graph.neighbors(u)))
        # with_degree = [(b, degree(phi[b])) for b in candidates]
        # Only get neighbor count for candidate graph nodes (phi[b]), not all nodes
        with_degree = []
        for b in candidates:
            u = phi[b]
            deg = self.degree_dict[u] # graph.degree(u) if hasattr(graph, "degree") else len(list(graph.neighbors(u)))
            with_degree.append((b, deg))
        min_deg = min(d for _, d in with_degree)
        tied = [b for b, d in with_degree if d == min_deg]
        anchor_id = random.choice(tied)
        return anchor_id, phi[anchor_id]

    def _choose_frontier(self):
        weights = np.array([f["weight"] for f in self.frontier], dtype=float)
        weight_sum = np.sum(weights)
        if weight_sum <= 0:
            weights = np.ones_like(weights) / len(weights)
        else:
            weights = weights / weight_sum
        idx = np.random.choice(len(self.frontier), 1, replace=False, p=weights)[0]
        return idx, weights[idx]

    def _frontier_weight(self, graph, anchor_node, matched):
        """Weight = (1 + state) / (1 + cost), state = len(matched)-1 or -1, cost = min(M, degree(anchor))."""
        state = len(matched) - 1 if matched else -1
        degree = self.degree_dict[anchor_node] # graph.degree(anchor_node) if hasattr(graph, "degree") else len(list(graph.neighbors(anchor_node)))
        cost = min(self.M, degree) if self.M is not None else degree
        return (1 + state + self.epsilon) / (1 + cost + self.epsilon)

    def _create_frontier_entry(self, graph, node, phi=None, matched=None):
        """
        Create a fresh frontier entry for a seed or reseed graph node.

        Checks the seed against every pattern node and randomly picks one that matches.
        """
        if phi is None:
            phi = {}
        if matched is None:
            matched = set()
        if not phi and not matched:
            matching_patterns = [
                pid for pid, pnode in self.pattern_nodes_by_id.items()
                if self._check_node_condition(graph, node, pnode)
            ]
            if matching_patterns:
                chosen_p = random.choice(matching_patterns)
                phi = {chosen_p: node}
                matched = {chosen_p}
        weight = self._frontier_weight(graph, node, matched)
        return {"node": node, "weight": weight, "phi": phi, "matched": matched}

    def _record_node(self, v):
        if v not in self._nodes:
            self._nodes.add(v)

    def _create_initial_seed_set(self, graph):
        all_nodes = list(self.backend.get_nodes(graph))
        seeds = random.sample(all_nodes, min(self.number_of_seeds, len(all_nodes)))
        self.frontier = []
        for node in seeds:
            entry = self._create_frontier_entry(graph, node)
            self.frontier.append(entry)
            for v in entry["phi"].values():
                self._record_node(v)
            if not entry["phi"]:
                self._record_node(entry["node"])
        n_matched = sum(1 for e in self.frontier if e["matched"])
        self._log(
            f"SIS: initial frontier size={len(self.frontier)}, "
            f"seeds with match={n_matched}, target nodes={self.number_of_nodes}"
        )

    def _do_reseed(self, idx, graph, all_nodes):
        new_seed = random.choice(all_nodes)
        self.frontier[idx] = self._create_frontier_entry(graph, new_seed)
        for v in self.frontier[idx]["phi"].values():
            self._record_node(v)
        if not self.frontier[idx]["phi"]:
            self._record_node(self.frontier[idx]["node"])

    def sample(self, graph):
        self._nodes = set()
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        all_nodes = list(self.backend.get_nodes(graph))
        self.neighbor_dict = _build_neighbor_cache(graph, all_nodes)
        self.degree_dict = dict(graph.degree())
        self._create_initial_seed_set(graph)
        k = len(self.pattern_node_order)

        while len(self._nodes) < self.number_of_nodes and len(self.frontier) > 0:
            idx, _ = self._choose_frontier()
            current = self.frontier[idx]
            phi = current["phi"]
            matched = current["matched"]

            if len(matched) == k or not matched:
                self._do_reseed(idx, graph, all_nodes)
            else:
                p_t = self._choose_next_pattern_node(matched)
                if p_t is None:
                    self._log("WARNING: no next pattern node found, reseeding")
                    self._do_reseed(idx, graph, all_nodes)
                else:
                    anchor_id, anchor_node = self._choose_anchor(graph, phi, matched, p_t)
                    if anchor_node is None:
                        self._log("WARNING: no acnhor node found, randomly choosing from matched nodes")
                        anchor_id = random.choice(list(matched))
                        anchor_node = phi[anchor_id]

                    raw_neighbors = self.neighbor_dict.get(anchor_node, [])
                    neighbors = (
                        random.sample(raw_neighbors, min(self.M, len(raw_neighbors)))
                        if self.M is not None
                        else raw_neighbors
                    )

                    feasible = [v for v in neighbors if self._is_feasible_extension(graph, phi, p_t, v)]

                    if feasible:
                        new_node = random.choice(feasible)
                        self._record_node(anchor_node)
                        self._record_node(new_node)
                        new_phi = {**phi, p_t: new_node}
                        new_matched = matched | {p_t}
                        if len(new_matched) == k:
                            self._do_reseed(idx, graph, all_nodes)
                        else:
                            self.frontier[idx] = {
                                "node": new_node,
                                "weight": self._frontier_weight(graph, new_node, new_matched),
                                "phi": new_phi,
                                "matched": new_matched,
                            }
                    else:
                        self._do_reseed(idx, graph, all_nodes)

        # self._log(
        #     f"SIS: done. patterns found={len(all_patterns)}, |_nodes|={len(self._nodes)}"
        # )
        new_graph = self.backend.get_subgraph(graph, self._nodes)
        return new_graph
