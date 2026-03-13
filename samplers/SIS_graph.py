import random

import numpy as np
from littleballoffur.sampler import Sampler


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

    def _degree(self, graph, node):
        """Return degree of node in graph."""
        return graph.degree(node) if hasattr(graph, "degree") else len(list(graph.neighbors(node)))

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
            deg = graph.degree(u) if hasattr(graph, "degree") else len(list(graph.neighbors(u)))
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
        degree = graph.degree(anchor_node) if hasattr(graph, "degree") else len(list(graph.neighbors(anchor_node)))
        cost = min(self.M, degree) if self.M is not None else degree
        return (1 + state + self.epsilon) / (1 + cost + self.epsilon)

    def _create_frontier_entry(self, graph, node, phi=None, matched=None):
        """Create frontier entry: node=anchor, weight, phi, matched. For seed: phi={p0: node}, matched={p0} or empty."""
        if phi is None:
            phi = {}
        if matched is None:
            matched = set()
        if not phi and not matched:
            first_id = self.pattern_node_order[0]
            if self._check_node_condition(graph, node, self.pattern_nodes_by_id[first_id]):
                phi = {first_id: node}
                matched = {first_id}
            # else: phi={}, matched={} (mismatch seed)
        # Anchor: when matched non-empty we need anchor for next target. Next target = pattern_node_order[len(matched)].
        if matched:
            p_t = self.pattern_node_order[len(matched)]
            _, anchor_node = self._choose_anchor(graph, phi, matched, p_t)
            node = anchor_node if anchor_node is not None else list(phi.values())[0]
        weight = self._frontier_weight(graph, node, matched)
        return {
            "node": node,
            "weight": weight,
            "phi": phi,
            "matched": matched,
        }

    def _create_initial_seed_set(self, graph):
        all_nodes = list(self.backend.get_nodes(graph))
        seeds = random.sample(all_nodes, min(self.number_of_seeds, len(all_nodes)))
        self.frontier = []
        for node in seeds:
            entry = self._create_frontier_entry(graph, node)
            self.frontier.append(entry)
            for v in entry["phi"].values():
                self._nodes.add(v)
            if not entry["phi"]:
                self._nodes.add(entry["node"])
        n_matched = sum(1 for e in self.frontier if e["matched"])
        self._log(
            f"SIS: initial frontier size={len(self.frontier)}, "
            f"seeds with match={n_matched}, target nodes={self.number_of_nodes}"
        )

    def sample(self, graph):
        self._nodes = set()
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        self._create_initial_seed_set(graph)
        all_nodes = list(self.backend.get_nodes(graph))
        k = len(self.pattern_node_order)
        # all_patterns = []

        while len(self._nodes) < self.number_of_nodes and len(self.frontier) > 0:
            idx, _ = self._choose_frontier()
            current = self.frontier[idx]
            anchor_node = current["node"]
            phi = current["phi"]
            matched = current["matched"]

            if len(matched) == k:
                # Reseed from completed pattern; MH correction (MHRW-style), resample on reject
                deg_u = self._degree(graph, anchor_node)
                while True:
                    new_node = random.choice(all_nodes)
                    deg_v = self._degree(graph, new_node)
                    deg_v = max(deg_v, 1)
                    if random.random() < min(1.0, deg_u / deg_v):
                        break
                self.frontier[idx] = self._create_frontier_entry(graph, new_node)
                self._nodes.add(new_node)
                continue

            neighbors = list(set(graph.neighbors(anchor_node)))
            if not neighbors:
                # Reseed when no neighbors; MH correction (MHRW-style), resample on reject
                deg_u = self._degree(graph, anchor_node)
                while True:
                    new_node = random.choice(all_nodes)
                    deg_v = self._degree(graph, new_node)
                    deg_v = max(deg_v, 1)
                    if random.random() < min(1.0, deg_u / deg_v):
                        break
                self.frontier[idx] = self._create_frontier_entry(graph, new_node)
                self._nodes.add(new_node)
                continue

            neighbors = random.sample(neighbors, min(self.M, len(neighbors))) if self.M is not None else neighbors
            p_t = self.pattern_node_order[len(matched)]

            feasible = [v for v in neighbors if self._is_feasible_extension(graph, phi, p_t, v)]

            if feasible:
                # Propose extension: v ~ uniform over feasible C
                new_node = random.choice(feasible)
                # # MH correction (MHRW-style): accept with prob min(1, deg(u)/deg(v))
                # deg_u = graph.degree(anchor_node) if hasattr(graph, "degree") else len(list(graph.neighbors(anchor_node)))
                # deg_v = graph.degree(new_node) if hasattr(graph, "degree") else len(list(graph.neighbors(new_node)))
                # ratio = min(1.0, deg_u / (deg_v or 1))
                # if random.random() >= ratio:
                #     # Reject: stay at current state, do not extend
                #     continue
                self._nodes.add(new_node)
                new_phi = {**phi, p_t: new_node}
                new_matched = matched | {p_t}
            else:
                # No feasible extension; reseed with MH correction (MHRW-style), resample on reject
                deg_u = self._degree(graph, anchor_node)
                while True:
                    new_seed = random.choice(all_nodes)
                    deg_v = self._degree(graph, new_seed)
                    deg_v = max(deg_v, 1)
                    if random.random() < min(1.0, deg_u / deg_v):
                        break
                self.frontier[idx] = self._create_frontier_entry(graph, new_seed)
                for v in self.frontier[idx]["phi"].values():
                    self._nodes.add(v)
                if not self.frontier[idx]["phi"]:
                    self._nodes.add(self.frontier[idx]["node"])
                continue

            if len(new_matched) == k:
                # Reseed after completing pattern; MH correction (MHRW-style), resample on reject
                deg_u = self._degree(graph, anchor_node)
                while True:
                    new_seed = random.choice(all_nodes)
                    deg_v = self._degree(graph, new_seed)
                    deg_v = max(deg_v, 1)
                    if random.random() < min(1.0, deg_u / deg_v):
                        break
                self.frontier[idx] = self._create_frontier_entry(graph, new_seed)
                self._nodes.add(new_seed)
            else:
                p_next = self.pattern_node_order[len(new_matched)]
                _, new_anchor = self._choose_anchor(graph, new_phi, new_matched, p_next)
                if new_anchor is None:
                    self._log("SIS: no anchor found for next target, using first mapped node", level="warning")
                    new_anchor = list(new_phi.values())[0]
                self.frontier[idx] = {
                    "node": new_anchor,
                    "weight": self._frontier_weight(graph, new_anchor, new_matched),
                    "phi": new_phi,
                    "matched": new_matched,
                }

        # self._log(
        #     f"SIS: done. patterns found={len(all_patterns)}, |_nodes|={len(self._nodes)}"
        # )
        new_graph = self.backend.get_subgraph(graph, self._nodes)
        return new_graph
