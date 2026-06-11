import random

import numpy as np
from littleballoffur.sampler import Sampler
from littleballoffur import (
    RandomWalkWithRestartSampler,
    SnowBallSampler,
    MetropolisHastingsRandomWalkSampler,
    RandomNodeSampler,
    RandomEdgeSampler,
)


def _build_neighbor_cache(graph, nodes):
    return {node: list(graph.neighbors(node)) for node in nodes}


def _append_unique_node(sequence, seen, node):
    if node not in seen:
        sequence.append(node)
        seen.add(node)


class SIS(Sampler):
    """
    Sequential importance sampler that expands partial matches of a hypothesis pattern
    using a dynamic expansion order, with incremental checkpoint support.

    The first matched node is any graph node satisfying any pattern node's constraints.
    At each expansion step the next pattern node p_t is chosen randomly from the set of
    unmatched pattern nodes that already have at least one neighbor in the current partial
    match, keeping the expansion connected. The anchor (whose graph-neighbors are searched)
    is then chosen from the already-matched graph nodes that map to pattern-neighbors of p_t.

    Args:
        condition (dict): Hypothesis pattern containing "nodes" and "edges".
        number_of_seeds (int): Number of seed nodes. Default is 100.
        number_of_nodes (int): Number of nodes to sample. Default is 100.
        seed (int): Random seed. Default is 42.
        M (int): Max neighbors to consider per step. Default is 100.
        logger: Optional logger. If set, SIS will log progress.
    """

    def _log(self, msg: str, level: str = "info"):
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
        frontier_top_k: int = 64,
        reseed_probability: float = 0.5,
        feasible_scan_cap: int = 32,
        logger=None,
    ):
        self.number_of_seeds = number_of_seeds
        self.number_of_nodes = number_of_nodes
        self.seed = seed
        self.M = M
        self.frontier_top_k = max(1, int(frontier_top_k)) if frontier_top_k is not None else None
        self.reseed_probability = float(np.clip(reseed_probability, 0.0, 1.0))
        self.feasible_scan_cap = max(1, int(feasible_scan_cap)) if feasible_scan_cap is not None else None
        self.epsilon = 0.1
        self.diversity_lambda = 0.5
        self.logger = logger
        self._set_seed()
        self.pattern = condition
        self.pattern_nodes = condition["nodes"]
        self.pattern_edges = condition.get("edges", [])
        self.pattern_node_order = [node["id"] for node in self.pattern_nodes]
        self.pattern_nodes_by_id = {node["id"]: node for node in self.pattern_nodes}
        self.pattern_edge_by_pair = {}
        self._pattern_neighbors = {}
        for edge in self.pattern_edges:
            a, b = edge["from"], edge["to"]
            self.pattern_edge_by_pair[(a, b)] = edge
            self.pattern_edge_by_pair[(b, a)] = edge
            self._pattern_neighbors.setdefault(a, set()).add(b)
            self._pattern_neighbors.setdefault(b, set()).add(a)
        self.pattern_node_requirements = {
            pid: (
                pnode.get("label"),
                tuple((pnode.get("attribute", {}) or {}).items()),
            )
            for pid, pnode in self.pattern_nodes_by_id.items()
        }
        self.pattern_edge_requirements = {
            (a, b): tuple((edge.get("attribute", {}) or {}).items())
            for (a, b), edge in self.pattern_edge_by_pair.items()
        }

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

    def _is_feasible_extension(self, graph, phi, p_t, v, mapped_values, matched_neighbors):
        """
        Can we extend phi by mapping pattern node p_t to graph node v?
        1. v satisfies node predicate for p_t
        2. v not already in phi (injective)
        3. All already-matched pattern-neighbors of p_t have a valid edge to v
        """
        if v in mapped_values:
            return False

        node_data = graph.nodes[v]
        node_label, node_attr_items = self.pattern_node_requirements[p_t]
        if node_label is not None and node_data.get("label") != node_label:
            return False
        for attr, value in node_attr_items:
            graph_val = node_data.get(attr)
            if graph_val is None:
                return False
            if isinstance(graph_val, str):
                if value not in graph_val:
                    return False
            elif graph_val != value:
                return False

        for b in matched_neighbors:
            u = phi[b]
            if not graph.has_edge(u, v):
                return False
            edge_attr_items = self.pattern_edge_requirements.get((b, p_t), ())
            if not edge_attr_items:
                continue
            graph_edge = graph.edges[u, v]
            for attr, value in edge_attr_items:
                if graph_edge.get(attr) != value:
                    return False
        return True

    def _truncate_frontier_top_k(self):
        if self.frontier_top_k is None or len(self.frontier) <= self.frontier_top_k:
            return
        self.frontier.sort(key=lambda x: x.get("weight", 0.0), reverse=True)
        self.frontier = self.frontier[: self.frontier_top_k]

    def _maybe_reseed_on_failure(self, idx, graph, all_nodes):
        if random.random() < self.reseed_probability:
            self._do_reseed(idx, graph, all_nodes)

    def _sample_candidate_neighbors(self, raw_neighbors):
        neighbors = (
            random.sample(raw_neighbors, min(self.M, len(raw_neighbors)))
            if self.M is not None
            else list(raw_neighbors)
        )
        if self.feasible_scan_cap is not None and len(neighbors) > self.feasible_scan_cap:
            neighbors = random.sample(neighbors, self.feasible_scan_cap)
        return neighbors

    def _accept_or_fail_extension(self, idx, graph, all_nodes, p_t, phi, matched):
        # Anchor: matched pattern-neighbor of p_t with lowest graph degree
        anchor_id, anchor_node = self._choose_anchor(graph, phi, matched, p_t)
        if anchor_node is None:
            self._log(f"WARNING: no acnhor node found, randomly choosing from matched nodes")
            # Disconnected pattern: fall back to any matched node
            anchor_id = random.choice(list(matched))
            anchor_node = phi[anchor_id]

        raw_neighbors = self.neighbor_dict.get(anchor_node, [])
        neighbors = self._sample_candidate_neighbors(raw_neighbors)
        mapped_values = set(phi.values())
        matched_neighbors = self._pattern_neighbors.get(p_t, set()) & matched
        feasible = [
            v
            for v in neighbors
            if self._is_feasible_extension(
                graph, phi, p_t, v, mapped_values, matched_neighbors
            )
        ]

        if feasible:
            new_node = random.choice(feasible)
            self._record_node(anchor_node)
            self._record_node(new_node)
            new_phi = {**phi, p_t: new_node}
            new_matched = matched | {p_t}
            if len(new_matched) == len(self.pattern_node_order):
                if random.random() < self.reseed_probability:
                    self._do_reseed(idx, graph, all_nodes)

            else:
                self.frontier[idx] = {
                    "node": new_node,
                    "weight": self._frontier_weight(graph, new_node, new_matched, new_phi),
                    "phi": new_phi,
                    "matched": new_matched,
                }
        else:
            self._maybe_reseed_on_failure(idx, graph, all_nodes)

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
        Among already-matched pattern-neighbors of p_t, pick the one whose graph node
        has the lowest degree (tie-break randomly).
        Returns (anchor_pattern_id, anchor_graph_node) or (None, None).
        """
        candidates = self._pattern_neighbors.get(p_t, set()) & matched
        if not candidates:
            return None, None
        with_degree = [(b, self.degree_dict[phi[b]]) for b in candidates]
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

    def _frontier_weight(self, graph, node, matched, phi=None):
        """Weight = yield_score × (1 + λ · diversity)."""
        state = len(matched) - 1 if matched else -1
        yield_score = 1 + state + self.epsilon
        phi_nodes = set(phi.values()) if phi else set()
        overlap = len(phi_nodes & self._nodes)
        diversity = 1.0 - overlap / (len(phi_nodes) + self.epsilon)
        return yield_score * (1.0 + self.diversity_lambda * diversity)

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
        weight = self._frontier_weight(graph, node, matched, phi)
        return {"node": node, "weight": weight, "phi": phi, "matched": matched}

    def _record_node(self, v):
        """Add v to the sampled set and visit sequence if not already seen."""
        if v not in self._nodes:
            self._nodes.add(v)
            self._node_sequence.append(v)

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
        self._truncate_frontier_top_k()
        n_matched = sum(1 for e in self.frontier if e["matched"])
        self._log(
            f"SIS: initial frontier size={len(self.frontier)}, "
            f"seeds with match={n_matched}, target nodes={self.number_of_nodes}"
        )

    def _do_reseed(self, idx, graph, all_nodes):
        """Replace frontier[idx] with a fresh entry seeded from a random graph node."""
        new_seed = random.choice(all_nodes)
        self.frontier[idx] = self._create_frontier_entry(graph, new_seed)
        for v in self.frontier[idx]["phi"].values():
            self._record_node(v)
        if not self.frontier[idx]["phi"]:
            self._record_node(self.frontier[idx]["node"])

    def sample(
        self,
        graph,
        *,
        checkpoint_step: int = None,
        on_checkpoint=None,
    ):
        """
        Run SIS sampling with optional incremental checkpoint support.

        Args:
            graph: NetworkX graph to sample from.
            checkpoint_step (int, optional): Fire on_checkpoint every time the sampled
                node count crosses a multiple of this value.
            on_checkpoint (callable, optional): Called as
                on_checkpoint(graph, nodes_set, node_sequence, n_nodes).
                Return True to stop sampling early.
        """
        self._nodes = set()
        self._node_sequence = []
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        all_nodes = list(self.backend.get_nodes(graph))
        self.neighbor_dict = _build_neighbor_cache(graph, all_nodes)
        self.degree_dict = dict(graph.degree())
        self._create_initial_seed_set(graph)
        k = len(self.pattern_node_order)

        next_checkpoint = checkpoint_step if (checkpoint_step is not None and checkpoint_step > 0) else None

        while len(self._nodes) < self.number_of_nodes and len(self.frontier) > 0:
            idx, _ = self._choose_frontier()
            current = self.frontier[idx]
            phi = current["phi"]
            matched = current["matched"]

            if len(matched) == k or not matched:
                self._maybe_reseed_on_failure(idx, graph, all_nodes)
            else:
                p_t = self._choose_next_pattern_node(matched)
                if p_t is None:
                    self._log(f"WARNING: no next pattern node found, reseeding")
                    self._maybe_reseed_on_failure(idx, graph, all_nodes)
                else:
                    self._accept_or_fail_extension(
                        idx, graph, all_nodes, p_t, phi, matched
                    )

            # Checkpoint check
            if next_checkpoint is not None and on_checkpoint is not None:
                if len(self._nodes) >= next_checkpoint:
                    should_stop = bool(
                        on_checkpoint(
                            graph,
                            self._nodes,
                            self._node_sequence,
                            len(self._nodes),
                        )
                    )
                    if should_stop:
                        return self.backend.get_subgraph(graph, self._nodes)
                    while next_checkpoint is not None and len(self._nodes) >= next_checkpoint:
                        next_checkpoint += checkpoint_step

        # new_graph = self.backend.get_subgraph(graph, self._nodes)
        # return new_graph
        if on_checkpoint is not None: 
            if next_checkpoint is None or len(self._nodes) < next_checkpoint:
                on_checkpoint(
                    graph,
                    self._nodes,
                    self._node_sequence,
                    len(self._nodes),
                )

        new_graph = self.backend.get_subgraph(graph, self._nodes)
        return new_graph


class RandomWalkWithRestartSampler_new(RandomWalkWithRestartSampler):
    def _create_initial_node_set(self, graph, start_node):
        if start_node is not None:
            if start_node >= 0 and start_node < self.backend.get_number_of_nodes(graph):
                self._current_node = start_node
                self._sampled_nodes = set([self._current_node])
            else:
                raise ValueError("Starting node index is out of range.")
        else:
            self._current_node = random.sample(
                range(self.backend.get_number_of_nodes(graph)), 1
            )
            self._current_node = self._current_node[0]
            self._sampled_nodes = set([self._current_node])
        self._initial_node = self._current_node
        # initialize node sequence with the starting node
        self._node_sequence = [self._current_node]
        self._node_sequence_seen = {self._current_node}

    def _do_a_step(self, graph):
        """Doing a single random walk step (with restart)."""
        score = random.uniform(0, 1)
        if score < self.p:
            self._current_node = self._initial_node
        else:
            neighbors = self.neighbor_dict.get(self._current_node, [])
            if not neighbors:
                self._current_node = random.choice(self._all_nodes)
                self._sampled_nodes.add(self._current_node)
                if self._current_node not in self._node_sequence:
                    self._node_sequence.append(self._current_node)
                return
            new_node = random.choice(neighbors)
            self._sampled_nodes.add(new_node)
            self._current_node = new_node
            if new_node not in self._node_sequence:
                self._node_sequence.append(new_node)

    def sample(
        self,
        graph,
        *,
        checkpoint_step: int = None,
        on_checkpoint=None,
        start_node: int = None,
    ):
        """
        Random walk with restart sampler with optional checkpoint support.

        checkpoint_step / on_checkpoint work like in SIS:
          - every time |_sampled_nodes| reaches a multiple of checkpoint_step,
            call on_checkpoint(graph, nodes_set, node_sequence, n_nodes);
          - if callback returns True, stop early and return current subgraph.
        """
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        self._all_nodes = list(self.backend.get_nodes(graph))
        # self._all_nodes = all_nodes
        self.neighbor_dict = _build_neighbor_cache(graph, self._all_nodes)
        self._create_initial_node_set(graph, start_node)

        next_checkpoint = None
        if checkpoint_step is not None and checkpoint_step > 0:
            next_checkpoint = checkpoint_step

        while len(self._sampled_nodes) < self.number_of_nodes:
            self._do_a_step(graph)

            # track visit order
            # for n in list(self._sampled_nodes):
            #     if n not in self._node_sequence:
            #         self._node_sequence.append(n)

            # checkpoint
            if next_checkpoint is not None and on_checkpoint is not None:
                if len(self._sampled_nodes) >= next_checkpoint:
                    should_stop = bool(
                        on_checkpoint(
                            graph,
                            self._sampled_nodes,
                            self._node_sequence,
                            len(self._sampled_nodes),
                        )
                    )
                    if should_stop:
                        return self.backend.get_subgraph(graph, self._sampled_nodes)
                    while (
                        next_checkpoint is not None
                        and len(self._sampled_nodes) >= next_checkpoint
                    ):
                        next_checkpoint += checkpoint_step

        # new_graph = self.backend.get_subgraph(graph, self._sampled_nodes)
        # return new_graph
        if on_checkpoint is not None: 
            if next_checkpoint is None or len(self._sampled_nodes) < next_checkpoint:
                on_checkpoint(
                    graph,
                    self._sampled_nodes,
                    self._node_sequence,
                    len(self._sampled_nodes),
                )

        new_graph = self.backend.get_subgraph(graph, self._sampled_nodes)
        return new_graph


class SnowBallSampler_new(SnowBallSampler):
    def _get_neighbors(self, graph, source):
        neighbors = self.neighbor_dict.get(source, [])
        k = getattr(self, "k", None)
        if k is None:
            return neighbors
        return random.sample(neighbors, min(k, len(neighbors)))

    def sample(
        self,
        graph,
        *,
        checkpoint_step: int = None,
        on_checkpoint=None,
        start_node: int = None,
    ):
        """
        Snowball (BFS-like) sampler with optional checkpoint support.
        """
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        self._all_nodes = list(self.backend.get_nodes(graph))
        self.neighbor_dict = _build_neighbor_cache(graph, self._all_nodes)
        self._create_seed_set(graph, start_node)

        # initialize sequence with initial seeds
        self._node_sequence = []
        for n in getattr(self, "_nodes", []):
            if n not in self._node_sequence:
                self._node_sequence.append(n)

        next_checkpoint = None
        if checkpoint_step is not None and checkpoint_step > 0:
            next_checkpoint = checkpoint_step

        while len(self._nodes) < self.number_of_nodes:
            if self._queue.qsize() == 0:
                # Reseed when BFS frontier is exhausted.
                # Prefer an unvisited node; if none exists, fall back to any node.
                unvisited = [n for n in self._all_nodes if n not in self._nodes]
                reseed_node = random.choice(unvisited) if unvisited else random.choice(self._all_nodes)
                if reseed_node not in self._nodes:
                    self._nodes.add(reseed_node)
                    self._node_sequence.append(reseed_node)
                self._queue.put(reseed_node)
                continue
            source = self._queue.get()
            neighbors = self._get_neighbors(graph, source)
            for neighbor in neighbors:
                if neighbor not in self._nodes:
                    self._nodes.add(neighbor)
                    self._node_sequence.append(neighbor)
                    self._queue.put(neighbor)

                    # checkpoint on new node
                    if next_checkpoint is not None and on_checkpoint is not None:
                        if len(self._nodes) >= next_checkpoint:
                            should_stop = bool(
                                on_checkpoint(
                                    graph,
                                    self._nodes,
                                    self._node_sequence,
                                    len(self._nodes),
                                )
                            )
                            if should_stop:
                                return self.backend.get_subgraph(graph, self._nodes)
                            while (
                                next_checkpoint is not None
                                and len(self._nodes) >= next_checkpoint
                            ):
                                next_checkpoint += checkpoint_step

                    if len(self._nodes) >= self.number_of_nodes:
                        break

        # new_graph = self.backend.get_subgraph(graph, self._nodes)
        # return new_graph
        if on_checkpoint is not None: 
            if next_checkpoint is None or len(self._nodes) < next_checkpoint:
                on_checkpoint(
                    graph,
                    self._nodes,
                    self._node_sequence,
                    len(self._nodes),
                )

        new_graph = self.backend.get_subgraph(graph, self._nodes)
        return new_graph


class MetropolisHastingsRandomWalkSampler_new(MetropolisHastingsRandomWalkSampler):
    def _do_a_step(self, graph):
        """
        Doing a single random walk step.
        """
        score = random.uniform(0, 1)
        neighbors = self.neighbor_dict.get(self._current_node, [])
        if not neighbors:
            self._current_node = random.choice(self._all_nodes)
            self._sampled_nodes.add(self._current_node)
            _append_unique_node(
                self._node_sequence, self._node_sequence_seen, self._current_node
            )
            return
        new_node = random.choice(neighbors)
        ratio = float(self.degree_dict[self._current_node]) / float(
            self.degree_dict[new_node]
        )
        ratio = ratio ** self.alpha
        if score < ratio:
            self._current_node = new_node
            self._sampled_nodes.add(self._current_node)
            _append_unique_node(
                self._node_sequence, self._node_sequence_seen, self._current_node
            )

    def sample(
        self,
        graph,
        *,
        checkpoint_step: int = None,
        on_checkpoint=None,
        start_node: int = None,
    ):
        """
        Sampling nodes with a Metropolis Hastings single random walk.

        Arg types:
            * **graph** *(NetworkX or NetworKit graph)* - The graph to be sampled from.
            * **start_node** *(int, optional)* - The start node.

        Return types:
            * **new_graph** *(NetworkX or NetworKit graph)* - The graph of sampled edges.
        """
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        self._all_nodes = list(self.backend.get_nodes(graph))
        self.neighbor_dict = _build_neighbor_cache(graph, self._all_nodes)
        self.degree_dict = {node: len(neighbors) for node, neighbors in self.neighbor_dict.items()}
        self._create_initial_node_set(graph, start_node)

        # initialize node sequence with starting node(s)
        self._node_sequence = list(self._sampled_nodes)
        self._node_sequence_seen = set(self._node_sequence)

        next_checkpoint = None
        if checkpoint_step is not None and checkpoint_step > 0:
            next_checkpoint = checkpoint_step

        while len(self._sampled_nodes) < self.number_of_nodes:
            self._do_a_step(graph)
            
            if next_checkpoint is not None and on_checkpoint is not None:
                if len(self._sampled_nodes) >= next_checkpoint:
                    should_stop = bool(
                        on_checkpoint(
                            graph,
                            self._sampled_nodes,
                            self._node_sequence,
                            len(self._sampled_nodes),
                        )
                    )
                    if should_stop:
                        return self.backend.get_subgraph(graph, self._sampled_nodes)
                    while (
                        next_checkpoint is not None
                        and len(self._sampled_nodes) >= next_checkpoint
                    ):
                        next_checkpoint += checkpoint_step

        # new_graph = self.backend.get_subgraph(graph, self._sampled_nodes)
        # return new_graph
        if on_checkpoint is not None: 
            if next_checkpoint is None or len(self._sampled_nodes) < next_checkpoint:
                on_checkpoint(
                    graph,
                    self._sampled_nodes,
                    self._node_sequence,
                    len(self._sampled_nodes),
                )

        new_graph = self.backend.get_subgraph(graph, self._sampled_nodes)
        return new_graph

        
class PHASE_OPT(Sampler):
    """
    Args:
        number_of_seeds (int): Number of seed nodes. Default is 50.
        number_of_nodes (int): Number of nodes to sample. Default is 100.
        seed (int): Random seed. Default is 42.
    """

    def __init__(
        self,
        condition: list,
        number_of_seeds: int = 100,
        number_of_nodes: int = 100,
        seed: int = 42,
    ):
        self.number_of_seeds = number_of_seeds
        self.number_of_nodes = number_of_nodes
        self.seed = seed
        self._set_seed()
        self.index = None
        self.path = condition["nodes"]
        self.num_node_on_path = len(condition["nodes"])
        self.edge_count = 0
        self.node_count = 0
        self.memory_map = {}
        self.w1 = 10
        self.w2 = 0.1
        # Track node visiting order for incremental experiments
        self._node_sequence = []

    def _assign_node_weight(self, graph, node):
        target_node_condition = self.path[0]
        if graph.nodes[node]["label"] == target_node_condition["label"]:
            flag = self._check_condition(
                graph, target_node_condition["attribute"], node
            )
            if flag:
                return self.w1
        return self.w2

    def _check_condition(self, graph, conditions, node):
        """
        Checking whether the node satisfy the condition on path.
        """
        flag = True
        for attr, value in conditions.items():
            if attr not in graph.nodes[node]:
                flag = False
                break

            # vague match for citation 3-1-1
            if graph.nodes[node][attr] != value and (
                value not in graph.nodes[node][attr]
                if isinstance(graph.nodes[node][attr], str)
                else True
            ):
                flag = False
                break
        return flag

    def _assign_neighbor_weight(self, graph, neighbor=None):
        """
        assign weight to neighboring nodes.
        """
        assert (
            neighbor is not None
        ), f"neighbor must be provided for assigning path weights."

        # path hypo
        assert len(self.path) > 0, f"Path condition must not be empty."

        # obtain the target node condition on the path
        if self.memory_map[self.index][-1] == self.w1:
            consecutive_count = 0
            for i in range(len(self.memory_map[self.index]) - 1, -1, -1):
                if self.memory_map[self.index][i] == self.w1:
                    consecutive_count += 1
                else:
                    break
            if consecutive_count == self.num_node_on_path:
                consecutive_count = 0

            target_node_condition = self.path[consecutive_count]

        else:
            target_node_condition = self.path[0]

        # check whether the neighbor satisfy the target node condition
        if graph.nodes[neighbor]["label"] == target_node_condition["label"]:
            flag = self._check_condition(
                graph, target_node_condition["attribute"], neighbor
            )
            if flag:
                return self.w1
        return self.w2

    def _reweight(self, graph):
        """
        Create new seed weights.
        """
        if self.index is not None:
            pass

        else:
            self._seed_weights = []
            for i, val in enumerate(self._seeds):
                weight = self._assign_node_weight(graph, val)
                self._seed_weights.append(weight)
                self.memory_map[i] = [weight]

        weight_sum = np.sum(self._seed_weights)
        self._norm_seed_weights = [
            float(weight) / weight_sum for weight in self._seed_weights
        ]

    def _create_initial_seed_set(self, graph):
        """
        Choosing initial seeds randomly.
        """
        self._seeds = random.sample(self._all_nodes, self.number_of_seeds)

    def _update_memory(self, weight):
        """
        Updating the memory_map.
        """
        if len(self.memory_map[self.index]) == self.num_node_on_path:
            self.memory_map[self.index].append(weight)
            self.memory_map[self.index] = self.memory_map[self.index][1:]
        elif len(self.memory_map[self.index]) < self.num_node_on_path:
            self.memory_map[self.index].append(weight)
        else:
            raise Exception(
                "memory_map can only memorize the previous len(path_length) weights."
            )

    def _do_update(self, graph):
        """
        randomly select a seed node and pick a subset of neighbors for weight assigning process before selecting one
        """
        # randomly pick one seed
        sample = np.random.choice(
            self._seeds, 1, replace=False, p=self._norm_seed_weights
        )[0]
        self.index = self._seeds.index(sample)

        # remove visited nodes from neighbor nodes
        not_visited_nodes = set(self.neighbor_dict.get(sample, [])) - self._nodes
        neighbors = list(not_visited_nodes)

        # pick a neighboring node from a subset of neighbors
        num_neighbor = 30
        if len(neighbors) == 0:
            fallback_neighbors = self.neighbor_dict.get(sample, [])
            if not fallback_neighbors:
                new_seed = random.choice(self._all_nodes)
                self.new_weight = self._assign_node_weight(graph, new_seed)
            else:
                new_seed = random.choice(fallback_neighbors)
                self.new_weight = self._assign_neighbor_weight(graph, neighbor=new_seed)
        else:
            neighbors = random.sample(neighbors, k=min(num_neighbor, len(neighbors)))
            neighbor_weight = [
                self._assign_neighbor_weight(graph, neighbor=i) for i in neighbors
            ]

            neighbor_weight_sum = np.sum(neighbor_weight)
            self._norm_neighbor_weights = [
                float(weight) / neighbor_weight_sum for weight in neighbor_weight
            ]

            new_seed = np.random.choice(
                neighbors, 1, replace=False, p=self._norm_neighbor_weights
            )[0]

            self.new_weight = neighbor_weight[neighbors.index(new_seed)]

        # memorize the weight of all necessary states (current and previous)
        self._update_memory(self.new_weight)

        if (sample, new_seed) in self._edges:
            self.edge_count += 1
        if new_seed in self._nodes:
            self.node_count += 1
        self._edges.add((sample, new_seed))
        if sample not in self._nodes:
            self._nodes.add(sample)
            self._node_sequence.append(sample)
        if new_seed not in self._nodes:
            self._nodes.add(new_seed)
            self._node_sequence.append(new_seed)
        self._seeds[self.index] = new_seed

    def sample(
        self,
        graph,
        args,
        *,
        checkpoint_step: int = None,
        on_checkpoint=None,
    ):
        self._nodes = set()
        self._edges = set()
        self._node_sequence = []
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        self._all_nodes = list(self.backend.get_nodes(graph))
        self.neighbor_dict = _build_neighbor_cache(graph, self._all_nodes)
        self._create_initial_seed_set(graph)
        self._reweight(graph)

        next_checkpoint = None
        if checkpoint_step is not None and checkpoint_step > 0:
            next_checkpoint = checkpoint_step

        while len(self._nodes) < self.number_of_nodes:
            self._do_update(graph)

            if next_checkpoint is not None and on_checkpoint is not None:
                if len(self._nodes) >= next_checkpoint:
                    should_stop = bool(
                        on_checkpoint(
                            graph,
                            self._nodes,
                            self._node_sequence,
                            len(self._nodes),
                        )
                    )
                    if should_stop:
                        return self.backend.get_subgraph(graph, self._nodes)
                    while (
                        next_checkpoint is not None
                        and len(self._nodes) >= next_checkpoint
                    ):
                        next_checkpoint += checkpoint_step

        # new_graph = self.backend.get_subgraph(graph, self._nodes)
        # return new_graph
        if on_checkpoint is not None: 
            if next_checkpoint is None or len(self._nodes) < next_checkpoint:
                on_checkpoint(
                    graph,
                    self._nodes,
                    self._node_sequence,
                    len(self._nodes),
                )

        new_graph = self.backend.get_subgraph(graph, self._nodes)
        return new_graph


class RandomNodeSampler_new(RandomNodeSampler):
    def __init__(self, number_of_nodes: int = 100, seed: int = 42):
        self.number_of_nodes = number_of_nodes
        self.seed = seed
        self._set_seed()

    def _create_initial_node_set(self, graph):
        """
        Choosing initial nodes.
        """
        nodes = list(self.backend.get_nodes(graph))
        sampled_nodes = random.sample(nodes, min(self.number_of_nodes, len(nodes)))
        return sampled_nodes

    def sample(self, graph, *, checkpoint_step: int = None, on_checkpoint=None):
        """
        Sampling nodes randomly with optional checkpoint support.

        For incremental experiments, we generate a random order and add nodes
        sequentially so checkpoints can evaluate prefixes.
        """
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        nodes = list(self.backend.get_nodes(graph))
        random.shuffle(nodes)

        target = min(self.number_of_nodes, len(nodes))
        sampled = set()
        self._node_sequence = []

        next_checkpoint = None
        if checkpoint_step is not None and checkpoint_step > 0:
            next_checkpoint = checkpoint_step

        for node in nodes:
            if len(sampled) >= target:
                break
            if node in sampled:
                continue
            sampled.add(node)
            self._node_sequence.append(node)

            if next_checkpoint is not None and on_checkpoint is not None:
                if len(sampled) >= next_checkpoint:
                    should_stop = bool(
                        on_checkpoint(
                            graph,
                            sampled,
                            self._node_sequence,
                            len(sampled),
                        )
                    )
                    if should_stop:
                        return self.backend.get_subgraph(graph, sampled)
                    while next_checkpoint is not None and len(sampled) >= next_checkpoint:
                        next_checkpoint += checkpoint_step

        # new_graph = self.backend.get_subgraph(graph, sampled)
        # return new_graph
        if on_checkpoint is not None: 
            if next_checkpoint is None or len(sampled) < next_checkpoint:
                on_checkpoint(
                    graph,
                    sampled,
                    self._node_sequence,
                    len(sampled),
                )

        new_graph = self.backend.get_subgraph(graph, sampled)
        return new_graph

class RandomEdgeSamplerByNodes_new(RandomEdgeSampler):
    def __init__(self, number_of_nodes: int, seed: int = 42):
        super().__init__(number_of_edges=0, seed=seed)
        self.number_of_nodes = number_of_nodes

    def sample(self, graph, *, checkpoint_step: int = None, on_checkpoint=None):
        """
        Sample edges in random order until the induced node set reaches the target size,
        with optional checkpoint support (same contract as RandomNodeSampler_new).
        """
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        edges = list(self.backend.get_edges(graph))
        random.shuffle(edges)
        self._sampled_edges = []
        self._nodes = set()
        self._node_sequence = []

        next_checkpoint = None
        if checkpoint_step is not None and checkpoint_step > 0:
            next_checkpoint = checkpoint_step

        for u, v in edges:
            if len(self._nodes) >= self.number_of_nodes:
                break
            self._sampled_edges.append((u, v))
            for x in (u, v):
                if x not in self._nodes:
                    self._nodes.add(x)
                    self._node_sequence.append(x)

                    if next_checkpoint is not None and on_checkpoint is not None:
                        if len(self._nodes) >= next_checkpoint:
                            should_stop = bool(
                                on_checkpoint(
                                    graph,
                                    self._nodes,
                                    self._node_sequence,
                                    len(self._nodes),
                                )
                            )
                            if should_stop:
                                return graph.edge_subgraph(self._sampled_edges)
                            while (
                                next_checkpoint is not None
                                and len(self._nodes) >= next_checkpoint
                            ):
                                next_checkpoint += checkpoint_step

        if on_checkpoint is not None:
            if next_checkpoint is None or len(self._nodes) < next_checkpoint:
                on_checkpoint(
                    graph,
                    self._nodes,
                    self._node_sequence,
                    len(self._nodes),
                )

        new_graph = graph.edge_subgraph(self._sampled_edges)
        return new_graph