import random
from collections import deque

import numpy as np
from littleballoffur.sampler import Sampler
from littleballoffur import (
    RandomWalkWithRestartSampler,
    SnowBallSampler,
    MetropolisHastingsRandomWalkSampler,
    RandomNodeSampler,
    RandomEdgeSampler,
    RandomWalkSampler,
    NonBackTrackingRandomWalkSampler,
    DegreeBasedSampler,
    ForestFireSampler,
    ShortestPathSampler,
    FrontierSampler,
)


def _build_neighbor_cache(graph, nodes):
    return {node: list(graph.neighbors(node)) for node in nodes}


def _append_unique_node(sequence, seen, node):
    if node not in seen:
        sequence.append(node)
        seen.add(node)


class ANTS(Sampler):
    """
    AntS (Adaptive aNchor-guided paTtern Sampler): pattern-guided graph sampling with
    incremental checkpoint support.

    Expands partial pattern matches using dynamic target-node and anchor selection.
    Each step picks a frontier entry uniformly, finds the next feasible extension on
    demand, and commits it immediately (no cached look-ahead or weighted frontier).

    Args:
        condition (dict): Hypothesis pattern containing "nodes" and "edges".
        number_of_seeds (int): Number of seed nodes. Default is 100.
        number_of_nodes (int): Number of nodes to sample. Default is 100.
        seed (int): Random seed. Default is 42.
        M (int): Max neighbors to consider per step. Default is 100.
        logger: Optional logger. If set, ANTS will log progress.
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
        feasible_scan_cap: int = None,  # deprecated / ignored; kept for call-site compat
        logger=None,
        **_deprecated,
    ):
        self.number_of_seeds = number_of_seeds
        self.number_of_nodes = number_of_nodes
        self.seed = seed
        self.M = M
        self.frontier_top_k = max(1, int(frontier_top_k)) if frontier_top_k is not None else None
        self.reseed_probability = float(np.clip(reseed_probability, 0.0, 1.0))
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
        # Built once per sample(); pid -> nodes matching that pattern role.
        self._pattern_match_sets = None

    @staticmethod
    def _node_satisfies_requirements(node_data, node_label, node_attr_items):
        """Same predicate as the former inline checks in _is_feasible_extension."""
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
        return True

    def _build_pattern_match_sets(self, graph, all_nodes):
        """Precompute role→matching nodes so hot-path checks avoid NetworkX attr lookups."""
        match_sets = {pid: set() for pid in self.pattern_node_requirements}
        nodes_data = graph.nodes
        requirements = self.pattern_node_requirements
        for v in all_nodes:
            data = nodes_data[v]
            for pid, (node_label, node_attr_items) in requirements.items():
                if self._node_satisfies_requirements(data, node_label, node_attr_items):
                    match_sets[pid].add(v)
        self._pattern_match_sets = match_sets

    def _check_node_condition(self, graph, node, pattern_node):
        pid = pattern_node.get("id")
        if self._pattern_match_sets is not None and pid in self._pattern_match_sets:
            return node in self._pattern_match_sets[pid]

        node_label = pattern_node.get("label")
        node_attrs = pattern_node.get("attribute", {}) or {}
        return self._node_satisfies_requirements(
            graph.nodes[node],
            node_label,
            tuple(node_attrs.items()),
        )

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

    def _is_feasible_extension(
        self, graph, phi, p_t, v, mapped_values, matched_neighbors, anchor_node=None
    ):
        """
        Can we extend phi by mapping pattern node p_t to graph node v?
        1. v satisfies node predicate for p_t
        2. v not already in phi (injective)
        3. All already-matched pattern-neighbors of p_t have a valid edge to v
        """
        if v in mapped_values:
            return False

        if self._pattern_match_sets is not None:
            if v not in self._pattern_match_sets[p_t]:
                return False
        else:
            node_data = graph.nodes[v]
            node_label, node_attr_items = self.pattern_node_requirements[p_t]
            if not self._node_satisfies_requirements(node_data, node_label, node_attr_items):
                return False

        for b in matched_neighbors:
            u = phi[b]
            # v is sampled from anchor neighbors, so the edge to the anchor is guaranteed.
            if not (anchor_node is not None and u == anchor_node):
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
        self.frontier = random.sample(self.frontier, self.frontier_top_k)

    def _maybe_reseed_on_failure(self, idx, graph, all_nodes):
        """
        On empty / complete / stuck: with probability ``reseed_probability`` jump to a
        random global seed; otherwise take a local neighbor of the current frontier
        head and rematch from there as a new seed (no no-op steps).
        """
        if random.random() < self.reseed_probability:
            self._do_reseed(idx, graph, all_nodes)
        else:
            self._local_neighbor_reseed(idx, graph, all_nodes)

    def _local_neighbor_reseed(self, idx, graph, all_nodes):
        """Replace frontier[idx] with a fresh seed at a local neighbor of its head."""
        if not (0 <= idx < len(self.frontier)):
            return
        if len(self._nodes) >= self.number_of_nodes:
            return

        cur_node = self.frontier[idx]["node"]
        neighbors = self.neighbor_dict.get(cur_node, [])
        # new_seed = random.choice(neighbors) if neighbors else random.choice(all_nodes)
        unvisited_local = [u for u in neighbors if u not in self._nodes]
        if unvisited_local:
            new_seed = random.choice(unvisited_local)
        else:
            # Local pocket exhausted: escape (same as global reseed).
            self._do_reseed(idx, graph, all_nodes)
            return
            
        entry = self._create_frontier_entry(graph, new_seed)
        self._finalize_frontier_entry(graph, entry)
        self.frontier[idx] = entry

    def _sample_candidate_neighbors(self, raw_neighbors):
        """Uniform sample of up to M neighbors (order is random)."""
        if self.M is None:
            neighbors = list(raw_neighbors)
            random.shuffle(neighbors)
            return neighbors
        return random.sample(raw_neighbors, min(self.M, len(raw_neighbors)))

    def _first_feasible_extension(
        self, graph, phi, p_t, neighbors, mapped_values, matched_neighbors, anchor_node
    ):
        """Early-stop: return the first feasible neighbor in ``neighbors`` order."""
        for v in neighbors:
            if self._is_feasible_extension(
                graph, phi, p_t, v, mapped_values, matched_neighbors, anchor_node
            ):
                return v
        return None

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
        return random.randrange(len(self.frontier))

    def _create_frontier_entry(self, graph, node, phi=None, matched=None):
        """Build a seed/reseed frontier entry (phi/matched only)."""
        if phi is None:
            phi = {}
        if matched is None:
            matched = set()
        if not phi and not matched:
            matching_patterns = [
                pid
                for pid, pnode in self.pattern_nodes_by_id.items()
                if self._check_node_condition(graph, node, pnode)
            ]
            if matching_patterns:
                chosen_p = random.choice(matching_patterns)
                phi = {chosen_p: node}
                matched = {chosen_p}
        return {
            "node": node,
            "phi": phi,
            "matched": matched,
        }

    def _record_node(self, v):
        """Add v to the sampled set and visit sequence if not already seen."""
        if v not in self._nodes:
            self._nodes.add(v)
            self._node_sequence.append(v)

    def _finalize_frontier_entry(self, graph, entry):
        """Record committed nodes from the frontier entry."""
        phi = entry["phi"]
        if phi:
            for v in phi.values():
                self._record_node(v)
        else:
            self._record_node(entry["node"])
        return entry

    def _create_initial_seed_set(self, graph):
        all_nodes = list(self.backend.get_nodes(graph))
        seeds = random.sample(all_nodes, min(self.number_of_seeds, len(all_nodes)))
        self.frontier = []
        for node in seeds:
            entry = self._create_frontier_entry(graph, node)
            self._finalize_frontier_entry(graph, entry)
            self.frontier.append(entry)
        self._truncate_frontier_top_k()
        n_matched = sum(1 for e in self.frontier if e["matched"])
        self._log(
            f"ANTS: initial frontier size={len(self.frontier)}, "
            f"seeds with match={n_matched}, target nodes={self.number_of_nodes}"
        )

    def _do_reseed(self, idx, graph, all_nodes):
        """Replace frontier[idx] with a fresh entry seeded from a random graph node."""
        new_seed = random.choice(all_nodes)
        entry = self._create_frontier_entry(graph, new_seed)
        self._finalize_frontier_entry(graph, entry)
        self.frontier[idx] = entry

    def _commit_direct(self, idx, graph, all_nodes):
        """
        Find the next feasible extension on demand and commit it immediately.

        Returns True if an extension was committed, False if the entry fell back
        to reseed / failure handling.
        """
        entry = self.frontier[idx]
        matched = entry["matched"]
        if not matched or len(matched) >= len(self.pattern_node_order):
            self._maybe_reseed_on_failure(idx, graph, all_nodes)
            return False

        phi = entry["phi"]
        p_t = self._choose_next_pattern_node(matched)
        if p_t is None:
            self._maybe_reseed_on_failure(idx, graph, all_nodes)
            return False

        _, anchor_node = self._choose_anchor(graph, phi, matched, p_t)
        if anchor_node is None:
            anchor_node = phi[random.choice(list(matched))]

        neighbors = self._sample_candidate_neighbors(
            self.neighbor_dict.get(anchor_node, [])
        )
        mapped_values = set(phi.values())
        matched_neighbors = self._pattern_neighbors.get(p_t, set()) & matched
        v = self._first_feasible_extension(
            graph, phi, p_t, neighbors, mapped_values, matched_neighbors, anchor_node
        )
        if v is None:
            self._maybe_reseed_on_failure(idx, graph, all_nodes)
            return False

        phi[p_t] = v
        matched.add(p_t)
        entry["node"] = v
        self._record_node(v)

        if len(self._nodes) >= self.number_of_nodes:
            return True

        if len(matched) >= len(self.pattern_node_order):
            self._maybe_reseed_on_failure(idx, graph, all_nodes)
            return True

        return True

    def sample(
        self,
        graph,
        *,
        checkpoint_step: int = None,
        on_checkpoint=None,
    ):
        """Run ANTS sampling with optional incremental checkpoint support."""
        self._nodes = set()
        self._node_sequence = []
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        all_nodes = list(self.backend.get_nodes(graph))
        self.neighbor_dict = _build_neighbor_cache(graph, all_nodes)
        self.degree_dict = dict(graph.degree())
        self._build_pattern_match_sets(graph, all_nodes)
        self._create_initial_seed_set(graph)

        next_checkpoint = (
            checkpoint_step if (checkpoint_step is not None and checkpoint_step > 0) else None
        )

        while len(self._nodes) < self.number_of_nodes and len(self.frontier) > 0:
            idx = self._choose_frontier()
            self._commit_direct(idx, graph, all_nodes)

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

        if on_checkpoint is not None:
            if next_checkpoint is None or len(self._nodes) < next_checkpoint:
                on_checkpoint(
                    graph,
                    self._nodes,
                    self._node_sequence,
                    len(self._nodes),
                )

        return self.backend.get_subgraph(graph, self._nodes)


class ANTS_ablation_reseed(ANTS):
    """
    Ablation variant of ANTS with mid-run global reseed disabled.

    ``reseed_probability`` is forced to 0. Wherever base ANTS would call
    ``_maybe_reseed_on_failure`` / ``_do_reseed`` (no match, stuck extension,
    or completed pattern), this class takes one local random-walk step instead:

    - empty or completed match: build a fresh frontier entry at the RW neighbor;
    - incomplete stuck match: keep ``phi``/``matched``, move the walk head, and
      retry on-demand extension with fresh randomness.

    Initial seeds from ``_create_initial_seed_set`` are unchanged.
    """

    def __init__(self, *args, **kwargs):
        kwargs["reseed_probability"] = 0.0
        super().__init__(*args, **kwargs)

    def _do_reseed(self, idx, graph, all_nodes):
        """No global reseed: fall back to a local random-walk step."""
        self._random_walk_frontier(idx, graph, all_nodes)

    def _maybe_reseed_on_failure(self, idx, graph, all_nodes):
        self._random_walk_frontier(idx, graph, all_nodes)

    def _random_walk_frontier(self, idx, graph, all_nodes):
        """One local RW step, then restore an expandable frontier entry."""
        if not (0 <= idx < len(self.frontier)):
            return
        if len(self._nodes) >= self.number_of_nodes:
            return

        current = self.frontier[idx]
        cur_node = current["node"]
        neighbors = self.neighbor_dict.get(cur_node, [])
        new_node = random.choice(neighbors) if neighbors else random.choice(all_nodes)

        matched = current["matched"]
        k = len(self.pattern_node_order)

        # Empty / completed: cannot usefully expand; rematch from the RW node.
        if not matched or len(matched) >= k:
            entry = self._create_frontier_entry(graph, new_node)
            self._finalize_frontier_entry(graph, entry)
            self.frontier[idx] = entry
            return

        # Incomplete but stuck: keep partial match and move the walk head.
        self._record_node(new_node)
        current["node"] = new_node


class ANTS_ablation_feasible(ANTS):
    """
    Ablation: keep node label/attribute checks, but skip edge constraints to
    already-matched pattern neighbors when accepting an extension ``v``.

    Tests whether structural feasibility (edge existence / edge attributes to
    the partial match) matters beyond role-level node predicates.
    """

    def _is_feasible_extension(
        self, graph, phi, p_t, v, mapped_values, matched_neighbors, anchor_node=None
    ):
        if v in mapped_values:
            return False

        if self._pattern_match_sets is not None:
            return v in self._pattern_match_sets[p_t]

        node_data = graph.nodes[v]
        node_label, node_attr_items = self.pattern_node_requirements[p_t]
        return self._node_satisfies_requirements(node_data, node_label, node_attr_items)


class ANTS_ablation_dynamic_target(ANTS):
    """
    Ablation: replace dynamic next-pattern-node selection with a fixed order.

    Uses ``pattern_node_order`` from the hypothesis pattern JSON (``nodes`` list
    order) and always expands the first still-unmatched pattern node. Seeding is
    unchanged: the first matched role need not be order[0].
    """

    def _choose_next_pattern_node(self, matched):
        for p in self.pattern_node_order:
            if p not in matched:
                return p
        return None


class ANTS_ablation_anchor(ANTS):
    """
    Ablation: disable structural anchor-based expansion.

    Base ANTS expands from a matched pattern-neighbor of the next target ``p_t``.
    This variant always expands from a uniformly random already-matched graph
    node instead (via the fallback in ``_commit_direct`` when no anchor is chosen).
    Degree-based tie-breaking is irrelevant here and is not claimed as a
    method contribution.
    """

    def _choose_anchor(self, graph, phi, matched, p_t):
        return None, None


class ANTS_ablation_anchor_random(ANTS):
    """
    Ablation: anchor selection does not use lowest-degree tie-breaking.

    Instead, among already-matched pattern-neighbors of the next target ``p_t``,
    pick an anchor uniformly at random.
    """

    def _choose_anchor(self, graph, phi, matched, p_t):
        candidates = self._pattern_neighbors.get(p_t, set()) & matched
        if not candidates:
            return None, None
        anchor_id = random.choice(list(candidates))
        return anchor_id, phi[anchor_id]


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
        # self._initial_node = self._current_node
        # initialize node sequence with the starting node
        self._node_sequence = [self._current_node]
        self._node_sequence_seen = {self._current_node}

    def _do_a_step(self, graph):
        """Doing a single random walk step (with restart)."""
        score = random.uniform(0, 1)
        if score < self.p:
            self._current_node = random.choice(self._all_nodes)
            # self._current_node = self._initial_node
            self._sampled_nodes.add(self._current_node)
            _append_unique_node(
                self._node_sequence, self._node_sequence_seen, self._current_node
            )
            return
        else:
            neighbors = self.neighbor_dict.get(self._current_node, [])
            if not neighbors:
                self._current_node = random.choice(self._all_nodes)
                self._sampled_nodes.add(self._current_node)
                _append_unique_node(
                    self._node_sequence, self._node_sequence_seen, self._current_node
                )
                return
            new_node = random.choice(neighbors)
            self._sampled_nodes.add(new_node)
            self._current_node = new_node
            _append_unique_node(
                self._node_sequence, self._node_sequence_seen, new_node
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
        Random walk with restart sampler with optional checkpoint support.

        checkpoint_step / on_checkpoint work like in ANTS:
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


class RandomWalkSampler_new(RandomWalkSampler):
    def _create_initial_node_set(self, graph, start_node):
        if start_node is not None:
            if start_node >= 0 and start_node < self.backend.get_number_of_nodes(graph):
                self._current_node = start_node
                self._sampled_nodes = set([self._current_node])
            else:
                raise ValueError("Starting node index is out of range.")
        else:
            self._current_node = random.choice(self._all_nodes)
            self._sampled_nodes = set([self._current_node])
        self._node_sequence = [self._current_node]
        self._node_sequence_seen = {self._current_node}

    def _do_a_step(self, graph):
        neighbors = self.neighbor_dict.get(self._current_node, [])
        if not neighbors:
            self._current_node = random.choice(self._all_nodes)
        else:
            self._current_node = random.choice(neighbors)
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
        Simple random walk sampler with optional checkpoint support.
        """
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        self._all_nodes = list(self.backend.get_nodes(graph))
        self.neighbor_dict = _build_neighbor_cache(graph, self._all_nodes)
        self._create_initial_node_set(graph, start_node)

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


class NonBackTrackingRandomWalkSampler_new(NonBackTrackingRandomWalkSampler):
    def _create_initial_node_set(self, graph, start_node):
        if start_node is not None:
            if start_node >= 0 and start_node < self.backend.get_number_of_nodes(graph):
                self._current_node = start_node
                self._sampled_nodes = set([self._current_node])
            else:
                raise ValueError("Starting node index is out of range.")
        else:
            self._current_node = random.choice(self._all_nodes)
            self._sampled_nodes = set([self._current_node])
        self._previous_node = -1
        self._node_sequence = [self._current_node]
        self._node_sequence_seen = {self._current_node}

    def _do_a_step(self, graph):
        neighbors = self.neighbor_dict.get(self._current_node, [])
        if not neighbors:
            self._previous_node = self._current_node
            self._current_node = random.choice(self._all_nodes)
            self._sampled_nodes.add(self._current_node)
            _append_unique_node(
                self._node_sequence, self._node_sequence_seen, self._current_node
            )
            return

        self._target_node = random.choice(neighbors)
        if len(neighbors) > 1:
            while self._target_node == self._previous_node:
                self._target_node = random.choice(neighbors)
        self._previous_node = self._current_node
        self._current_node = self._target_node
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
        Non-backtracking random walk with optional checkpoint support.
        """
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        self._all_nodes = list(self.backend.get_nodes(graph))
        self.neighbor_dict = _build_neighbor_cache(graph, self._all_nodes)
        self._create_initial_node_set(graph, start_node)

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


class DegreeBasedSampler_new(DegreeBasedSampler):
    def sample(self, graph, *, checkpoint_step: int = None, on_checkpoint=None):
        """
        Degree-proportional node sampling with optional checkpoint support.

        Sample the target set once (same as littleballoffur), then add nodes in
        that order so incremental checkpoints can evaluate prefixes.
        """
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        nodes = list(self.backend.get_nodes(graph))
        target = min(self.number_of_nodes, len(nodes))
        degrees = np.array(
            [float(self.backend.get_degree(graph, node)) for node in nodes],
            dtype=float,
        )
        degree_sum = float(degrees.sum())
        if degree_sum <= 0:
            probs = None
        else:
            probs = degrees / degree_sum

        sampled_order = list(
            np.random.choice(nodes, size=target, replace=False, p=probs)
        )

        sampled = set()
        self._sampled_nodes = sampled
        self._node_sequence = []

        next_checkpoint = None
        if checkpoint_step is not None and checkpoint_step > 0:
            next_checkpoint = checkpoint_step

        for node in sampled_order:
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


class ForestFireSampler_new(ForestFireSampler):
    def _create_node_sets(self, graph):
        self._sampled_nodes = set()
        self._set_of_nodes = set(self._all_nodes)
        self._visited_nodes = deque(maxlen=self.max_visited_nodes_backlog)
        self._node_sequence = []

    def _maybe_add_node(self, node):
        """Add node if new; return True when it was newly sampled."""
        if node in self._sampled_nodes:
            return False
        self._sampled_nodes.add(node)
        self._node_sequence.append(node)
        return True

    def _start_a_fire(self, graph):
        """
        Start a forest fire. Returns True if an on_checkpoint callback requested stop.
        """
        remaining_nodes = list(self._set_of_nodes.difference(self._sampled_nodes))
        if not remaining_nodes:
            return False
        seed_node = random.choice(remaining_nodes)
        self._maybe_add_node(seed_node)
        node_queue = deque([seed_node])

        next_checkpoint = self._next_checkpoint
        checkpoint_step = self._checkpoint_step
        on_checkpoint = self._on_checkpoint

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
                    return True
                while (
                    next_checkpoint is not None
                    and len(self._sampled_nodes) >= next_checkpoint
                ):
                    next_checkpoint += checkpoint_step
                self._next_checkpoint = next_checkpoint

        while len(self._sampled_nodes) < self.number_of_nodes:
            if len(node_queue) == 0:
                node_queue = deque(
                    [
                        self._visited_nodes.popleft()
                        for _ in range(
                            min(self.restart_hop_size, len(self._visited_nodes))
                        )
                    ]
                )
                if len(node_queue) == 0:
                    break
            top_node = node_queue.popleft()
            if self._maybe_add_node(top_node):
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
                            return True
                        while (
                            next_checkpoint is not None
                            and len(self._sampled_nodes) >= next_checkpoint
                        ):
                            next_checkpoint += checkpoint_step
                        self._next_checkpoint = next_checkpoint

            neighbors = set(self.neighbor_dict.get(top_node, []))
            unvisited_neighbors = neighbors.difference(self._sampled_nodes)
            score = np.random.geometric(self.p)
            count = min(len(unvisited_neighbors), score)
            burned_neighbors = random.sample(list(unvisited_neighbors), count)
            self._visited_nodes.extendleft(
                unvisited_neighbors.difference(burned_neighbors)
            )
            for neighbor in burned_neighbors:
                if len(self._sampled_nodes) >= self.number_of_nodes:
                    break
                node_queue.append(neighbor)
        return False

    def sample(self, graph, *, checkpoint_step: int = None, on_checkpoint=None):
        """
        Forest-fire sampler with optional checkpoint support.
        """
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        self._all_nodes = list(self.backend.get_nodes(graph))
        self.neighbor_dict = _build_neighbor_cache(graph, self._all_nodes)
        self._create_node_sets(graph)

        self._checkpoint_step = checkpoint_step
        self._on_checkpoint = on_checkpoint
        self._next_checkpoint = None
        if checkpoint_step is not None and checkpoint_step > 0:
            self._next_checkpoint = checkpoint_step

        while len(self._sampled_nodes) < self.number_of_nodes:
            if self._start_a_fire(graph):
                return self.backend.get_subgraph(graph, self._sampled_nodes)
            if len(self._sampled_nodes) < self.number_of_nodes:
                # No remaining unvisited nodes to ignite.
                if not self._set_of_nodes.difference(self._sampled_nodes):
                    break

        if on_checkpoint is not None:
            if (
                self._next_checkpoint is None
                or len(self._sampled_nodes) < self._next_checkpoint
            ):
                on_checkpoint(
                    graph,
                    self._sampled_nodes,
                    self._node_sequence,
                    len(self._sampled_nodes),
                )

        new_graph = self.backend.get_subgraph(graph, self._sampled_nodes)
        return new_graph


class ShortestPathSampler_new(ShortestPathSampler):
    def _sample_a_node(self, graph):
        return random.choice(self._all_nodes)

    def sample(self, graph, *, checkpoint_step: int = None, on_checkpoint=None):
        """
        Shortest-path sampler with optional checkpoint support.
        """
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        self._all_nodes = list(self.backend.get_nodes(graph))
        self._nodes = set()
        self._node_sequence = []

        next_checkpoint = None
        if checkpoint_step is not None and checkpoint_step > 0:
            next_checkpoint = checkpoint_step

        # Avoid infinite loops on tiny / disconnected graphs.
        max_attempts = max(1000, self.number_of_nodes * 50)
        attempts = 0
        while len(self._nodes) < self.number_of_nodes and attempts < max_attempts:
            attempts += 1
            source, target = self._sample_a_pair(graph)
            if source == target:
                continue
            try:
                path = self.backend.get_shortest_path(graph, source, target)
            except Exception:
                continue
            for node in path:
                if node in self._nodes:
                    continue
                self._nodes.add(node)
                self._node_sequence.append(node)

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


class FrontierSampler_new(FrontierSampler):
    def __init__(
        self, number_of_seeds: int = 10, number_of_nodes: int = 100, seed: int = 42
    ):
        self.number_of_seeds = number_of_seeds
        self.number_of_nodes = number_of_nodes
        self.seed = seed
        self.index = None
        self._set_seed()

    def _create_initial_seed_set(self, graph):
        self._seeds = random.sample(
            self._all_nodes, min(self.number_of_seeds, len(self._all_nodes))
        )

    def _reweight(self, graph):
        if self.index is not None:
            self._seed_weights[self.index] = float(
                len(self.neighbor_dict.get(self._seeds[self.index], []))
            )
        else:
            self._seed_weights = [
                float(len(self.neighbor_dict.get(seed, []))) for seed in self._seeds
            ]

        weight_sum = float(np.sum(self._seed_weights))
        if weight_sum <= 0:
            n = len(self._seed_weights)
            self._seed_weights = [1.0 / n] * n
        else:
            self._seed_weights = [
                float(weight) / weight_sum for weight in self._seed_weights
            ]

    def _do_update(self, graph):
        sample = int(
            np.random.choice(self._seeds, 1, replace=False, p=self._seed_weights)[0]
        )
        self.index = int(self._seeds.index(sample))
        neighbors = self.neighbor_dict.get(sample, [])
        if not neighbors:
            new_seed = int(random.choice(self._all_nodes))
        else:
            new_seed = int(random.choice(neighbors))
        self._edges.add((sample, new_seed))
        if sample not in self._nodes:
            self._nodes.add(sample)
            self._node_sequence.append(sample)
        if new_seed not in self._nodes:
            self._nodes.add(new_seed)
            self._node_sequence.append(new_seed)
        self._seeds[self.index] = new_seed

    def sample(self, graph, *, checkpoint_step: int = None, on_checkpoint=None):
        """
        Frontier sampler with optional checkpoint support.
        """
        self._nodes = set()
        self._edges = set()
        self._node_sequence = []
        self.index = None
        self._deploy_backend(graph)
        self._check_number_of_nodes(graph)
        self._all_nodes = list(self.backend.get_nodes(graph))
        self.neighbor_dict = _build_neighbor_cache(graph, self._all_nodes)
        self._create_initial_seed_set(graph)

        next_checkpoint = None
        if checkpoint_step is not None and checkpoint_step > 0:
            next_checkpoint = checkpoint_step

        while len(self._nodes) < self.number_of_nodes:
            self._reweight(graph)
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
