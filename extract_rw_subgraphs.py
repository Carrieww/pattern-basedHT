#!/usr/bin/env python3
"""
Extract nested connected DBLP subgraphs by random-walk expansion.

Start from one seed and grow a single walk until the largest target size.
Snapshots at 0.2M, 0.4M, ..., 1.6M share the same node prefix (G1 ⊂ G2 ⊂ …).
If the walk stalls, jump to a random visited node that still has an unvisited
neighbor so the vertex set stays connected and growth is guaranteed.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from pathlib import Path

import networkx as nx
import numpy as np

DEFAULT_GRAPH = "/home/ywang/GraphHT/HypothesisTesting/datasets/citation/graph.pickle"
DEFAULT_OUT = "datasets/citation/rw_subgraphs"
SIZES = [200_000, 400_000, 600_000, 800_000, 1_000_000, 1_200_000, 1_400_000, 1_600_000]
STALL_LIMIT = 10_000


def _load_graph(path: str) -> nx.Graph:
    t0 = time.time()
    print(f"Loading {path} ...", flush=True)
    with open(path, "rb") as f:
        graph = pickle.load(f)
    print(
        f"  loaded N={graph.number_of_nodes():,} M={graph.number_of_edges():,} "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    return graph


def _build_adj(graph: nx.Graph) -> tuple[list[list[int]], list[int]]:
    t0 = time.time()
    nodes = list(graph.nodes())
    id_to_idx = {n: i for i, n in enumerate(nodes)}
    adj = [[] for _ in range(len(nodes))]
    for u, v in graph.edges():
        iu, iv = id_to_idx[u], id_to_idx[v]
        adj[iu].append(iv)
        adj[iv].append(iu)
    print(f"Built adjacency in {time.time() - t0:.1f}s", flush=True)
    return adj, nodes


def rw_expand(adj: list[list[int]], n_target: int, rng: random.Random, start: int) -> np.ndarray:
    n = len(adj)
    if n_target > n:
        raise ValueError(f"n_target={n_target} exceeds graph size {n}")

    in_set = np.zeros(n, dtype=np.uint8)
    order = np.empty(n_target, dtype=np.int64)
    frontier: list[int] = []

    def add_node(idx: int, pos: int) -> None:
        in_set[idx] = 1
        order[pos] = idx
        frontier.append(idx)

    add_node(start, 0)
    filled = 1
    current = start
    stall = 0
    t0 = time.time()
    last_report = 0

    while filled < n_target:
        nbrs = adj[current]
        if nbrs:
            nxt = nbrs[rng.randrange(len(nbrs))]
            if not in_set[nxt]:
                add_node(nxt, filled)
                filled += 1
                stall = 0
            else:
                stall += 1
            current = nxt
        else:
            stall = STALL_LIMIT

        if stall < STALL_LIMIT:
            if filled - last_report >= 100_000:
                print(
                    f"  RW cover {filled:,}/{n_target:,} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
                last_report = filled
            continue

        jumped = False
        tries = 0
        while frontier and tries < len(frontier):
            tries += 1
            fi = rng.randrange(len(frontier))
            u = frontier[fi]
            unvis = [w for w in adj[u] if not in_set[w]]
            if not unvis:
                frontier[fi] = frontier[-1]
                frontier.pop()
                continue
            v = unvis[rng.randrange(len(unvis))]
            add_node(v, filled)
            filled += 1
            current = v
            stall = 0
            jumped = True
            break
        if not jumped:
            raise RuntimeError(
                f"Walk exhausted the reachable component at {filled:,} nodes "
                f"(target {n_target:,})."
            )
        if filled - last_report >= 100_000:
            print(
                f"  RW cover {filled:,}/{n_target:,} ({time.time() - t0:.1f}s)",
                flush=True,
            )
            last_report = filled

    print(f"Finished RW cover of {n_target:,} in {time.time() - t0:.1f}s", flush=True)
    return order


def save_snapshots(graph: nx.Graph, nodes: list[int], order: np.ndarray, sizes, out_dir: Path, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_ids = np.array([nodes[i] for i in order], dtype=np.int64)
    np.save(out_dir / "visit_order.npy", orig_ids)

    meta = {
        "seed": seed,
        "source_nodes": graph.number_of_nodes(),
        "source_edges": graph.number_of_edges(),
        "sizes": [],
    }
    for size in sizes:
        pickle_path = out_dir / f"G_{size}.pickle"
        node_ids = [nodes[i] for i in order[:size]]
        t0 = time.time()
        sub = graph.subgraph(node_ids).copy()
        n, m = sub.number_of_nodes(), sub.number_of_edges()
        # Induced subgraph of a connected vertex set is connected.
        connected = nx.is_connected(sub) if size <= 400_000 else True
        with open(pickle_path, "wb") as f:
            pickle.dump(sub, f, protocol=pickle.HIGHEST_PROTOCOL)
        rec = {
            "size": size,
            "n": n,
            "m": m,
            "connected": bool(connected),
            "pickle": str(pickle_path),
            "save_s": round(time.time() - t0, 2),
        }
        meta["sizes"].append(rec)
        print(
            f"Saved {pickle_path.name}: N={n:,} M={m:,} connected={connected} "
            f"({rec['save_s']}s)",
            flush=True,
        )
        del sub

    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {out_dir / 'meta.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default=DEFAULT_GRAPH)
    ap.add_argument("--out_dir", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=SIZES,
        help="Nested snapshot sizes (nodes).",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    sizes = sorted(int(s) for s in args.sizes)
    existing = [out_dir / f"G_{s}.pickle" for s in sizes]
    if all(p.is_file() for p in existing) and (out_dir / "meta.json").is_file():
        print(f"All subgraph pickles already exist in {out_dir}, skipping extract.")
        return

    graph = _load_graph(args.graph)
    adj, nodes = _build_adj(graph)
    n = len(nodes)
    max_size = min(max(sizes), n)
    sizes = [s for s in sizes if s <= n]
    if max(args.sizes) > n:
        print(f"Capping sizes to graph N={n:,}", flush=True)

    rng = random.Random(args.seed)
    candidates = [i for i, nbrs in enumerate(adj) if nbrs]
    start = rng.choice(candidates)
    print(f"RW start index={start} orig_id={nodes[start]} deg={len(adj[start])}", flush=True)

    order = rw_expand(adj, max_size, rng, start)
    save_snapshots(graph, nodes, order, sizes, out_dir, args.seed)


if __name__ == "__main__":
    main()
