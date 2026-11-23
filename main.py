import os
import random
import time

import numpy as np
import torch
from collections import defaultdict

from config import parse_args
from hypothesis_testing import hypothesis_testing
from instance_extraction import (
    extract_attributes,
    getAnySubgraph_new,
)
from utils.ground_truth import get_ground_truth
from samplers import (
    ANTS,
    ANTS_aligned,
    ANTS_ablation_reseed,
    ANTS_ablation_feasible,
    ANTS_ablation_dynamic_target,
    ANTS_ablation_anchor,
    ANTS_ablation_anchor_random,
    ANTS_ablation_systematic,
    RandomWalkWithRestartSampler_new,
    SnowBallSampler_new,
    MetropolisHastingsRandomWalkSampler_new,
    PHASE_OPT_ST,
    ALLEY,
    RandomNodeSampler_new,
    RandomEdgeSamplerByNodes_new,
    RandomWalkSampler_new,
    NonBackTrackingRandomWalkSampler_new,
    DegreeBasedSampler_new,
    ForestFireSampler_new,
    ShortestPathSampler_new,
    FrontierSampler_new,
)
from utils import clean, setup_device, setup_seed
from utils.dataloader import DataLoader
from utils.logging import Logger
from utils.rapidat_io import (
    export_induced_rapidat,
    relabel_graph_to_rapidat_order,
    save_graph_for_rapidat,
)


ANTS_METHOD_TO_CLASS = {
    "ANTS": ANTS,
    "ANTS_aligned": ANTS_aligned,
    "ANTS_ablation_reseed": ANTS_ablation_reseed,
    "ANTS_ablation_feasible": ANTS_ablation_feasible,
    "ANTS_ablation_dynamic_target": ANTS_ablation_dynamic_target,
    "ANTS_ablation_anchor": ANTS_ablation_anchor,
    "ANTS_ablation_anchor_random": ANTS_ablation_anchor_random,
    "ANTS_ablation_systematic": ANTS_ablation_systematic,
}

ALLOWED_METHODS = {
    *ANTS_METHOD_TO_CLASS.keys(),
    "MHRWS",
    "RW_Starter",
    "PHASE_OPT_ST",
    "ALLEY",
    "SBS",
    "RNS",
    "RES",
    "SRW",
    "NBRW",
    "DBS",
    "FFS",
    "ShortestPathS",
    "FrontierS",
}

# Disjoint GT buckets by target-attribute rank (covers 100% of instances).
GT_BUCKET_ORDER = ("Top0.1%", "0.1-0.5%", "0.5-1%", "1-5%", "5-10%", "Rest")
GT_RANK_FRACS = (0.001, 0.005, 0.01, 0.05, 0.10)  # cumulative top fractions

_BUCKET_COL_SUFFIX = {
    "Top0.1%": "Top0p1pct",
    "0.1-0.5%": "0p1_0p5pct",
    "0.5-1%": "0p5_1pct",
    "1-5%": "1_5pct",
    "5-10%": "5_10pct",
    "Rest": "Rest",
}

# Two-phase checkpoint grid on node budget (full graph):
#   [1, 10%·|V|]     — step INCREMENTAL_STEP_EARLY
#   (10%·|V|, B_max] — step INCREMENTAL_STEP_LATE
# B_max is min(max_budget, …); sampler uses checkpoint_step=1 so no target is skipped.
#
# Defaults = citation. Override per dataset via env vars (used by run_ablation_reseed.sh):
#   citation:  FRAC=0.05 STEP_EARLY=8115  STEP_LATE=40575  RATIO=0.3
#   yelp:      FRAC=0.05 STEP_EARLY=10680 STEP_LATE=53400  RATIO=0.3
#   movielens: FRAC=0.1  STEP_EARLY=194   STEP_LATE=970    RATIO=0.3
INCREMENTAL_FRAC_EARLY = float(os.environ.get("INCREMENTAL_FRAC_EARLY", "0.05"))
INCREMENTAL_STEP_EARLY = int(os.environ.get("INCREMENTAL_STEP_EARLY", "8115"))
INCREMENTAL_STEP_LATE = int(os.environ.get("INCREMENTAL_STEP_LATE", "40575"))
MAX_BUDGET_RATIO = float(os.environ.get("MAX_BUDGET_RATIO", "0.3"))

def piecewise_step_checkpoints(
    max_budget: int,
    total_nodes: int,
    step_early: int = INCREMENTAL_STEP_EARLY,
    step_late: int = INCREMENTAL_STEP_LATE,
    frac_early: float = INCREMENTAL_FRAC_EARLY,
) -> list:
    """Sorted unique budgets in [1, max_budget] with two uniform step sizes."""
    max_budget = int(max_budget)
    total_nodes = int(total_nodes)
    if max_budget <= 0:
        return []
    step_early = max(1, int(step_early))
    step_late = max(1, int(step_late))
    cap_early = min(max_budget, max(1, int(total_nodes * float(frac_early))))

    # Do not force a checkpoint at budget=1; start from the configured step.
    pts = {1, max_budget}
    for b in range(step_early, cap_early + 1, step_early):
        pts.add(b)
    pts.add(cap_early)
    for b in range(cap_early + step_late, max_budget + 1, step_late):
        pts.add(b)

    return sorted(p for p in pts if 1 <= p <= max_budget)


def _pattern_node_order(pattern_details):
    pattern_structure = pattern_details.get("pattern") or pattern_details
    return [n["id"] for n in pattern_structure["nodes"]]


def _instance_fingerprint(inst, node_order):
    return tuple(inst[n] for n in node_order)


def _rank_cut_indices(n, fracs=GT_RANK_FRACS):
    """Cumulative rank cut points for disjoint buckets (same int(f*n) as main.py)."""
    cuts = [0]
    for frac in fracs:
        cuts.append(max(cuts[-1], int(frac * n)))
    cuts.append(n)
    return cuts


def _build_gt_disjoint_rank_buckets(gt_instance_l, gt_attribute_l, node_order):
    """
    Build disjoint GT buckets by descending target-attribute rank.
    Returns bucket_sets, bucket_sizes, bucket_masses, gt_key_to_attr.
    """
    attrs = np.asarray(gt_attribute_l, dtype=float)
    n = len(attrs)
    empty = {name: set() for name in GT_BUCKET_ORDER}
    sizes = {name: 0 for name in GT_BUCKET_ORDER}
    masses = {name: 0.0 for name in GT_BUCKET_ORDER}
    if n == 0:
        return empty, sizes, masses, {}

    sorted_idx = np.argsort(attrs)[::-1]
    cuts = _rank_cut_indices(n)
    gt_key_to_attr = {}
    bucket_sets = {name: set() for name in GT_BUCKET_ORDER}

    for bucket_name, start, end in zip(GT_BUCKET_ORDER, cuts[:-1], cuts[1:]):
        for i in sorted_idx[start:end]:
            key = _instance_fingerprint(gt_instance_l[i], node_order)
            bucket_sets[bucket_name].add(key)
            gt_key_to_attr[key] = float(attrs[i])
        sizes[bucket_name] = end - start
        masses[bucket_name] = float(np.sum(attrs[sorted_idx[start:end]]))

    return bucket_sets, sizes, masses, gt_key_to_attr


def _sample_instance_keys(instance_l, node_order, current_nodes):
    """Map subgraph-local instance ids back to full-graph fingerprints."""
    local_to_full = sorted(current_nodes)
    keys = set()
    for inst in instance_l:
        try:
            keys.add(tuple(local_to_full[inst[n]] for n in node_order))
        except (KeyError, IndexError):
            continue
    return keys


def _compute_bucket_recalls(sample_keys, bucket_sets, bucket_masses, gt_key_to_attr):
    """
    Per-bucket instance recall and mass recall.
    mass_recall = sum(attr of sampled instances in bucket) / sum(attr in GT bucket)
    """
    instance_recalls = {}
    mass_recalls = {}
    for name in GT_BUCKET_ORDER:
        gt_set = bucket_sets[name]
        gt_mass = bucket_masses[name]
        if len(gt_set) == 0:
            instance_recalls[name] = np.nan
            mass_recalls[name] = np.nan
            continue
        hit_keys = gt_set & sample_keys
        instance_recalls[name] = float(len(hit_keys)) / float(len(gt_set))
        if gt_mass <= 0:
            mass_recalls[name] = np.nan
        else:
            sampled_mass = sum(gt_key_to_attr[k] for k in hit_keys)
            mass_recalls[name] = float(sampled_mass) / float(gt_mass)
    return instance_recalls, mass_recalls


def _bucket_metric_columns():
    cols = []
    for name in GT_BUCKET_ORDER:
        cols.append(f"Recall_{_BUCKET_COL_SUFFIX[name]}")
    for name in GT_BUCKET_ORDER:
        cols.append(f"MassRecall_{_BUCKET_COL_SUFFIX[name]}")
    return cols


def _format_bucket_metrics(instance_recalls, mass_recalls):
    parts = []
    for name in GT_BUCKET_ORDER:
        r = instance_recalls[name]
        m = mass_recalls[name]
        r_s = f"{r:.4f}" if np.isfinite(r) else "nan"
        m_s = f"{m:.4f}" if np.isfinite(m) else "nan"
        parts.append(f"{name}: recall={r_s}, mass={m_s}")
    return "; ".join(parts)


def _bucket_metrics_tuple(instance_recalls, mass_recalls):
    return tuple(instance_recalls[name] for name in GT_BUCKET_ORDER) + tuple(
        mass_recalls[name] for name in GT_BUCKET_ORDER
    )


def main():
    """
    Incrementally explore a sampler: grow the sampled node budget and run hypothesis
    testing at checkpoints. Repeat `args.num_samples` independent runs (distinct RNG seeds).
    Supports AntS (ANTS), ANTS ablations, and conventional graph samplers (via samplers.py).
    """
    clean()
    args = parse_args()
    setup_seed(args)
    setup_device(args)

    if len(args.sampling_methods) != 1:
        raise ValueError(
            "main.py supports exactly one sampling_method at a time, "
            f"chosen from {sorted(ALLOWED_METHODS)}."
        )
    method = args.sampling_methods[0]
    if method not in ALLOWED_METHODS:
        raise ValueError(
            f"main.py only supports methods in {sorted(ALLOWED_METHODS)}, "
            f"but got: {method}"
        )
    args.sampling_method = method

    logger = Logger(args)
    logger.log_global_info()
    num_samples = max(1, int(args.num_samples))

    dataloader = DataLoader(args)
    graph = dataloader.load()

    # Relabel and compute ground truth (same as main.py)
    graph = relabel_graph_to_rapidat_order(graph)
    graph_path, query_path = save_graph_for_rapidat(graph, args)
    get_ground_truth(args, graph, graph_path, query_path)
    # raise Exception("Stop here if you want to stop after getting ground truth")

    # Pattern configuration for ANTS / PHASE_OPT_ST if needed
    pattern_details = args.hypothesis_pattern[args.condition_name]
    pattern_structure = pattern_details.get("pattern") or pattern_details
    pattern_node_count = len(pattern_structure.get("nodes", []))
    pattern_edge_count = len(pattern_structure.get("edges", []))
    node_order = _pattern_node_order(pattern_details)

    gt_instance_l = getAnySubgraph_new(args, graph_path, query_path)
    gt_attribute_l = extract_attributes(args, gt_instance_l, graph)
    gt_bucket_sets, gt_bucket_sizes, gt_bucket_masses, gt_key_to_attr = (
        _build_gt_disjoint_rank_buckets(gt_instance_l, gt_attribute_l, node_order)
    )
    args.logger.info("[GT disjoint rank buckets]")
    for name in GT_BUCKET_ORDER:
        args.logger.info(
            f"  {name}: n={gt_bucket_sizes[name]}, "
            f"mass={gt_bucket_masses[name]:.4f} "
            f"({100.0 * gt_bucket_masses[name] / max(sum(gt_bucket_masses.values()), 1e-12):.2f}% of GT mass)"
        )

    # Node budget parameters
    total_nodes = graph.number_of_nodes()
    max_budget = max(1, int(total_nodes * MAX_BUDGET_RATIO))
    checkpoint_budgets = piecewise_step_checkpoints(
        max_budget, total_nodes,
        step_early=INCREMENTAL_STEP_EARLY,
        step_late=INCREMENTAL_STEP_LATE,
        frac_early=INCREMENTAL_FRAC_EARLY,
    )
    explicit_budgets = os.environ.get("CHECKPOINT_BUDGETS", "").strip()
    if explicit_budgets:
        checkpoint_budgets = sorted(
            {int(x) for x in explicit_budgets.split(",") if x.strip()}
        )
        checkpoint_budgets = [b for b in checkpoint_budgets if 1 <= b]
        if not checkpoint_budgets:
            raise ValueError("CHECKPOINT_BUDGETS did not contain any positive budget")
        max_budget = checkpoint_budgets[-1]
    # Trigger sampler callbacks at the smallest checkpoint gap; on_checkpoint
    # still backfills any skipped budget targets up to the current node count.
    if len(checkpoint_budgets) >= 2:
        sampler_checkpoint_step = min(
            max(1, int(b2 - b1))
            for b1, b2 in zip(checkpoint_budgets[:-1], checkpoint_budgets[1:])
        )
    else:
        sampler_checkpoint_step = max_budget

    num_seeds_arg = getattr(args, "ants_num_seeds", None)
    seed_node_frac = getattr(args, "ants_seed_node_frac", None)
    if num_seeds_arg is not None:
        number_of_seeds = max(1, int(num_seeds_arg))
    elif seed_node_frac is not None:
        number_of_seeds = max(1, int(total_nodes * float(seed_node_frac)))
    else:
        number_of_seeds = max(1, int(max_budget * args.sis_frontier_frac))
    frontier_top_k_arg = getattr(args, "ants_frontier_top_k", None)

    args.logger.info(
        f"Running incremental {method}: {num_samples} independent run(s), "
        f"max_budget={max_budget}, "
        f"checkpoints={checkpoint_budgets}, sampler_checkpoint_step={sampler_checkpoint_step}, "
        f"ants_M={getattr(args, 'ants_M', None)}, "
        f"ants_seeds={number_of_seeds}, ants_frontier_top_k={frontier_top_k_arg}."
    )

    base_seed = int(args.seed)

    def build_sampler(run_seed: int):
        if method in ANTS_METHOD_TO_CLASS:
            ants_cls = ANTS_METHOD_TO_CLASS[method]
            kwargs = dict(
                condition=pattern_details["pattern"],
                number_of_seeds=number_of_seeds,
                number_of_nodes=max_budget,
                seed=run_seed,
                reseed_probability=args.sis_reseed_probability,
                logger=getattr(args, "logger", None),
            )
            if getattr(args, "ants_M", None) is not None:
                kwargs["M"] = int(args.ants_M)
            if frontier_top_k_arg == 0:
                kwargs["frontier_top_k"] = None
            elif frontier_top_k_arg is not None:
                kwargs["frontier_top_k"] = int(frontier_top_k_arg)
            return ants_cls(**kwargs)
        if method == "MHRWS":
            return MetropolisHastingsRandomWalkSampler_new(
                number_of_nodes=max_budget,
                seed=run_seed,
                alpha=0.5,
            )
        if method == "RW_Starter":
            return RandomWalkWithRestartSampler_new(
                number_of_nodes=max_budget,
                seed=run_seed,
                p=0.01,
            )
        if method == "SBS":
            return SnowBallSampler_new(
                number_of_nodes=max_budget,
                seed=run_seed,
            )
        if method == "PHASE_OPT_ST":
            return PHASE_OPT_ST(
                condition=pattern_details["pattern"],
                number_of_nodes=max_budget,
                seed=run_seed,
            )
        if method == "ALLEY":
            return ALLEY(
                condition=pattern_details["pattern"],
                number_of_nodes=max_budget,
                seed=run_seed,
            )
        if method == "RNS":
            return RandomNodeSampler_new(
                number_of_nodes=max_budget,
                seed=run_seed,
            )
        if method == "RES":
            return RandomEdgeSamplerByNodes_new(
                number_of_nodes=max_budget,
                seed=run_seed,
            )
        if method == "SRW":
            return RandomWalkSampler_new(
                number_of_nodes=max_budget,
                seed=run_seed,
            )
        if method == "NBRW":
            return NonBackTrackingRandomWalkSampler_new(
                number_of_nodes=max_budget,
                seed=run_seed,
            )
        if method == "DBS":
            return DegreeBasedSampler_new(
                number_of_nodes=max_budget,
                seed=run_seed,
            )
        if method == "FFS":
            return ForestFireSampler_new(
                number_of_nodes=max_budget,
                seed=run_seed,
                p=0.4,
            )
        if method == "ShortestPathS":
            return ShortestPathSampler_new(
                number_of_nodes=max_budget,
                seed=run_seed,
            )
        if method == "FrontierS":
            return FrontierSampler_new(
                number_of_nodes=max_budget,
                seed=run_seed,
            )
        raise ValueError(f"Unsupported method: {method}")

    file_rows = []

    def _fmt4(v):
        return f"{v:.4f}" if v is not None and np.isfinite(v) else "nan"

    def _bit(v):
        if v is None or not np.isfinite(v):
            return "nan"
        return "1" if v else "0"

    def _log_ht_records(budget, decisions, ci_lower, ci_upper, covered):
        """Per-run raw HT records. Type I / Power / coverage are aggregated from these later."""
        args.logger.info(
            f"HT_CI run={run_idx + 1}/{num_samples} budget={budget} "
            f"CI_lower={_fmt4(ci_lower)} CI_upper={_fmt4(ci_upper)} "
            f"GT={_fmt4(args.GT_agg)} covered={_bit(covered)}"
        )
        for (fac, op), d in decisions.items():
            args.logger.info(
                f"HT_PAIR run={run_idx + 1}/{num_samples} budget={budget} "
                f"fac={float(fac):.4f} op={op} c={_fmt4(d['c'])} "
                f"gt_reject={_bit(d['gt_reject'])} "
                f"sample_reject={_bit(d['sample_reject'])} p={_fmt4(d['p_value'])}"
            )

    for run_idx in range(num_samples):
        run_seed = base_seed + run_idx
        random.seed(run_seed)
        np.random.seed(run_seed)
        torch.manual_seed(run_seed)

        args.logger.info(
            f"[{method} incremental] Starting run {run_idx + 1}/{num_samples} (seed={run_seed})"
        )
        sampler = build_sampler(run_seed)
        sampling_start = time.time()
        callback_overhead = 0.0
        checkpoint_target_idx = 0
        last_recorded_budget = 0

        def on_checkpoint(full_graph, nodes_set, node_sequence, n_nodes):
            nonlocal checkpoint_target_idx, last_recorded_budget, callback_overhead
            callback_start = time.time()
            # Pure sampling elapsed time up to this callback trigger.
            # Excludes all previous checkpoint processing overhead.
            sampling_elapsed_now = max(0.0, callback_start - sampling_start - callback_overhead)
            cap = min(int(n_nodes), max_budget)
            should_stop = False
            while (
                checkpoint_target_idx < len(checkpoint_budgets)
                and checkpoint_budgets[checkpoint_target_idx] <= cap
            ):
                budget = int(checkpoint_budgets[checkpoint_target_idx])
                checkpoint_target_idx += 1
                if budget <= last_recorded_budget:
                    continue
                last_recorded_budget = budget

                args.logger.info("=" * 60)
                args.logger.info(
                    f"[{method} incremental run {run_idx + 1}/{num_samples}] "
                    f"Checkpoint budget={budget}"
                )

                current_nodes = (
                    node_sequence[:budget]
                    if len(node_sequence) >= budget
                    else list(nodes_set)
                )
                # PHASE_OPT_ST keeps induced edges as nodes are added. Other
                # samplers still materialize a NetworkX subgraph at the checkpoint.
                induced_edges = getattr(sampler, "_induced_edges", None)
                use_fast = isinstance(induced_edges, list)
                if use_fast:
                    time_relabel_start = time.time()
                    (
                        current_path,
                        current_query,
                        current_relabel,
                        subgraph_n,
                        subgraph_m,
                    ) = export_induced_rapidat(
                        full_graph, current_nodes, induced_edges, args
                    )
                    relabel_time = round(time.time() - time_relabel_start, 4)
                else:
                    current_subgraph = full_graph.subgraph(current_nodes).copy()
                    subgraph_n = int(current_subgraph.number_of_nodes())
                    subgraph_m = int(current_subgraph.number_of_edges())
                    current_path = current_query = current_relabel = None
                    relabel_time = 0.0

                # Guard external matcher from tiny/degenerate subgraphs where a match is impossible.
                if subgraph_n < pattern_node_count or subgraph_m < pattern_edge_count:
                    relabel_time = 0.0
                    extraction_time = 0.0
                    sampled_instances = 0
                    sample_agg = np.nan
                    HT_align = np.nan
                    HT_CI = np.nan
                    instance_recalls = {name: 0.0 for name in GT_BUCKET_ORDER}
                    mass_recalls = {name: 0.0 for name in GT_BUCKET_ORDER}
                    bucket_str = _format_bucket_metrics(instance_recalls, mass_recalls)
                    sampling_elapsed = round(sampling_elapsed_now, 4)
                    _log_ht_records(budget, {}, np.nan, np.nan, np.nan)
                    args.logger.info(
                        f"[{method} incremental run {run_idx + 1}/{num_samples}] "
                        f"Budget={budget}: skip extraction "
                        f"(subgraph N={subgraph_n}, M={subgraph_m}; "
                        f"pattern needs N>={pattern_node_count}, M>={pattern_edge_count}). "
                        f"sampled_instances=0, sampling_elapsed={sampling_elapsed:.4f}s"
                    )
                    file_rows.append(
                        (
                            run_idx,
                            budget,
                            HT_align,
                            HT_CI,
                            sample_agg,
                            sampled_instances,
                            *_bucket_metrics_tuple(instance_recalls, mass_recalls),
                            sampling_elapsed,
                            extraction_time,
                        )
                    )
                    should_stop = budget >= max_budget
                    continue

                if not use_fast:
                    time_relabel_start = time.time()
                    current_relabel = relabel_graph_to_rapidat_order(current_subgraph)
                    current_path, current_query = save_graph_for_rapidat(
                        current_relabel, args
                    )
                    relabel_time = round(time.time() - time_relabel_start, 4)

                time_extraction_start = time.time()
                instance_l = getAnySubgraph_new(args, current_path, current_query)
                attribute_l = extract_attributes(
                    args, instance_l, current_relabel
                )
                extraction_time = round(time.time() - time_extraction_start, 4)
                sampled_instances = len(instance_l)

                sample_agg = (
                    float(np.nanmean(np.asarray(attribute_l, dtype=float)))
                    if len(attribute_l) > 0
                    else np.nan
                )

                (
                    HT_align,
                    HT_CI,
                    decisions,
                    ci_lower,
                    ci_upper,
                    covered,
                ) = hypothesis_testing(
                    args,
                    attribute_l,
                    is_ground_truth=False,
                    return_decisions=True,
                )

                sample_keys = _sample_instance_keys(instance_l, node_order, current_nodes)
                instance_recalls, mass_recalls = _compute_bucket_recalls(
                    sample_keys, gt_bucket_sets, gt_bucket_masses, gt_key_to_attr
                )
                bucket_str = _format_bucket_metrics(instance_recalls, mass_recalls)

                sampling_elapsed = round(sampling_elapsed_now, 4)
                _log_ht_records(budget, decisions, ci_lower, ci_upper, covered)
                args.logger.info(
                    f"[{method} incremental run {run_idx + 1}/{num_samples}] Budget={budget}: "
                    f"Accuracy={HT_align:.4f}, CI=[{_fmt4(ci_lower)}, {_fmt4(ci_upper)}] "
                    f"width={_fmt4(HT_CI)}, covered={_bit(covered)}, "
                    f"sample_agg={sample_agg:.4f}, "
                    f"sampled_instances={sampled_instances}, buckets=[{bucket_str}], "
                    f"sampling_elapsed={sampling_elapsed:.4f}s, relabel={relabel_time:.4f}s, "
                    f"extraction={extraction_time:.4f}s"
                )
                print(
                    f"[{method} incremental run {run_idx + 1}/{num_samples}] Budget={budget}: "
                    f"Accuracy={HT_align:.4f}, CI=[{_fmt4(ci_lower)}, {_fmt4(ci_upper)}] "
                    f"width={_fmt4(HT_CI)}, covered={_bit(covered)}, "
                    f"sample_agg={sample_agg:.4f}, "
                    f"sampled_instances={sampled_instances}, buckets=[{bucket_str}], "
                    f"sampling_elapsed={sampling_elapsed:.4f}s, extraction={extraction_time:.4f}s"
                )

                if hasattr(sampler, "on_subgraph_feedback"):
                    sampler.on_subgraph_feedback(attribute_l)

                file_rows.append(
                    (
                        run_idx,
                        budget,
                        HT_align,
                        HT_CI,
                        sample_agg,
                        sampled_instances,
                        *_bucket_metrics_tuple(instance_recalls, mass_recalls),
                        sampling_elapsed,
                        extraction_time,
                    )
                )
                should_stop = budget >= max_budget
            callback_overhead += time.time() - callback_start
            return should_stop

        _ = sampler.sample(
            graph,
            checkpoint_step=sampler_checkpoint_step,
            on_checkpoint=on_checkpoint,
        )

        nodes_set = getattr(sampler, "_nodes", None) or getattr(
            sampler, "_sampled_nodes", set()
        )
        node_sequence = getattr(sampler, "_node_sequence", list(nodes_set))
        reached_budget = len(nodes_set) >= max_budget
        if last_recorded_budget < max_budget and reached_budget:
            on_checkpoint(graph, nodes_set, node_sequence, len(nodes_set))

    n_bucket_metrics = len(GT_BUCKET_ORDER) * 2
    bucket_cols = "\t".join(_bucket_metric_columns()) + "\t"

    def _fmt6(v):
        return f"{v:.6f}" if np.isfinite(v) else "nan"

    def _format_bucket_row(metrics):
        return "\t".join(_fmt6(v) for v in metrics)

    # Row layout: run, budget, acc, ci, agg, sampled, [buckets], st, et
    metrics_start = 6

    suffix = f"_incremental_{method}.txt"
    out_txt = logger.log_filepath.replace(".log", suffix)
    with open(out_txt, "w") as f:
        base_header = (
            "Run\tBudget_Nodes\tAccuracy\tConfidence_Interval\t"
            "Sample_Aggregate\tSampled_Instances\t"
            if num_samples > 1
            else "Budget_Nodes\tAccuracy\tConfidence_Interval\t"
            "Sample_Aggregate\tSampled_Instances\t"
        )
        tail_header = "Sampling_Time(s)\tExtraction_Time(s)\n"
        f.write(base_header + bucket_cols + tail_header)
        for row in file_rows:
            metrics = row[metrics_start : metrics_start + n_bucket_metrics]
            st = row[metrics_start + n_bucket_metrics]
            et = row[metrics_start + n_bucket_metrics + 1]
            if num_samples > 1:
                run, budget, acc, ci, agg, sampled_instances = row[:6]
                f.write(
                    f"{run}\t{budget}\t{_fmt6(acc)}\t{_fmt6(ci)}\t"
                    f"{_fmt6(agg)}\t{sampled_instances}\t"
                    f"{_format_bucket_row(metrics)}\t{st:.4f}\t{et:.4f}\n"
                )
            else:
                _, budget, acc, ci, agg, sampled_instances = row[:6]
                f.write(
                    f"{budget}\t{_fmt6(acc)}\t{_fmt6(ci)}\t"
                    f"{_fmt6(agg)}\t{sampled_instances}\t"
                    f"{_format_bucket_row(metrics)}\t{st:.4f}\t{et:.4f}\n"
                )

    # Also write average over runs for each budget.
    # row[2:] layout: acc, ci, agg, sampled, [buckets], st, et
    avg_suffix = f"_incremental_{method}_avg.txt"
    out_avg_txt = logger.log_filepath.replace(".log", avg_suffix)
    by_budget = defaultdict(list)
    for row in file_rows:
        by_budget[int(row[1])].append(row[2:])

    avg_bucket_headers = []
    for col in _bucket_metric_columns():
        avg_bucket_headers.append(col)
        avg_bucket_headers.append(f"{col}_Std")

    with open(out_avg_txt, "w") as f:
        f.write(
            "Budget_Nodes\tAccuracy\tAccuracy_Std\tConfidence_Interval\t"
            "Sample_Aggregate\tSample_Aggregate_Std\tSampled_Instances\t"
            + "\t".join(avg_bucket_headers)
            + "\tSampling_Time(s)\tExtraction_Time(s)\tNum_Runs\n"
        )
        for budget in sorted(by_budget.keys()):
            arr = np.asarray(by_budget[budget], dtype=float)
            means = np.nanmean(arr, axis=0)
            std_acc = np.nanstd(arr[:, 0])
            std_agg = np.nanstd(arr[:, 2])
            bucket_arr = arr[:, 4 : 4 + n_bucket_metrics]
            bucket_means = np.nanmean(bucket_arr, axis=0)
            bucket_stds = np.nanstd(bucket_arr, axis=0)
            bucket_parts = []
            for m, s in zip(bucket_means, bucket_stds):
                bucket_parts.extend([_fmt6(m), _fmt6(s)])
            f.write(
                f"{budget}\t{_fmt6(means[0])}\t{_fmt6(std_acc)}\t{_fmt6(means[1])}\t"
                f"{_fmt6(means[2])}\t{_fmt6(std_agg)}\t{means[3]:.2f}\t"
                + "\t".join(bucket_parts)
                + f"\t{means[4 + n_bucket_metrics]:.4f}\t"
                f"{means[5 + n_bucket_metrics]:.4f}\t{arr.shape[0]}\n"
            )

    args.logger.info(f"Done")


if __name__ == "__main__":
    main()

