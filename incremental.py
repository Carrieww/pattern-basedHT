import random
import time

import numpy as np
import torch
from collections import defaultdict

from config import parse_args
from hypothesis_testing import hypothesis_testing
from instance_extraction import extract_attributes, getAnySubgraph_new
from main import getGroundTruth
from samplers.incremental_samplers import (
    SIS,
    RandomWalkWithRestartSampler_new,
    SnowBallSampler_new,
    MetropolisHastingsRandomWalkSampler_new,
    PHASE_OPT,
    RandomNodeSampler_new,
    RandomEdgeSamplerByNodes_new,
)
from utils import clean, setup_device, setup_seed
from utils.dataloader import DataLoader
from utils.logging import Logger
from utils.rapidat_io import relabel_graph_to_rapidat_order, save_graph_for_rapidat


ALLOWED_METHODS = {"SIS", "MHRWS", "RW_Starter", "PHASE_OPT", "SBS", "RNS", "RES"}

# Nested GT buckets by target-attribute rank (top 1% / 5% / 10% of instances).
BUCKET_PERCENTS = (1, 5, 10)

# Two-phase checkpoint grid on node budget (full graph):
#   [1, 10%·|V|]     — step INCREMENTAL_STEP_EARLY
#   (10%·|V|, B_max] — step INCREMENTAL_STEP_LATE
# B_max is min(max_budget, …); sampler uses checkpoint_step=1 so no target is skipped.
# citation
# INCREMENTAL_FRAC_EARLY = 0.05 # 0.05
# INCREMENTAL_STEP_EARLY = 8115 # 8115
# INCREMENTAL_STEP_LATE = 40575 # 40575 1623013
# MAX_BUDGET_RATIO = 0.2

# yelp
INCREMENTAL_FRAC_EARLY = 0.05 # 0.05
INCREMENTAL_STEP_EARLY = 10680 # 10680
INCREMENTAL_STEP_LATE = 53400 # 2136118
MAX_BUDGET_RATIO = 0.2

# movielens 
# INCREMENTAL_FRAC_EARLY = 0.1
# INCREMENTAL_STEP_EARLY = 194
# INCREMENTAL_STEP_LATE = 970 # 9705
# MAX_BUDGET_RATIO = 0.3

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


def _build_gt_instance_buckets(gt_instance_l, gt_attribute_l, node_order, percents=BUCKET_PERCENTS):
    """
    Build nested GT instance buckets by descending target attribute.
    Returns (bucket_sets, bucket_sizes) keyed by percent (1, 5, 10).
    """
    attrs = np.asarray(gt_attribute_l, dtype=float)
    n = len(attrs)
    if n == 0:
        empty = {pct: set() for pct in percents}
        sizes = {pct: 0 for pct in percents}
        return empty, sizes

    sorted_idx = np.argsort(attrs)[::-1]
    bucket_sets = {}
    bucket_sizes = {}
    for pct in percents:
        k = max(1, int(pct / 100.0 * n))
        keys = set()
        for i in sorted_idx[:k]:
            keys.add(_instance_fingerprint(gt_instance_l[i], node_order))
        bucket_sets[pct] = keys
        bucket_sizes[pct] = len(keys)
    return bucket_sets, bucket_sizes


def _sample_instance_keys(instance_l, node_order, current_nodes):
    """Map subgraph-local instance ids back to full-graph fingerprints."""
    local_to_full = sorted(current_nodes)
    keys = set()
    for inst in instance_l:
        try:
            keys.add(
                tuple(local_to_full[inst[n]] for n in node_order)
            )
        except (KeyError, IndexError):
            continue
    return keys


def _compute_instance_recalls(sample_keys, bucket_sets, percents=BUCKET_PERCENTS):
    """Instance recall = |GT_bucket ∩ sample| / |GT_bucket|."""
    recalls = {}
    hits = {}
    for pct in percents:
        gt_set = bucket_sets[pct]
        if len(gt_set) == 0:
            recalls[pct] = np.nan
            hits[pct] = 0
            continue
        hit = len(gt_set & sample_keys)
        hits[pct] = hit
        recalls[pct] = float(hit) / float(len(gt_set))
    return recalls, hits


def main():
    """
    Incrementally explore a sampler: grow the sampled node budget and run hypothesis
    testing at checkpoints. Repeat `args.num_samples` independent runs (distinct RNG seeds).
    Supports: SIS, MHRWS, RW_Starter, PHASE_OPT, SBS, RNS, RES (via incremental_samplers).
    """
    clean()
    args = parse_args()
    setup_seed(args)
    setup_device(args)

    if len(args.sampling_methods) != 1:
        raise ValueError(
            "incremental.py supports exactly one sampling_method at a time, "
            f"chosen from {sorted(ALLOWED_METHODS)}."
        )
    method = args.sampling_methods[0]
    if method not in ALLOWED_METHODS:
        raise ValueError(
            f"incremental.py only supports methods in {sorted(ALLOWED_METHODS)}, "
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
    getGroundTruth(args, graph, graph_path, query_path)
    # raise Exception("Stop here if you want to stop after getting ground truth")

    # Pattern configuration for SIS / PHASE_OPT if needed
    pattern_details = args.hypothesis_pattern[args.condition_name]
    node_order = _pattern_node_order(pattern_details)

    gt_instance_l = getAnySubgraph_new(args, graph_path, query_path)
    gt_attribute_l = extract_attributes(args, gt_instance_l, graph)
    gt_bucket_sets, gt_bucket_sizes = _build_gt_instance_buckets(
        gt_instance_l, gt_attribute_l, node_order
    )
    args.logger.info(
        "[GT instance buckets] "
        + ", ".join(
            f"top {pct}%: {gt_bucket_sizes[pct]} instances"
            for pct in BUCKET_PERCENTS
        )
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
    # Trigger sampler callbacks at the smallest checkpoint gap; on_checkpoint
    # still backfills any skipped budget targets up to the current node count.
    if len(checkpoint_budgets) >= 2:
        sampler_checkpoint_step = min(
            max(1, int(b2 - b1))
            for b1, b2 in zip(checkpoint_budgets[:-1], checkpoint_budgets[1:])
        )
    else:
        sampler_checkpoint_step = max_budget

    args.logger.info(
        f"Running incremental {method}: {num_samples} independent run(s), "
        f"max_budget={max_budget}, checkpoints: first {INCREMENTAL_FRAC_EARLY:.0%} "
        f"of graph step={INCREMENTAL_STEP_EARLY}, then step={INCREMENTAL_STEP_LATE} "
        f"(n={len(checkpoint_budgets)}), sampler_checkpoint_step={sampler_checkpoint_step}."
    )

    base_seed = int(args.seed)

    def build_sampler(run_seed: int):
        if method == "SIS":
            frontier_frac = args.sis_frontier_frac
            number_of_seeds = max(1, int(max_budget * frontier_frac))
            return SIS(
                condition=pattern_details["pattern"],
                number_of_seeds=number_of_seeds,
                number_of_nodes=max_budget,
                seed=run_seed,
                logger=getattr(args, "logger", None),
            )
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
        if method == "PHASE_OPT":
            return PHASE_OPT(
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
        raise ValueError(f"Unsupported method: {method}")

    file_rows = []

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
                current_subgraph = full_graph.subgraph(current_nodes).copy()

                time_relabel_start = time.time()
                current_relabel = relabel_graph_to_rapidat_order(current_subgraph)
                current_path, current_query = save_graph_for_rapidat(current_relabel, args)
                relabel_time = round(time.time() - time_relabel_start, 4)

                time_extraction_start = time.time()
                instance_l = getAnySubgraph_new(args, current_path, current_query)
                attribute_l = extract_attributes(args, instance_l, current_relabel)
                extraction_time = round(time.time() - time_extraction_start, 4)
                sampled_instances = len(instance_l)

                sample_agg = (
                    float(np.nanmean(np.asarray(attribute_l, dtype=float)))
                    if len(attribute_l) > 0
                    else np.nan
                )

                HT_align, HT_CI, _ = hypothesis_testing(
                    args, attribute_l, is_ground_truth=False, return_decisions=True
                )

                sample_keys = _sample_instance_keys(instance_l, node_order, current_nodes)
                recalls, _ = _compute_instance_recalls(sample_keys, gt_bucket_sets)
                recall_str = ", ".join(
                    f"recall@{pct}%={recalls[pct]:.4f}"
                    if np.isfinite(recalls[pct])
                    else f"recall@{pct}%=nan"
                    for pct in BUCKET_PERCENTS
                )

                sampling_elapsed = round(sampling_elapsed_now, 4)
                args.logger.info(
                    f"[{method} incremental run {run_idx + 1}/{num_samples}] Budget={budget}: "
                    f"Accuracy={HT_align:.4f}, CI={HT_CI:.4f}, sample_agg={sample_agg:.4f}, "
                    f"sampled_instances={sampled_instances}, {recall_str}, "
                    f"sampling_elapsed={sampling_elapsed:.4f}s, relabel={relabel_time:.4f}s, "
                    f"extraction={extraction_time:.4f}s"
                )
                print(
                    f"[{method} incremental run {run_idx + 1}/{num_samples}] Budget={budget}: "
                    f"Accuracy={HT_align:.4f}, CI={HT_CI:.4f}, sample_agg={sample_agg:.4f}, "
                    f"sampled_instances={sampled_instances}, {recall_str}, "
                    f"sampling_elapsed={sampling_elapsed:.4f}s, extraction={extraction_time:.4f}s"
                )

                file_rows.append(
                    (
                        run_idx,
                        budget,
                        HT_align,
                        HT_CI,
                        sample_agg,
                        sampled_instances,
                        recalls[1],
                        recalls[5],
                        recalls[10],
                        sampling_elapsed,
                        extraction_time,
                    )
                )
                should_stop = budget >= max_budget
            callback_overhead += time.time() - callback_start
            return should_stop

        if method == "PHASE_OPT":
            _ = sampler.sample(
                graph,
                args,
                checkpoint_step=sampler_checkpoint_step,
                on_checkpoint=on_checkpoint,
            )
        else:
            _ = sampler.sample(
                graph,
                checkpoint_step=sampler_checkpoint_step,
                on_checkpoint=on_checkpoint,
            )

        nodes_set = getattr(sampler, "_nodes", None) or getattr(
            sampler, "_sampled_nodes", set()
        )
        node_sequence = getattr(sampler, "_node_sequence", list(nodes_set))
        if last_recorded_budget < max_budget and len(nodes_set) >= max_budget:
            on_checkpoint(graph, nodes_set, node_sequence, len(nodes_set))

    suffix = f"_incremental_{method}.txt"
    out_txt = logger.log_filepath.replace(".log", suffix)
    recall_cols = "Recall_1pct\tRecall_5pct\tRecall_10pct\t"
    with open(out_txt, "w") as f:
        if num_samples > 1:
            f.write(
                "Run\tBudget_Nodes\tAccuracy\tConfidence_Interval\tSample_Aggregate\tSampled_Instances\t"
                + recall_cols
                + "Sampling_Time(s)\tExtraction_Time(s)\n"
            )
            for row in file_rows:
                (
                    run, budget, acc, ci, agg, sampled_instances,
                    r1, r5, r10, st, et,
                ) = row
                f.write(
                    f"{run}\t{budget}\t{acc:.6f}\t{ci:.6f}\t{agg:.6f}\t{sampled_instances}\t"
                    f"{r1:.6f}\t{r5:.6f}\t{r10:.6f}\t"
                    f"{st:.4f}\t{et:.4f}\n"
                )
        else:
            f.write(
                "Budget_Nodes\tAccuracy\tConfidence_Interval\tSample_Aggregate\tSampled_Instances\t"
                + recall_cols
                + "Sampling_Time(s)\tExtraction_Time(s)\n"
            )
            for row in file_rows:
                (
                    _, budget, acc, ci, agg, sampled_instances,
                    r1, r5, r10, st, et,
                ) = row
                f.write(
                    f"{budget}\t{acc:.6f}\t{ci:.6f}\t{agg:.6f}\t{sampled_instances}\t"
                    f"{r1:.6f}\t{r5:.6f}\t{r10:.6f}\t"
                    f"{st:.4f}\t{et:.4f}\n"
                )

    # Also write average over runs for each budget.
    avg_suffix = f"_incremental_{method}_avg.txt"
    out_avg_txt = logger.log_filepath.replace(".log", avg_suffix)
    by_budget = defaultdict(list)
    for row in file_rows:
        by_budget[int(row[1])].append(row[2:])

    with open(out_avg_txt, "w") as f:
        f.write(
            "Budget_Nodes\tAccuracy\tAccuracy_Std\tConfidence_Interval\tSample_Aggregate\tSample_Aggregate_Std\tSampled_Instances\t"
            "Recall_1pct\tRecall_1pct_Std\tRecall_5pct\tRecall_5pct_Std\tRecall_10pct\tRecall_10pct_Std\t"
            "Sampling_Time(s)\tExtraction_Time(s)\tNum_Runs\n"
        )
        for budget in sorted(by_budget.keys()):
            arr = np.asarray(by_budget[budget], dtype=float)
            # Columns: acc, ci, agg, sampled_instances, r1, r5, r10, st, et
            means = np.nanmean(arr, axis=0)
            std_acc = np.nanstd(arr[:, 0])
            std_agg = np.nanstd(arr[:, 2])
            std_r1, std_r5, std_r10 = np.nanstd(arr[:, 4:7], axis=0)
            f.write(
                f"{budget}\t{means[0]:.6f}\t{std_acc:.6f}\t{means[1]:.6f}\t"
                f"{means[2]:.6f}\t{std_agg:.6f}\t{means[3]:.2f}\t"
                f"{means[4]:.6f}\t{std_r1:.6f}\t{means[5]:.6f}\t{std_r5:.6f}\t"
                f"{means[6]:.6f}\t{std_r10:.6f}\t"
                f"{means[7]:.4f}\t{means[8]:.4f}\t{arr.shape[0]}\n"
            )

    args.logger.info(f"Done")


if __name__ == "__main__":
    main()

