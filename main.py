import json
import os
import time
from collections import defaultdict

from config import ROOT_DIR, parse_args
from hypothesis_testing import hypothesis_testing
from instance_extraction import extract_attributes, getAnySubgraph, getEdges, getNodes, getAnySubgraph_new
from utils.rapidat_io import relabel_graph_to_rapidat_order, save_graph_for_rapidat
from pipeline import HypothesisTestingPipeline
from utils import clean, setup_device, setup_seed
from utils.dataloader import DataLoader
from utils.logging import Logger

def _get_target_attribute_name(args):
    """Return the target attribute name from hypothesis pattern for meta key."""
    target_config = args.hypothesis_pattern[args.condition_name].get("target", {})
    if "edge" in target_config:
        return target_config["edge"].get("attribute", "")
    if "node" in target_config:
        return target_config["node"].get("attribute", "")
    if "node_diff" in target_config:
        return target_config["node_diff"].get("attribute", "")
    return ""


def _load_meta():
    """Load meta.json from datasets folder. Return {'entries': []} if missing."""
    path = os.path.join(ROOT_DIR, "datasets", "meta.json")
    if not os.path.isfile(path):
        return {"entries": []}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_meta_entry(meta, args):
    """Find entry matching current graph, condition_name, and pattern. Return (entry, index) or (None, -1)."""
    pattern_current = args.hypothesis_pattern[args.condition_name]
    key_current = json.dumps(pattern_current, sort_keys=True)
    for i, entry in enumerate(meta.get("entries", [])):
        if entry.get("graph") != args.dataset or entry.get("condition_name") != args.condition_name:
            continue
        if json.dumps(entry.get("pattern", {}), sort_keys=True) == key_current:
            return entry, i
    return None, -1


def _save_meta_entry(args, attribute_l, instance_l):
    """Append entry for current graph/pattern/attribute if not already present; write meta.json.
    instance_list in entry is in pattern node order: each element is [graph_id for n1, graph_id for n2, ...].
    """
    meta = _load_meta()
    if _find_meta_entry(meta, args)[0] is not None:
        return
    pattern = args.hypothesis_pattern[args.condition_name]
    pattern_def = pattern.get("pattern") or pattern
    pattern_nodes = pattern_def.get("nodes", [])
    node_order = [n["id"] for n in pattern_nodes]
    # Each instance: list of graph node ids in pattern node order
    instance_list = [[inst.get(pid) for pid in node_order] for inst in instance_l]

    attribute_name = _get_target_attribute_name(args)
    entry = {
        "graph": args.dataset,
        "pattern": pattern,
        "condition_name": args.condition_name,
        "num_instances": len(attribute_l),
        "attribute": attribute_name,
        "attribute_l": [float(x) for x in attribute_l],
        "instance_list": instance_list,
    }
    meta.setdefault("entries", []).append(entry)
    path = os.path.join(ROOT_DIR, "datasets", "meta.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def main():
    clean()
    args = parse_args()
    setup_seed(args)
    setup_device(args)

    # Initialize a shared logger for all sampling methods
    # File names no longer include sampling method
    args.sampling_method = args.sampling_methods[0] if len(args.sampling_methods) == 1 else "multiple"
    logger = Logger(args)
    logger.log_global_info()
    args.logger.info(f"Sampling Methods: {', '.join(args.sampling_methods)}")

    dataloader = DataLoader(args)
    graph = dataloader.load()

    # Relabel graph to 0..N-1 (same order as RapidMatch file) so ground truth instance_list matches
    graph = relabel_graph_to_rapidat_order(graph)

    # Save the graph (and pattern) in the format that RapidAtHKUST can read
    graph_path, query_path = save_graph_for_rapidat(graph, args)

    # Try loading ground-truth attribute_l from meta.json if present
    # meta = _load_meta()
    # entry, _ = _find_meta_entry(meta, args)
    # if entry is not None:
    #     attribute_l = entry["attribute_l"]
    #     _, _ = hypothesis_testing(args, attribute_l, is_ground_truth=True)
    #     args.logger.info(
    #         f"Ground truth loaded from meta.json (length: {len(attribute_l)}): {args.GT_agg}"
    #     )
    #     print(f"Ground truth loaded from meta.json (length: {len(attribute_l)}) aggregation: {args.GT_agg}")
    # else:
    #     getGroundTruth(args, graph)
    getGroundTruth(args, graph, graph_path, query_path)
    
    # raise Exception("Stop here if you want to stop after getting ground truth")

    args.sampling_ratio = [
        int(args.num_nodes * (percent / 100)) for percent in args.sampling_percent
    ]
    args.logger.info(f"the list of sampling size is {args.sampling_ratio}")

    # Initialize results storage: {sampling_method: {ratio: [results]}}
    all_results = {}

    # Run sampling and hypothesis testing for each sampling method
    for sampling_method in args.sampling_methods:
        args.sampling_method = sampling_method
        print(f"{'='*60}")
        print(f"Processing sampling method: {sampling_method}")
        print(f"{'='*60}\n")
        args.logger.info(f"{'='*60}")
        args.logger.info(f"Processing sampling method: {sampling_method}")
        args.logger.info(f"{'='*60}")

        # Sampling and hypothesis testing
        args.result = defaultdict(list)
        if not hasattr(args, "type_error_results"):
            args.type_error_results = defaultdict(dict)
        # acc_count = 0w
        for ratio in args.sampling_ratio:
            # Sampling setup and execution
            time_ratio_start = time.time()
            args.ratio = ratio
            args.logger.info(f">>> Sampling Ratio: {args.ratio}")
            pipeline = HypothesisTestingPipeline(args)
            (
                HT_accuracy,
                HT_CI,
                HT_CI_nan,
                num_instances,
                num_0_instances,
                KS_statistic,
                Wasserstein_distance,
                time_dict,
                type_error_stats,
            ) = pipeline.run(graph)

            if HT_accuracy == None: # sampling and extraction time exceeds stop_time
                break

            args.result[args.ratio].append(HT_CI)
            args.result[args.ratio].append(HT_CI_nan)
            args.result[args.ratio].append(HT_accuracy)
            args.result[args.ratio].append(num_instances)
            args.result[args.ratio].append(num_0_instances)
            args.result[args.ratio].append(KS_statistic)
            args.result[args.ratio].append(Wasserstein_distance)
            args.type_error_results[sampling_method][args.ratio] = type_error_stats
            args.logger.info(
                f">>> Accuracy of sampling result is {round(HT_accuracy,4)}. Number of instances: {num_instances}"
            )
            args.logger.info(f">>> Number of times that 0 instance is sampled: {num_0_instances}. KS statistic: {round(KS_statistic,4)}. Wasserstein distance: {round(Wasserstein_distance,4)}.")

            # Calculate total time, average time for sampling, extraction
            time_ratio = round(time.time() - time_ratio_start, 4)
            args.logger.info(f">>> Total time for sampling is {time_ratio:.4f}.")
            args.result[args.ratio].append(time_ratio)

            time_sampling = round(
                sum(time_dict["sampling"]) / len(time_dict["sampling"]), 4
            )
            args.logger.info(f">>> Average time for sampling is {time_sampling:.4f}.")
            args.result[args.ratio].append(time_sampling)

            time_extraction = round(
                sum(time_dict["extraction"]) / len(time_dict["extraction"]), 4
            )
            args.logger.info(f">>> Average time for extraction is {time_extraction:.4f}.")
            args.result[args.ratio].append(time_extraction)

            # Save partial results after each ratio to avoid losing progress
            all_results[sampling_method] = args.result.copy()
            logger.save_results(all_results)
            
            # if HT_accuracy >= 0.9:
            #     args.logger.info("accuracy exceeds 0.9, stopping early.")
            #     break

        # Store results for this sampling method
        all_results[sampling_method] = args.result.copy()
        args.logger.info("=" * 40 + f" Done with {sampling_method}! " + "=" * 40)

    # Save all results together
    logger.save_results(all_results)
    args.logger.info("=" * 40 + " All Done! " + "=" * 40)
    
    print(f"\n{'='*60}")
    print(f"All sampling methods completed!")
    print(f"{'='*60}\n")


def getGroundTruth(args, graph, graph_path, query_path):
    time_get_ground_truth = time.time()

    instance_l = getAnySubgraph_new(args, graph_path, query_path)
    attribute_l = extract_attributes(args, instance_l, graph)

    _, _ = hypothesis_testing(args, attribute_l, is_ground_truth=True)
    print(f"Ground truth (length: {len(attribute_l)}) aggregation: {args.GT_agg}")
    args.logger.info(f"Ground truth aggregation (length: {len(attribute_l)}): {args.GT_agg}")
    print(f"Time for getting ground truth: {round(time.time() - time_get_ground_truth, 4):.4f}")
    args.logger.info(
        f"Time for getting ground truth: {round(time.time() - time_get_ground_truth, 4):.4f}"
    )


if __name__ == "__main__":
    main()
