import json
import os
import time
from collections import defaultdict
import numpy as np
from config import ROOT_DIR, parse_args
from hypothesis_testing import hypothesis_testing
from instance_extraction import extract_attributes, getAnySubgraph_new
from utils.rapidat_io import relabel_graph_to_rapidat_order, save_graph_for_rapidat
from pipeline import HypothesisTestingPipeline
from utils import clean, setup_device, setup_seed
from utils.dataloader import DataLoader
from utils.logging import Logger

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

    getGroundTruth(args, graph, graph_path, query_path)
    
    raise Exception("Stop here if you want to stop after getting ground truth")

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

    # plot attribute_l's histogram
    import matplotlib.pyplot as plt
    plt.hist(attribute_l, bins=100)
    plt.savefig(f"attribute_l_histogram.png")
    plt.close()

    _, _ = hypothesis_testing(args, attribute_l, is_ground_truth=True)
    print(f"Ground truth (length: {len(attribute_l)}) aggregation: {args.GT_agg}, standard deviation: {np.std(attribute_l)}, max: {np.max(attribute_l)}, min: {np.min(attribute_l)}")
    args.logger.info(f"Ground truth aggregation (length: {len(attribute_l)}): {args.GT_agg}, standard deviation: {np.std(attribute_l)}, max: {np.max(attribute_l)}, min: {np.min(attribute_l)}")

    sorted_values = np.sort(attribute_l)[::-1]

    top1 = sorted_values[:int(0.001*len(attribute_l))].sum()/sorted_values.sum()
    top5 = sorted_values[:int(0.005*len(attribute_l))].sum()/sorted_values.sum()
    top10 = sorted_values[:int(0.010*len(attribute_l))].sum()/sorted_values.sum()
    print(f"Top 0.1%: {top1}, Top 0.5%: {top5}, Top 1%: {top10}")
    args.logger.info(f"Top 0.1%: {top1}, Top 0.5%: {top5}, Top 1%: {top10}")
    print(f"Time for getting ground truth: {round(time.time() - time_get_ground_truth, 4):.4f}")
    args.logger.info(
        f"Time for getting ground truth: {round(time.time() - time_get_ground_truth, 4):.4f}"
    )


if __name__ == "__main__":
    main()
