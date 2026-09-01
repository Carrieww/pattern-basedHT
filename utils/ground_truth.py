import time

import numpy as np

from hypothesis_testing import hypothesis_testing
from instance_extraction import extract_attributes, getAnySubgraph_new


def get_ground_truth(args, graph, graph_path, query_path):
    time_get_ground_truth = time.time()

    instance_l = getAnySubgraph_new(args, graph_path, query_path)
    attribute_l = extract_attributes(args, instance_l, graph)

    _, _ = hypothesis_testing(args, attribute_l, is_ground_truth=True)
    print(
        f"Ground truth (length: {len(attribute_l)}) aggregation: {args.GT_agg:.4f}, "
        f"standard deviation: {np.std(attribute_l):.4f}, max: {np.max(attribute_l):.4f}, "
        f"min: {np.min(attribute_l):.4f}"
    )
    args.logger.info(
        f"Ground truth aggregation (length: {len(attribute_l)}): {args.GT_agg:.4f}, "
        f"standard deviation: {np.std(attribute_l):.4f}, max: {np.max(attribute_l):.4f}, "
        f"min: {np.min(attribute_l):.4f}"
    )

    sorted_values = np.sort(attribute_l)[::-1]

    top1 = sorted_values[: int(0.001 * len(attribute_l))].sum() / sorted_values.sum()
    top5 = sorted_values[: int(0.005 * len(attribute_l))].sum() / sorted_values.sum()
    top10 = sorted_values[: int(0.010 * len(attribute_l))].sum() / sorted_values.sum()
    print(f"Top 0.1%: {top1:.4f}, Top 0.5%: {top5:.4f}, Top 1%: {top10:.4f}")
    args.logger.info(f"Top 0.1%: {top1:.4f}, Top 0.5%: {top5:.4f}, Top 1%: {top10:.4f}")
    print(f"Time for getting ground truth: {round(time.time() - time_get_ground_truth, 4):.4f}")
    args.logger.info(
        f"Time for getting ground truth: {round(time.time() - time_get_ground_truth, 4):.4f}"
    )
