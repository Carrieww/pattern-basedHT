import argparse
import ast
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).parent


def parse_args():
    parser = argparse.ArgumentParser(description="Model parameters")

    parser.add_argument("--seed", type=str, default="2026", help="random seed.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="citation",
        choices=["citation", "yelp", "movielens"],
        help="choose dataset from citation, yelp, or movielens.",
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default="results_ANTS_tri3_mh",
        help="name of the output folder for result folders.",
    )
    parser.add_argument(
        "--sampling_methods",
        type=str,
        nargs="+",
        default=[
            "SIS",
            "PHASE_OPT",
            # "VF2-UniformSampler",
            # "RNNS",
            # "SRW",
            # "FFS",
            # "ShortestPathS",
            "MHRWS",
            # "CommunitySES",
            # "NBRW",
            "SBS",
            "RW_Starter",
            # "FrontierS",
            # "CNARW",
            # "RNS",
            # "DBS",
            # "PRBS",
            # "RES",
            # "RNES",
            # "RES_Induction"
        ],
        choices=[
            "RNNS",
            "SRW",
            "FFS",
            "ShortestPathS",
            "MHRWS",
            "CommunitySES",
            "NBRW",
            "SBS",
            "RW_Starter",
            "FrontierS",
            "CNARW",
            "RNS",
            "DBS",
            "PRBS",
            "RES",
            "RNES",
            "RES_Induction",
            "PHASE_OPT",
            "SIS",
            "VF2-UniformSampler",
        ],
        help="sampling method(s). Can specify multiple methods.",
    )
    parser.add_argument(
        "--sampling_percent",
        type=list,
        default=[25, 50, 75, 95],
        help="list of sampling proportions.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=30,
        help="number of samples to draw from the input graph.",
    )

    ########## parameters for stopping the experiment ##########
    parser.add_argument(
        "--stop_time",
        type=int,
        default=300,
        help="The threshold time for stopping the experiment (seconds).",
    )

    ########## parameters for hypothesis ##########
    parser.add_argument(
        "--H0",
        type=str,
        default="The average number of citations of paper n1 is greater than 20",
        help="The null hypothesis.",
    )
    parser.add_argument(
        "--HTtype",
        type=str,
        default="one-sample",
        choices=["one-sample"],
        help="We support one-sample hypothesis testing.",
    )
    parser.add_argument(
        "--hypothesis_pattern",
        type=str,
        default="{'citation-triangle3': {'type': 'triangle', 'pattern': {'nodes': [{'id': 'n1', 'label': 'fos', 'attribute': {'fos_name': 'database'}}, {'id': 'n2', 'label': 'paper', 'attribute': {'doc_type': 'Conference'}}, {'id': 'n3', 'label': 'paper', 'attribute': {'doc_type': 'Conference'}}], 'edges': [{'from': 'n2', 'to': 'n1'}, {'from': 'n3', 'to': 'n1'}, {'from': 'n2', 'to': 'n3'}]}, 'target': {'node_diff': {'nodes': ['n2', 'n3'], 'attribute': 'n_citation'}}, 'test': {'type': 'one-sample t-test', 'agg': 'mean'}}}",
        help=(
            "the hypothesis pattern to test on. "
            "Pass a Python dict literal as a single quoted string, e.g. "
            "\"{'citation-path3': {...}}\"."
        ),
    )

    # Hypothesis testing parameters
    parser.add_argument(
        "--alpha",
        type=int,
        default=0.05,
        help="significance level.",
    )

    parser.add_argument(
        "--fac_list",
        type=str,
        default="0.5,1.51,0.05",
        help="Factor of the constant in a one-sample hypothesis testing.",
    )

    args = parser.parse_args()

    # Parse hypothesis_pattern from string into dict if provided via CLI
    if isinstance(args.hypothesis_pattern, str):
        try:
            args.hypothesis_pattern = ast.literal_eval(args.hypothesis_pattern)
        except (ValueError, SyntaxError) as e:
            raise ValueError(
                f"Failed to parse --hypothesis_pattern as dict. "
                f"Got: {args.hypothesis_pattern!r}. Error: {e}"
            )

    # Extract hypothesis parameters from hypothesis_pattern
    # All hypothesis parameters must be defined in hypothesis_pattern
    if not args.hypothesis_pattern or len(args.hypothesis_pattern) == 0:
        raise ValueError("hypothesis_pattern is required and cannot be empty.")

    args.condition_name = list(args.hypothesis_pattern.keys())[0]
    pattern = args.hypothesis_pattern[args.condition_name]

    # Extract test parameters
    if "test" not in pattern:
        raise ValueError("hypothesis_pattern must contain a 'test' key.")
    test_config = pattern["test"]

    if "agg" not in test_config:
        raise ValueError("test must contain an 'agg' key.")
    args.agg = test_config["agg"]

    args.fac_list = np.arange(
        float(args.fac_list.split(",")[0]),
        float(args.fac_list.split(",")[1]),
        float(args.fac_list.split(",")[2]),
    )

    # Set start time for experiment (used in folder naming)
    args.exp_start_time = datetime.now()

    return args
