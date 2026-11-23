import argparse
import ast
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).parent


def _coerce_scalar_string(x):
    """Try to recover bool/int/float from a scalar string; fallback to original."""
    if not isinstance(x, str):
        return x
    s = x.strip()
    if s == "":
        return x
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return x


def _coerce_pattern_attribute_types(hypothesis_pattern):
    """
    Coerce string scalars in pattern node attributes to native types.
    Example: {'Documentary': '1'} -> {'Documentary': 1}.
    """
    if not isinstance(hypothesis_pattern, dict):
        return hypothesis_pattern
    for _, hyp in hypothesis_pattern.items():
        if not isinstance(hyp, dict):
            continue
        pattern_def = hyp.get("pattern") or hyp.get("subgraph")
        if not isinstance(pattern_def, dict):
            continue
        for node in pattern_def.get("nodes", []):
            attrs = node.get("attribute")
            if not isinstance(attrs, dict):
                continue
            node["attribute"] = {k: _coerce_scalar_string(v) for k, v in attrs.items()}
    return hypothesis_pattern


def parse_args():
    parser = argparse.ArgumentParser(description="Model parameters")

    parser.add_argument("--seed", type=str, default="2026", help="random seed.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="citation",
        choices=["citation", "yelp", "movielens", "paradise"],
        help="choose dataset from citation, yelp, movielens, or paradise.",
    )
    parser.add_argument(
        "--graph_pickle",
        type=str,
        default=None,
        help=(
            "Optional path to a NetworkX graph pickle. If set, load this graph "
            "instead of the default dataset graph (used for scalability subgraphs)."
        ),
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default="results",
        help="name of the output folder for result folders.",
    )
    parser.add_argument(
        "--sampling_methods",
        type=str,
        nargs="+",
        default=["ANTS"],
        choices=[
            "SRW",
            "FFS",
            "ShortestPathS",
            "MHRWS",
            "SBS",
            "RW_Starter",
            "FrontierS",
            "RNS",
            "DBS",
            "RES",
            "PHASE_OPT_ST",
            "ALLEY",
            "ANTS",
            "ANTS_aligned",
            "ANTS_ablation_reseed",
            "ANTS_ablation_feasible",
            "ANTS_ablation_dynamic_target",
            "ANTS_ablation_anchor",
            "ANTS_ablation_anchor_random",
            "ANTS_ablation_systematic",
        ],
        help="sampling method(s). Can specify multiple methods.",
    )
    parser.add_argument(
        "--sampling_percent",
        type=list,
        default= [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30],
        help="list of sampling proportions.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=30,
        help="number of samples to draw from the input graph.",
    )

    ########## parameters for SIS sampler ##########
    parser.add_argument(
        "--sis_frontier_frac",
        type=float,
        default=0.01,
        help=(
            "Fraction of the sampling budget (args.ratio) used as the number of "
            "frontier seed nodes for SIS (0.01, 0.02, 0.1, 0.2, 0.5). For example, 0.001 means budget/1000 "
            "seeds, 0.01 means budget/100, etc."
        ),
    )
    parser.add_argument(
        "--sis_reseed_probability",
        type=float,
        default=0.5,
        help=(
            "Probability of a global reseed when a ANTS frontier entry is stuck "
            "(no feasible extension) or has completed a full pattern match. "
            "Clipped to [0, 1]. Use ANTS_ablation_reseed for local-RW fallback instead of p=0."
        ),
    )
    parser.add_argument(
        "--ants_M",
        type=int,
        default=None,
        help=(
            "ANTS neighbor bound: max neighbors examined per expansion step. "
            "Omit to keep the sampler default (100)."
        ),
    )
    parser.add_argument(
        "--ants_num_seeds",
        type=int,
        default=None,
        help=(
            "ANTS initial seed count N, the same absolute number on every graph. "
            "Overrides --ants_seed_node_frac and --sis_frontier_frac."
        ),
    )
    parser.add_argument(
        "--ants_seed_node_frac",
        type=float,
        default=None,
        help=(
            "ANTS initial seed count as a fraction of |V| (the paper's N/|V|). "
            "Omit to use --sis_frontier_frac of the node budget instead."
        ),
    )
    parser.add_argument(
        "--ants_frontier_top_k",
        type=int,
        default=None,
        help=(
            "ANTS frontier cap after seeding. Omit to keep the class default (64). "
            "Pass 0 to keep every seed in the frontier."
        ),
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
        default="{'citation-star': {'type': 'star', 'pattern': {'nodes': [{'id': 'n0', 'label': 'author', 'attribute': {}}, {'id': 'n1', 'label': 'paper', 'attribute': {}}, {'id': 'n2', 'label': 'venue', 'attribute': {}}, {'id': 'n3', 'label': 'fos', 'attribute': {'fos_name': 'data'}}], 'edges': [{'from': 'n0', 'to': 'n1'}, {'from': 'n1', 'to': 'n2'}, {'from': 'n3', 'to': 'n1'}]}, 'target': {'node': {'id': 'n1', 'attribute': 'n_citation'}}, 'test': {'type': 'one-sample t-test', 'agg': 'mean'}}}",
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

    parser.add_argument(
        "--op_list",
        type=str,
        default="greater,less,equal",
        help=(
            "H1 operators for one-sample t-test, comma-separated "
            "(greater, less, equal). equal = two-sided."
        ),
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
    args.hypothesis_pattern = _coerce_pattern_attribute_types(args.hypothesis_pattern)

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

    allowed_ops = {"greater", "less", "equal"}
    args.op_list = [op.strip() for op in args.op_list.split(",") if op.strip()]
    if not args.op_list:
        raise ValueError("--op_list must contain at least one operator.")
    invalid_ops = [op for op in args.op_list if op not in allowed_ops]
    if invalid_ops:
        raise ValueError(
            f"Invalid operator(s) in --op_list: {invalid_ops}. "
            f"Allowed: {sorted(allowed_ops)}."
        )

    # Set start time for experiment (used in folder naming)
    args.exp_start_time = datetime.now()

    return args
