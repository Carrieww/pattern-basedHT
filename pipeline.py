"""
Hypothesis Testing Pipeline.

This module provides the main pipeline for graph sampling, instance extraction,
and hypothesis testing.
"""

import random
import time
from collections import defaultdict
from typing import Dict, Tuple

import networkx as nx
import numpy as np
from scipy import stats
from littleballoffur import (
    DegreeBasedSampler,
    ForestFireSampler,
    MetropolisHastingsRandomWalkSampler,
    NonBackTrackingRandomWalkSampler,
    PageRankBasedSampler,
    RandomEdgeSamplerWithInduction,
    RandomNodeSampler,
    RandomWalkSampler,
    ShortestPathSampler,
)

from hypothesis_testing import hypothesis_testing
from instance_extraction import extract_attributes, getAnySubgraph_new
from utils.rapidat_io import relabel_graph_to_rapidat_order, save_graph_for_rapidat
from samplers.existing_graph_samplers import (
    CommonNeighborAwareRandomWalkSampler_new,
    CommunityStructureExpansionSampler_new,
    FrontierSampler_new,
    RandomEdgeSamplerByNodes,
    RandomEdgeSamplerWithInductionByNodes,
    RandomNodeEdgeSamplerByNodes,
    RandomWalkWithRestartSampler_new,
    RandomNodeNeighborSampler_new,
    SnowBallSampler_new,
)
from samplers.phase_opt import PHASE_OPT
from samplers.SIS_graph import SIS


class HypothesisTestingPipeline:
    """
    Pipeline for graph sampling, instance extraction, and hypothesis testing.

    This class orchestrates the complete workflow:
    1. Graph sampling using various sampling methods
    2. Instance extraction from sampled graphs
    3. Attribute extraction from instances
    4. Hypothesis testing on extracted attributes
    5. Result aggregation across multiple samples
    """

    def __init__(self, args):
        """
        Initialize the pipeline with configuration.

        Args:
            args: Arguments object containing experiment configuration
        """
        self.args = args
        self.sampler_mapping = self._build_sampler_mapping()

    def _build_sampler_mapping(self) -> Dict:
        """Build mapping from sampling method names to sampler classes."""
        return {
            "RNNS": RandomNodeNeighborSampler_new,
            "SRW": RandomWalkSampler,
            "FFS": ForestFireSampler,
            "ShortestPathS": ShortestPathSampler,
            "MHRWS": MetropolisHastingsRandomWalkSampler,
            "CommunitySES": CommunityStructureExpansionSampler_new,
            "NBRW": NonBackTrackingRandomWalkSampler,
            "SBS": SnowBallSampler_new,
            "RW_Starter": RandomWalkWithRestartSampler_new,
            "FrontierS": FrontierSampler_new,
            "CNARW": CommonNeighborAwareRandomWalkSampler_new,
            "RNS": RandomNodeSampler,
            "DBS": DegreeBasedSampler,
            "PRBS": PageRankBasedSampler,
            "RES": RandomEdgeSamplerByNodes,
            "RNES": RandomNodeEdgeSamplerByNodes,
            "RES_Induction": RandomEdgeSamplerWithInductionByNodes,
            "PHASE_OPT": PHASE_OPT,
            "SIS": SIS,
            "VF2-UniformSampler": None,
        }

    def _create_sampler(self, seed: int):
        """
        Create a sampler instance based on the sampling method.

        Args:
            seed: Random seed for the sampler

        Returns:
            Sampler instance
        """
        if self.args.sampling_method not in self.sampler_mapping:
            raise ValueError(f"Invalid sampler type: {self.args.sampling_method}")

        sampler_class = self.sampler_mapping[self.args.sampling_method]

        pattern_details = self.args.hypothesis_pattern[self.args.condition_name]

        # Handle special cases with custom parameters
        if self.args.sampling_method == "FFS":
            return sampler_class(number_of_nodes=self.args.ratio, seed=seed, p=0.4)
        elif self.args.sampling_method == "MHRWS":
            return sampler_class(number_of_nodes=self.args.ratio, seed=seed, alpha=0.5)
        elif self.args.sampling_method == "SBS":
            return sampler_class(number_of_nodes=self.args.ratio, seed=seed, k=200)
        elif self.args.sampling_method == "RW_Starter":
            return sampler_class(number_of_nodes=self.args.ratio, seed=seed, p=0.01)
        elif self.args.sampling_method in ["RES", "RNES", "RES_Induction"]:
            return sampler_class(number_of_nodes=self.args.ratio, seed=seed)
        elif self.args.sampling_method == "PHASE_OPT":
            return PHASE_OPT(
                pattern_details["pattern"],
                number_of_nodes=self.args.ratio,
                seed=seed,
            )
        elif self.args.sampling_method == "SIS":
            # Use a configurable fraction of the sampling budget as the number of
            # frontier nodes (implemented as the number_of_seeds in SIS).
            frontier_frac = self.args.sis_frontier_frac
            number_of_seeds = max(1, int(self.args.ratio * frontier_frac))
            return SIS(
                condition=pattern_details["pattern"],
                number_of_seeds=number_of_seeds,
                number_of_nodes=self.args.ratio,
                seed=seed,
                logger=getattr(self.args, "logger", None),
            )
        elif self.args.sampling_method == "VF2-UniformSampler":
            return None
        else:
            return sampler_class(number_of_nodes=self.args.ratio, seed=seed)

    def _sample(self, graph: nx.Graph, sampler, seed: int) -> Tuple:
        """
        Perform graph sampling.

        Args:
            graph: The graph to sample from
            sampler: Sampler instance
            seed: Random seed

        Returns:
            Tuple of (sampled_graph or instance_dict, new_graph if applicable)
        """
        if self.args.sampling_method == "VF2-UniformSampler":
            raise ValueError("VF2-UniformSampler does not need to be sampled")
        else:
            if self.args.sampling_method in ["PHASE_OPT"]:
                new_graph = sampler.sample(graph, self.args)
            else:
                new_graph = sampler.sample(graph)

            num_nodes = new_graph.number_of_nodes()
            num_edges = new_graph.number_of_edges()

            self.args.logger.info(
                f"The sampled graph has {num_nodes} nodes and {num_edges} edges."
            )
            print(f"The sampled graph has {num_nodes} nodes and {num_edges} edges.")

            return None, new_graph

    def _extract_instances(self, new_graph_path: str, new_query_path: str) -> Dict:
        """
        Extract instances from sampled graph.

        Args:
            new_graph: The sampled graph

        Returns:
            Dictionary of extracted instances
        """
        # VF2-UniformSampler does not need an extra step to extract instances
        if self.args.sampling_method in ["VF2-UniformSampler"]:
            # instances are already extracted in _sample method
            return {}
        return getAnySubgraph_new(self.args, new_graph_path, new_query_path)

    def _run_single_sample(
        self, graph: nx.Graph, num_sample: int
    ) -> Tuple[float, float, int]:
        """
        Run a single sampling and hypothesis testing iteration.

        Args:
            graph: The graph to sample from
            num_sample: Sample iteration number

        Returns:
            Tuple of (HT_align, HT_CI, number of instances)
        """
        time_one_sample_start = time.time()
        seed = int(self.args.seed) * num_sample

        # Create and run sampler
        sampler = self._create_sampler(seed)
        instance_l, new_graph = self._sample(graph, sampler, seed)

        # Log and record sampling time
        sampling_time = round(time.time() - time_one_sample_start, 4)
        self.args.logger.info(
            f"Time for sampling once {self.args.ratio}: {sampling_time:.4f}."
        )
        self.time_dict["sampling"].append(sampling_time)

        # convert new_graph into rapidat format
        time_relabel_start = time.time()
        new_graph = relabel_graph_to_rapidat_order(new_graph)
        new_graph_path, new_query_path = save_graph_for_rapidat(new_graph, self.args)
        relabel_time = round(time.time() - time_relabel_start, 4)
        self.args.logger.info(f"Time for relabeling: {relabel_time:.4f} seconds.")

        # Extract instances if instance_l is None
        time_extraction_start = time.time()
        if instance_l is None:
            instance_l = self._extract_instances(new_graph_path, new_query_path)

        attribute_l = extract_attributes(
            self.args, instance_l, new_graph if new_graph else graph
        )

        extraction_time = round(time.time() - time_extraction_start, 4)
        self.time_dict["extraction"].append(extraction_time)
        self.args.logger.info(f"Extraction time is {extraction_time:.4f} seconds.")
        # stop the experiment if sampling and extraction time exceeds stop_time
        if sampling_time + extraction_time >= self.args.stop_time:
            self.args.logger.info(f"Sampling and extraction time exceeds {self.args.stop_time}s. Stopping the experiment.")
            return None, None, None, None, None, None

        HT_align, HT_CI, decisions = hypothesis_testing(
            self.args, attribute_l, is_ground_truth=False, return_decisions=True
        )

        # compute KS statistic and Wasserstein distance
        if len(attribute_l) > 0:
            KS = stats.ks_2samp(attribute_l, self.args.GT_agg_l)
            KS_statistic = KS.statistic
            Wasserstein_distance = stats.wasserstein_distance(attribute_l, self.args.GT_agg_l)
        else:
            KS_statistic = np.nan
            Wasserstein_distance = np.nan

        return HT_align, HT_CI, len(instance_l), KS_statistic, Wasserstein_distance, decisions

    def run(self, graph: nx.Graph) -> Tuple[float, float, float, float, Dict]:
        """
        Run the complete hypothesis testing pipeline.

        Args:
            graph: The graph to sample from and test

        Returns:
            Tuple of:
                - HT_align: Average alignment between ground truth and sampling result
                - HT_CI: Average confidence interval without considering nan
                - HT_CI_nan: Average number of confidence interval considering nan
                - num_instances: Average number of instances
                - num_0_instances: Number of times that 0 instance is sampled
                - KS_statistic: Average KS statistic
                - Wasserstein_distance: Average Wasserstein distance
                - self.time_dict: Dictionary of time measurements
                - type_error_stats: Dictionary of type error statistics
        """
        self.time_dict = defaultdict(list)
        HT_CI_list = []
        HT_align_list = []
        num_instances_list = []
        KS_statistic_list = []
        Wasserstein_distance_list = []
        type_error_counts = {}

        for num_sample in range(self.args.num_samples):
            self.args.logger.info(f"\n"+"="*60)
            self.args.logger.info(f"Running sample {num_sample + 1} / {self.args.num_samples}")
            (
                HT_align,
                HT_CI,
                num_instances,
                KS_statistic,
                Wasserstein_distance,
                decisions,  
            ) = self._run_single_sample(graph, num_sample)

            if decisions == None: # sampling and extraction time exceeds stop_time
                return None, None, None, None, None, None, None, None, None

            HT_CI_list.append(HT_CI)
            HT_align_list.append(HT_align)
            num_instances_list.append(num_instances)
            KS_statistic_list.append(KS_statistic)
            Wasserstein_distance_list.append(Wasserstein_distance)

            if decisions != {}:
                for key, decision in decisions.items():
                    if key not in type_error_counts:
                        type_error_counts[key] = {
                            "c": decision["c"],
                            "gt_reject": decision["gt_reject"],
                            "reject_count": 0,
                        }
                    if decision["sample_reject"] is not None and decision["sample_reject"]:
                        type_error_counts[key]["reject_count"] += 1

        # compute the number of nan in HT_CI_list, should be the same as the number of instances for which sample_reject is None
        HT_CI_nan_list = [1 if np.isnan(HT_CI) else 0 for HT_CI in HT_CI_list]

        # Aggregate across all fac/op by GT decision
        type_error_stats = {
            "gt_accept": {"avg_type_I": None, "count": 0},
            "gt_reject": {"avg_power": None, "avg_type_II": None, "count": 0},
        }

        type_I_rates = []
        power_rates = []
        for info in type_error_counts.values():
            reject_rate = info["reject_count"] / max(self.args.num_samples, 1)
            if info["gt_reject"]:
                power_rates.append(reject_rate)
            else:
                type_I_rates.append(reject_rate)

        if type_I_rates:
            type_error_stats["gt_accept"]["avg_type_I"] = float(np.mean(type_I_rates))
            type_error_stats["gt_accept"]["count"] = len(type_I_rates)
        if power_rates:
            avg_power = float(np.mean(power_rates))
            type_error_stats["gt_reject"]["avg_power"] = avg_power
            type_error_stats["gt_reject"]["avg_type_II"] = 1 - avg_power
            type_error_stats["gt_reject"]["count"] = len(power_rates)

        return (
            np.mean(HT_align_list),
            np.nanmean(HT_CI_list),  # without nan - uses nanmean to exclude NaN values
            sum(HT_CI_nan_list),
            np.mean(num_instances_list),
            # number of 0 in num_instances_list
            sum([1 if num_instances == 0 else 0 for num_instances in num_instances_list]),
            np.nanmean(KS_statistic_list),
            np.nanmean(Wasserstein_distance_list),
            self.time_dict,
            type_error_stats,
        )
