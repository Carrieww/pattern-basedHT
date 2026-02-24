"""
Logging utilities for GraphHT.

This module provides a Logger class for managing logging configuration,
result reporting, and file output.
"""

import logging
import os


class Logger:
    """
    Logger class for GraphHT experiments.

    Handles logging configuration, result reporting, and file output.
    """

    def __init__(self, args):
        """
        Initialize the logger with configuration from args.

        Args:
            args: Arguments object containing experiment configuration
        """
        self.args = args
        self.logger = None
        self.log_folder_path = None
        self.log_filepath = None
        self._setup_logger()

    def _setup_logger(self):
        """Set up logging configuration and create log directories."""
        assert (
            len(self.args.hypothesis_pattern) == 1
        ), "We only support one hypothesis pattern (length == 1)."

        # Set up log folder path with timestamp (no sampling method in folder name)
        folder_name = f"{self.args.condition_name}_{self.args.exp_start_time.strftime('%Y%m%d_%H%M%S')}"
        self.log_folder_path = os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "..",
            self.args.output_folder,
            folder_name,
        )
        self.log_folder_path = os.path.normpath(self.log_folder_path)

        # Set up log file path (no sampling method in file name)
        self.log_filepath = os.path.join(
            self.log_folder_path,
            f"{self.args.condition_name}.log",
        )

        # Create log directory if it doesn't exist
        if not os.path.exists(self.log_folder_path):
            os.makedirs(self.log_folder_path)

        # Configure logging
        logging.basicConfig(
            filename=self.log_filepath,
            format="%(asctime)s %(message)s",
            filemode="w",
        )

        # Create logger instance
        self.logger = logging.getLogger()
        self.logger.setLevel(logging.INFO)

        # Store logger in args for backward compatibility
        self.args.logger = self.logger
        self.args.log_filepath = self.log_filepath
        self.args.log_folderPath = self.log_folder_path

    def log_global_info(self):
        """Log global experiment information."""
        self.logger.info(f"Dataset: {self.args.dataset}, Seed: {self.args.seed}")
        # self.logger.info(f"Sampling Ratio: {self.args.sampling_percent}")
        self.logger.info(f"Hypothesis pattern: {self.args.hypothesis_pattern}")
        self.logger.info(f"Aggregation Method: {self.args.agg}")
        self.logger.info(self.args)
        self.logger.info(f"=========== Start Running ===========")

    def log_hypothesis_test(self, t_stat, p_value, H0, **kwargs):
        """
        Log hypothesis testing results.

        Args:
            t_stat: Test statistic value
            p_value: P-value
            H0: Null hypothesis statement
            **kwargs: Additional arguments (twoSides or oneSide)
        """
        self.logger.info("")
        self.logger.info("[Hypothesis Testing Results]")

        if self.args.HTtype == "one-sample":
            assert len(kwargs) == 1, "Only one kwargs is allowed! eg twoSide or oneSide"
            for key, value in kwargs.items():
                if key == "twoSides":
                    self.logger.info(f"H0: {H0} == {self.args.ground_truth}.")
                    self.logger.info(f"H1: {H0} != {self.args.ground_truth}.")
                elif key == "oneSide":
                    if value == "lower":
                        self.logger.info(f"H0: {H0} = {self.args.popmean_lower}.")
                        self.logger.info(f"H1: {H0} > {self.args.popmean_lower}.")
                    elif value == "higher":
                        self.logger.info(f"H0: {H0} = {self.args.popmean_higher}.")
                        self.logger.info(f"H1: {H0} < {self.args.popmean_higher}.")
                    else:
                        raise Exception(f"Sorry, we don't support {value} for {key}.")
                else:
                    raise Exception(f"Sorry, we don't support {key}.")
        else:
            self.logger.info(f"H0: {H0}.")

        self.logger.info(f"T-statistic value: {t_stat}, P-value: {p_value}.")
        if p_value < 0.05:
            self.logger.info(
                "The test is significant, we shall reject the null hypothesis."
            )
        else:
            self.logger.info(
                "The test is NOT significant, we shall accept the null hypothesis."
            )

    def save_results(self, results):
        """
        Save and report hypothesis testing results.

        Outputs results to:
        1. Console (stdout)
        2. Log file (via logger)
        3. Text file (.txt format, tab-separated)

        Results format: {sampling_method: {ratio: [results]}}
        """
        headers = [
            "Sampling Method",
            "Sampling Ratio",
            "Confidence Interval",
            "Number of Nan CI (0 instances)",
            "Accuracy",
            "Number of Instances",
            "Number of Times that 0 Instance is Sampled",
            "KS Statistic",
            "Wasserstein Distance",
            "GT Accept Avg Type I",
            "GT Accept Count",
            "GT Reject Avg Power",
            "GT Reject Avg Type II",
            "GT Reject Count",
            "Total Time (s)",
            "Sampling Time (s)",
            "Extraction Time (s)",
        ]

        # Print headers
        header_format = " | ".join([header.title().ljust(25) for header in headers])
        print(header_format)
        self.logger.info(header_format)

        # Generate txt file path by replacing .log with .txt
        txt_filepath = self.log_filepath.replace(".log", ".txt")
        with open(txt_filepath, "w") as file:
            file.write(
                "Sampling Method\tSampling Ratio\tConfidence Interval\tNumber of Nan CI (0 instances)\tAccuracy\tNumber of Instances\tNumber of Times that 0 Instance is Sampled\tKS Statistic\tWasserstein Distance\tGT Accept Avg Type I\tGT Accept Count\tGT Reject Avg Power\tGT Reject Avg Type II\tGT Reject Count\tTotal Time (s)\tSampling Time (s)\tExtraction Time (s)\n"
            )

        # Process results: {sampling_method: {ratio: [results]}}
        type_error_results = getattr(self.args, "type_error_results", {})
        for sampling_method, method_results in results.items():
            for ratio, value in method_results.items():
                (
                    HT_CI,
                    HT_CI_nan,
                    HT_accuracy,
                    num_instances,
                    num_0_instances,
                    KS_statistic,
                    Wasserstein_distance,
                    total_time,
                    sampling_time,
                    extraction_time,
                ) = value

                type_stats = (
                    type_error_results.get(sampling_method, {}).get(ratio, {})
                    if isinstance(type_error_results, dict)
                    else {}
                )
                gt_accept = type_stats.get("gt_accept", {})
                gt_reject = type_stats.get("gt_reject", {})

                avg_type_I = (
                    f"{gt_accept.get('avg_type_I'):.4f}"
                    if gt_accept.get("avg_type_I") is not None
                    else "/"
                )
                accept_count = gt_accept.get("count", 0)

                avg_power = (
                    f"{gt_reject.get('avg_power'):.4f}"
                    if gt_reject.get("avg_power") is not None
                    else "/"
                )
                avg_type_II = (
                    f"{gt_reject.get('avg_type_II'):.4f}"
                    if gt_reject.get("avg_type_II") is not None
                    else "/"
                )
                reject_count = gt_reject.get("count", 0)

                # Print the results
                result_format = (
                    f"{sampling_method}".ljust(25)
                    + f"{ratio:.2f}".ljust(25)
                    + f"{HT_CI:.4f}".ljust(25)
                    + f"{HT_CI_nan:.2f}".ljust(25)
                    + f"{HT_accuracy:.2f}".ljust(25)
                    + f"{num_instances:.2f}".ljust(25)
                    + f"{num_0_instances:.2f}".ljust(25)
                    + f"{KS_statistic:.4f}".ljust(25)
                    + f"{Wasserstein_distance:.4f}".ljust(25)
                    + f"{avg_type_I}".ljust(25)
                    + f"{accept_count}".ljust(25)
                    + f"{avg_power}".ljust(25)
                    + f"{avg_type_II}".ljust(25)
                    + f"{reject_count}".ljust(25)
                    + f"{total_time:.4f}".ljust(25)
                    + f"{sampling_time:.4f}".ljust(25)
                    + f"{extraction_time:.4f}".ljust(25)
                )
                print(result_format)
                self.logger.info(result_format)

                # Write to text file
                with open(txt_filepath, "a") as file:
                    file.write(
                        f"{sampling_method}\t{ratio:.2f}\t{HT_CI:.4f}\t{HT_CI_nan:.2f}\t{HT_accuracy:.2f}\t{num_instances:.2f}\t{num_0_instances:.2f}\t{KS_statistic:.4f}\t{Wasserstein_distance:.4f}\t{avg_type_I}\t{accept_count}\t{avg_power}\t{avg_type_II}\t{reject_count}\t{total_time:.4f}\t{sampling_time:.4f}\t{extraction_time:.4f}\n"
                    )

        self.logger.info(
            f"All hypothesis testing for ratio list {self.args.sampling_ratio} and plotting is finished!"
        )

    def save_type_errors(self, type_error_results):
        """
        Save Type I error, power, and Type II error results.

        Args:
            type_error_results: Dict with format
                {sampling_method: {ratio: {(fac, op): {c, gt_reject, type_I, power, type_II}}}}
        """
        headers = [
            "Sampling Method",
            "Sampling Ratio",
            "GT Accept Avg Type I",
            "GT Accept Count",
            "GT Reject Avg Power",
            "GT Reject Avg Type II",
            "GT Reject Count",
        ]

        header_format = " | ".join([header.title().ljust(18) for header in headers])
        self.logger.info(header_format)

        txt_filepath = self.log_filepath.replace(".log", "_type_errors.txt")
        with open(txt_filepath, "w") as file:
            file.write(
                "Sampling Method\tSampling Ratio\tGT Accept Avg Type I\tGT Accept Count\tGT Reject Avg Power\tGT Reject Avg Type II\tGT Reject Count\n"
            )

        for sampling_method, ratio_results in type_error_results.items():
            for ratio, stats in ratio_results.items():
                gt_accept = stats.get("gt_accept", {})
                gt_reject = stats.get("gt_reject", {})

                avg_type_I = (
                    f"{gt_accept.get('avg_type_I'):.4f}"
                    if gt_accept.get("avg_type_I") is not None
                    else "/"
                )
                accept_count = gt_accept.get("count", 0)

                avg_power = (
                    f"{gt_reject.get('avg_power'):.4f}"
                    if gt_reject.get("avg_power") is not None
                    else "/"
                )
                avg_type_II = (
                    f"{gt_reject.get('avg_type_II'):.4f}"
                    if gt_reject.get("avg_type_II") is not None
                    else "/"
                )
                reject_count = gt_reject.get("count", 0)

                result_format = (
                    f"{sampling_method}".ljust(18)
                    + f"{ratio:.2f}".ljust(18)
                    + f"{avg_type_I}".ljust(22)
                    + f"{accept_count}".ljust(18)
                    + f"{avg_power}".ljust(22)
                    + f"{avg_type_II}".ljust(22)
                    + f"{reject_count}".ljust(18)
                )
                self.logger.info(result_format)
                with open(txt_filepath, "a") as file:
                    file.write(
                        f"{sampling_method}\t{ratio:.2f}\t{avg_type_I}\t{accept_count}\t{avg_power}\t{avg_type_II}\t{reject_count}\n"
                    )

        self.logger.info("Type I/II error results saved.")
