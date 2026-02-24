import numpy as np
from scipy import stats


def hypothesis_testing(args, attribute_l, is_ground_truth=False, return_decisions=False):
    """
    Perform hypothesis testing on a list of attribute values.

    Args:
        args: Arguments containing hypothesis pattern and testing configuration
        attribute_l: list of attribute values
        is_ground_truth: Whether we are obtaining ground truth or sampling result (need to vary c and comparison operator)

    Returns:
        HT_align, HT_CI, decisions
    """
    test_config = args.hypothesis_pattern[args.condition_name]["test"]
    agg = test_config["agg"]
    type = test_config["type"]

    if is_ground_truth:
        if agg == "mean":
            args.GT_agg = np.mean(attribute_l)
            args.GT_agg_l = attribute_l
        else:
            raise ValueError(f"Unsupported aggregation method: {agg}")
        return (None, None)
    else:
        if agg == "mean":
            S_agg = np.mean(attribute_l)

            args.logger.info(
                f"HT: The aggregated value of sampling result is {S_agg:.4f}, compared to ground truth {args.GT_agg:.4f}."
            )
            args.logger.info(f"Sample size is {len(attribute_l)}")

    HT_align_l = []
    HT_CI_l = []
    HT_p_value_l = []
    decisions = {}
    for fac in args.fac_list:
        for H1_op in ["greater", "less"]:
            if type == "one-sample t-test":
                c_times_GT = args.GT_agg * fac

                (
                    _,
                    _,
                    GT_rejectH0,
                    _,
                    _,
                ) = one_sample_t_test(
                    args.GT_agg_l, c_times_GT, H1_op, alpha=args.alpha
                )

                _, S_p_value, S_rejectH0, S_CI_lower, S_CI_upper = one_sample_t_test(
                    attribute_l, c_times_GT, H1_op, alpha=args.alpha
                )

                decisions[(float(fac), H1_op)] = {
                    "c": float(c_times_GT),
                    "gt_reject": bool(GT_rejectH0),
                    "sample_reject": bool(S_rejectH0) if not np.isnan(S_p_value) else None,
                }

                HT_align_l.append(int(GT_rejectH0 == S_rejectH0))
                HT_CI_l.append(S_CI_upper - S_CI_lower)
                HT_p_value_l.append(S_p_value)

    if return_decisions:
        return np.mean(HT_align_l), np.mean(HT_CI_l), decisions

    return np.mean(HT_align_l), np.mean(HT_CI_l), decisions


def one_sample_t_test(l, c, alternative, alpha=0.05):
    t_stat, p_value = stats.ttest_1samp(l, popmean=c, alternative=alternative)
    CI_lower, CI_upper = stats.t.interval(
        confidence=1 - alpha,
        df=len(l) - 1,
        loc=np.nanmean(l),
        scale=stats.sem(l),
    )
    if np.isnan(p_value):
        return np.nan, np.nan, np.nan, np.nan, np.nan

    rejectH0 = p_value < alpha
    return t_stat, p_value, rejectH0, CI_lower, CI_upper
