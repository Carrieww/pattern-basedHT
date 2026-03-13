import numpy as np
from scipy import stats
import time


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

    time_HT_start = time.time()
    HT_align_l = []
    HT_CI_l = []
    HT_p_value_l = []
    decisions = {}

    if type == "one-sample t-test":
        # GT summary stats are fixed for the whole run; compute once and store in args
        gt_id = id(args.GT_agg_l)
        if getattr(args, "_gt_stats", None) is None or args._gt_stats.get("_id") != gt_id:
            gt_arr = np.asarray(args.GT_agg_l, dtype=float)
            gt_n = int(np.sum(~np.isnan(gt_arr)))
            gt_df = gt_n - 1 if gt_n >= 2 else 0
            gt_mean = float(np.nanmean(gt_arr)) if gt_n >= 1 else np.nan
            gt_sem = float(stats.sem(gt_arr, nan_policy="omit")) if gt_n >= 2 else np.nan
            args._gt_stats = {"mean": gt_mean, "sem": gt_sem, "df": gt_df, "n": gt_n, "_id": gt_id}
        gt_mean = args._gt_stats["mean"]
        gt_sem = args._gt_stats["sem"]
        gt_df = args._gt_stats["df"]

        # Sample summary stats recompute each call (attribute_l changes per sampling method/ratio)
        s_arr = np.asarray(attribute_l, dtype=float)
        s_n = np.sum(~np.isnan(s_arr))
        s_df = s_n - 1 if s_n >= 2 else 0
        s_mean = np.nanmean(s_arr) if s_n >= 1 else np.nan
        s_sem = stats.sem(s_arr, nan_policy="omit") if s_n >= 2 else np.nan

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
                ) = _one_sample_t_test_from_stats(
                    gt_mean, gt_sem, gt_df, c_times_GT, H1_op, alpha=args.alpha
                )

                _, S_p_value, S_rejectH0, S_CI_lower, S_CI_upper = _one_sample_t_test_from_stats(
                    s_mean, s_sem, s_df, c_times_GT, H1_op, alpha=args.alpha
                )

                decisions[(float(fac), H1_op)] = {
                    "c": float(c_times_GT),
                    "gt_reject": bool(GT_rejectH0),
                    "sample_reject": bool(S_rejectH0) if not np.isnan(S_p_value) else None,
                }

                HT_align_l.append(int(GT_rejectH0 == S_rejectH0))
                HT_CI_l.append(S_CI_upper - S_CI_lower)
                HT_p_value_l.append(S_p_value)
    
    args.logger.info(f"Time for hypothesis testing: {time.time() - time_HT_start:.4f} seconds.")

    if return_decisions:
        return np.mean(HT_align_l), np.mean(HT_CI_l), decisions

    return np.mean(HT_align_l), np.mean(HT_CI_l)


# def one_sample_t_test(l, c, alternative, alpha=0.05):
#     """One-sample t-test; compute mean and sem once and reuse for t-stat and CI."""
#     arr = np.asarray(l, dtype=float)
#     n = np.sum(~np.isnan(arr))
#     if n < 2:
#         return np.nan, np.nan, np.nan, np.nan, np.nan
#     mean = np.nanmean(arr)
#     sem = stats.sem(arr, nan_policy="omit")
#     if sem <= 0 or not np.isfinite(sem):
#         return np.nan, np.nan, np.nan, np.nan, np.nan
#     df = n - 1
#     return _one_sample_t_test_from_stats(mean, sem, df, c, alternative, alpha)


def _one_sample_t_test_from_stats(mean, sem, df, c, alternative, alpha=0.05):
    """One-sample t-test from precomputed mean, sem, df. Returns (t_stat, p_value, rejectH0, CI_lower, CI_upper)."""
    if df < 1 or sem <= 0 or not np.isfinite(sem) or not np.isfinite(mean):
        return np.nan, np.nan, np.nan, np.nan, np.nan
    t_stat = (mean - c) / sem
    if alternative == "greater":
        p_value = stats.t.sf(t_stat, df)
    elif alternative == "less":
        p_value = stats.t.cdf(t_stat, df)
    else:
        p_value = 2 * np.minimum(stats.t.cdf(t_stat, df), stats.t.sf(t_stat, df))
    CI_lower, CI_upper = stats.t.interval(confidence=1 - alpha, df=df, loc=mean, scale=sem)
    if np.isnan(p_value):
        return np.nan, np.nan, np.nan, np.nan, np.nan
    rejectH0 = p_value < alpha
    return t_stat, p_value, rejectH0, CI_lower, CI_upper
