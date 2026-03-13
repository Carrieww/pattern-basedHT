import argparse
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Global style (aligned with Accuracy vs Time plot, applied to all plots)
# ---------------------------------------------------------------------------
STYLE = {
    "figsize": (8, 4),
    "dpi": 300,
    "linewidth": 3,
    "line_alpha": 0.2,
    "marker_size": 150,
    "marker_size_hollow": 70,
    "marker_size_star_overlay": 150,
    "axis_label_fontsize": 16,
    "axis_label_fontweight": "bold",
    "tick_labelsize": 14,
    "legend_fontsize": 14,
    "threshold_linewidth": 1,
    "title_fontweight": "bold",
}

NUM_NODES = 1623013

# Methods and markers (order determines color/marker assignment)
METHODS = ["SIS", "PHASE_OPT", "SBS", "MHRWS", "RW_Starter"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "H"]
METHOD_COLORS = {
    "SIS": "#C10020",
    "PHASE_OPT": "#A68DD7",
    "SBS": "#817066",
    "MHRWS": "#007D34",
    "RW_Starter": "#FFB300",
}
METHOD_DISPLAY_NAMES = {"SIS": "AntS"}  # legend label: SIS -> AntS


def _apply_axis_style(ax):
    """Apply global tick label size to ax."""
    ax.tick_params(axis="both", labelsize=STYLE["tick_labelsize"])


def _apply_labels_style(ax, xlabel=None, ylabel=None):
    """Set x/y labels with global style."""
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=STYLE["axis_label_fontsize"], fontweight=STYLE["axis_label_fontweight"])
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=STYLE["axis_label_fontsize"], fontweight=STYLE["axis_label_fontweight"])


def plot_accuracy_vs_sampling_ratio(df, save_folder, pattern_name, percent_ticks):
    """Accuracy vs Sampling Ratio (line plot, with threshold)."""
    fig, ax = plt.subplots(figsize=STYLE["figsize"])
    for idx, method in enumerate(METHODS):
        sub = df[df["Sampling Method"] == method].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("Percent")
        color = METHOD_COLORS.get(method, f"C{idx % 10}")
        ax.plot(
            sub["Percent"].values,
            sub["Accuracy"].values,
            color=color,
            marker=MARKERS[idx % len(MARKERS)],
            linewidth=2,
            alpha=1,
            markersize=12,
        )
    ax.axhline(y=0.9, color="gray", linestyle="--", linewidth=STYLE["threshold_linewidth"], label="Threshold (0.9)")
    max_pct = df["Percent"].max()
    ax.set_xlim(0, max_pct * 1.02)
    ticks = [p for p in percent_ticks if p <= max_pct*1.02]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(p)}" if p == int(p) else f"{p}" for p in ticks], fontsize=10, rotation=45)
    _apply_labels_style(ax, "Sampling Ratio (%)", "Accuracy")
    # ax.set_title(f"{pattern_name}: Accuracy vs Sampling Ratio", fontweight=STYLE["title_fontweight"])
    ax.grid(False)
    handles = [
        Line2D([0], [0], color=METHOD_COLORS.get(m, f"C{i % 10}"), linewidth=1.5, marker=MARKERS[i % len(MARKERS)], markersize=8, label=METHOD_DISPLAY_NAMES.get(m, m))
        for i, m in enumerate(METHODS) if not df[df["Sampling Method"] == m].empty
    ]
    ax.legend(handles=handles, fontsize=STYLE["legend_fontsize"])
    _apply_axis_style(ax)
    ax.tick_params(axis="x", labelsize=10)
    plt.tight_layout()
    out = f"{save_folder}/{pattern_name}_accuracy_vs_sampling_ratio.png"
    plt.savefig(out, dpi=STYLE["dpi"], bbox_inches="tight")
    plt.close()
    return out


def plot_yield_vs_sampling_ratio(df, save_folder, pattern_name, percent_ticks):
    """Yield (Number of Instances) vs Sampling Ratio (line plot, grid)."""
    fig, ax = plt.subplots(figsize=STYLE["figsize"])
    for idx, method in enumerate(METHODS):
        sub = df[df["Sampling Method"] == method].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("Percent")
        color = METHOD_COLORS.get(method, f"C{idx % 10}")
        ax.plot(
            sub["Percent"].values,
            sub["Number of Instances"].values,
            color=color,
            marker=MARKERS[idx % len(MARKERS)],
            linewidth=2,
            alpha=1,
            markersize=12,
        )
    max_pct = df["Percent"].max()
    ax.set_xlim(0, max_pct * 1.02)
    ticks = [p for p in percent_ticks if p <= max_pct*1.02]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(p)}" if p == int(p) else f"{p}" for p in ticks], fontsize=10, rotation=45)
    _apply_labels_style(ax, "Sampling Ratio (%)", "Number of Instances")
    # ax.set_title(f"{pattern_name}: Yield vs Sampling Ratio", fontweight=STYLE["title_fontweight"])
    ax.grid(False)
    handles = [
        Line2D([0], [0], color=METHOD_COLORS.get(m, f"C{i % 10}"), linewidth=1.5, marker=MARKERS[i % len(MARKERS)], markersize=8, label=METHOD_DISPLAY_NAMES.get(m, m))
        for i, m in enumerate(METHODS) if not df[df["Sampling Method"] == m].empty
    ]
    ax.legend(handles=handles, fontsize=STYLE["legend_fontsize"])
    _apply_axis_style(ax)
    ax.tick_params(axis="x", labelsize=10)
    plt.tight_layout()
    out = f"{save_folder}/{pattern_name}_num_instances_vs_sampling_ratio.png"
    plt.savefig(out, dpi=STYLE["dpi"], bbox_inches="tight")
    plt.close()
    return out


def plot_num_instances_vs_accuracy(df, save_folder, pattern_name):
    """Number of Instances vs Accuracy (scatter, threshold). Light shade below AntS (SIS) trajectory."""
    fig, ax = plt.subplots(figsize=STYLE["figsize"])
    # Light shaded region below AntS (SIS) trajectory
    # sub_sis = df[df["Sampling Method"] == "SIS"].copy()
    # if not sub_sis.empty:
    #     sub_sis = sub_sis.sort_values("Number of Instances")
    #     x_sis = sub_sis["Number of Instances"].values
    #     y_sis = sub_sis["Accuracy"].values
    #     ax.fill_between(
    #         x_sis, 0, y_sis,
    #         color=METHOD_COLORS["SIS"], alpha=0.08,linewidth=0, zorder=0,
    #     )

    for idx, method in enumerate(METHODS):
        sub = df[df["Sampling Method"] == method].copy()
        if sub.empty:
            continue
        color = METHOD_COLORS.get(method, f"C{idx % 10}")
        ax.scatter(
            sub["Number of Instances"].values,
            sub["Accuracy"].values,
            marker=MARKERS[idx % len(MARKERS)],
            s=STYLE["marker_size"],
            c=color,
            alpha=0.8,
            zorder=1,
        )
    ax.axhline(y=0.9, color="gray", linestyle="--", linewidth=STYLE["threshold_linewidth"], label="Threshold (0.9)")
    _apply_labels_style(ax, "Number of Instances", "Accuracy")
    # ax.set_title(f"{pattern_name}: Number of Instances vs Accuracy", fontweight=STYLE["title_fontweight"])
    ax.grid(False)
    handles = [
        Line2D([0], [0], marker=MARKERS[i % len(MARKERS)], color="w", markerfacecolor=METHOD_COLORS.get(m, f"C{i % 10}"), markersize=10, label=METHOD_DISPLAY_NAMES.get(m, m))
        for i, m in enumerate(METHODS) if not df[df["Sampling Method"] == m].empty
    ]
    ax.legend(handles=handles, fontsize=STYLE["legend_fontsize"])
    _apply_axis_style(ax)
    plt.tight_layout()
    out = f"{save_folder}/{pattern_name}_num_instances_vs_accuracy.png"
    plt.savefig(out, dpi=STYLE["dpi"], bbox_inches="tight")
    plt.close()
    return out


def plot_accuracy_vs_time(df, save_folder, pattern_name, exact_enumeration_time=None):
    """Accuracy vs Time (Sampling + Extraction): thin transparent lines, large markers,
    hollow markers for time > 100s, hollow overlay for accuracy > 0.9.
    If exact_enumeration_time is set, adds a point (time, 1.0) for full enumeration.
    """
    time_col = "Time (Sampling + Extraction) (s)"
    df = df.copy()
    df[time_col] = df["Sampling Time (s)"].astype(float) + df["Extraction Time (s)"].astype(float)

    fig, ax = plt.subplots(figsize=STYLE["figsize"])
    for idx, method in enumerate(METHODS):
        sub = df[df["Sampling Method"] == method].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(time_col)
        x = sub[time_col].values
        y = sub["Accuracy"].values
        color = METHOD_COLORS.get(method, f"C{idx % 10}")
        marker = MARKERS[idx % len(MARKERS)]
        ax.plot(x, y, color=color, linewidth=STYLE["linewidth"], alpha=STYLE["line_alpha"], zorder=1)
        mask_hollow_t = x > 100
        mask_filled = ~mask_hollow_t
        if np.any(mask_filled):
            ax.scatter(
                x[mask_filled], y[mask_filled],
                marker=marker, s=STYLE["marker_size"], c=color, alpha=1.0, zorder=2,
            )
        if np.any(mask_hollow_t):
            ax.scatter(
                x[mask_hollow_t], y[mask_hollow_t],
                marker=marker, s=STYLE["marker_size_hollow"], facecolors="white", edgecolors=color, linewidths=1.5, zorder=2,
            )
        mask_star = y > 0.9
        if np.any(mask_star):
            ax.scatter(
                x[mask_star], y[mask_star],
                marker=marker, s=STYLE["marker_size_star_overlay"], facecolors="white", edgecolors=color, linewidths=2, zorder=3,
            )
    if exact_enumeration_time is not None:
        ax.scatter(
            [exact_enumeration_time],
            [1.0],
            marker="*",
            s=STYLE["marker_size_star_overlay"] * 1.2,
            c="black",
            edgecolors="black",
            linewidths=1.5,
            zorder=4,
            label="Full enumeration",
        )
    ax.axhline(y=0.9, color="gray", linestyle="--", linewidth=STYLE["threshold_linewidth"], zorder=0)
    ax.grid(False)
    _apply_labels_style(ax, "Time (s)", "Accuracy")
    handles = [
        Line2D([0], [0], color=METHOD_COLORS.get(m, f"C{i % 10}"), linewidth=1.5, marker=MARKERS[i % len(MARKERS)], markersize=8, label=METHOD_DISPLAY_NAMES.get(m, m))
        for i, m in enumerate(METHODS) if not df[df["Sampling Method"] == m].empty
    ]
    if exact_enumeration_time is not None:
        handles.append(
            Line2D([0], [0], marker="*", color="w", markerfacecolor="black", markersize=12, label="Full enumeration")
        )
    ax.legend(handles=handles, fontsize=STYLE["legend_fontsize"])
    _apply_axis_style(ax)
    plt.tight_layout()
    out = f"{save_folder}/{pattern_name}_accuracy_vs_time.png"
    plt.savefig(out, dpi=STYLE["dpi"], bbox_inches="tight")
    plt.close()
    return out


# ---------------------------------------------------------------------------
# Main: traverse folder for .txt files, run all plots per file
# ---------------------------------------------------------------------------
# DEFAULT_PERCENTS = [1, 3] + list(range(5, 101, 5))


def run_plots_for_txt(txt_path, percents=None, exact_enumeration_time=None) -> None:
    """Load one .txt result file, generate all four plots in its folder. txt_path can be str or Path."""
    if percents is None:
        raise ValueError("percents is required")
    txt_path = Path(txt_path)
    save_folder = str(txt_path.parent)
    pattern_name = txt_path.stem
    df = pd.read_csv(txt_path, sep="\t")
    df = df[df["Sampling Method"].isin(METHODS)]
    if df.empty:
        print(f"  Skip {txt_path}: no data for selected methods")
        return
    # For each sampler, keep rows up to and including the first where (sampling + extraction) time > 100s
    df["Time_sum"] = df["Sampling Time (s)"].astype(float) + df["Extraction Time (s)"].astype(float)
    rows_list = []
    for method in METHODS:
        sub = df[df["Sampling Method"] == method].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("Sampling Ratio")
        over = (sub["Time_sum"] > 100).values
        if np.any(over):
            first_over_i = int(np.argmax(over))
            sub = sub.iloc[: first_over_i + 1]
        rows_list.append(sub)
    df = pd.concat(rows_list, ignore_index=True)

    df["Percent"] = (df["Sampling Ratio"] / NUM_NODES) * 100
    percent_ticks = np.array(percents)

    plot_accuracy_vs_sampling_ratio(df.copy(), save_folder, pattern_name, percent_ticks)
    plot_yield_vs_sampling_ratio(df.copy(), save_folder, pattern_name, percent_ticks)
    plot_num_instances_vs_accuracy(df.copy(), save_folder, pattern_name)
    plot_accuracy_vs_time(df.copy(), save_folder, pattern_name, exact_enumeration_time=exact_enumeration_time)
    print(f"  Plots saved in {save_folder}")


def _parse_percents(s):
    """Parse comma-separated percents into list of floats, e.g. '0.1,1,3,5,10' -> [0.1, 1, 3, 5, 10]."""
    if not s or not s.strip():
        return None
    return [float(x.strip()) for x in s.split(",") if x.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot accuracy/time from result .txt files.")
    parser.add_argument("--txt", type=str, default="results_ANTS_tri3_mh/citation-triangle3_20260309_031027/citation-triangle3.txt", help="Path to a single .txt result file (takes priority over --root)")
    parser.add_argument("--root", type=str, default=None, help="Root directory to search for subdirs containing .txt (used when --txt is not set)")
    parser.add_argument("--percents", type=str, default="0.1, 0.2, 0.4, 0.6, 0.8, 1, 2, 4, 6, 8, 10", help="Comma-separated sampling ratios %% for x-axis, e.g. '1,3,5,10,20,50,100'. Default: 1,3,5,10,...,100")
    parser.add_argument("--exact_enumeration_time", type=float, default=None, help="If set, add a point (time, accuracy=1) for full enumeration on the Accuracy vs Time plot")
    args = parser.parse_args()

    percents = _parse_percents(args.percents) if args.percents else None
    if percents is None:
        raise ValueError("percents is required")

    if args.txt:
        txt_path = Path(args.txt)
        if not txt_path.is_file():
            print(f"Not a file: {txt_path}")
            sys.exit(1)
        print(f"Processing {txt_path}")
        run_plots_for_txt(txt_path, percents, exact_enumeration_time=args.exact_enumeration_time)
    else:
        root = Path(args.root)
        if not root.is_dir():
            print(f"Not a directory: {root}")
            sys.exit(1)
        subdirs = sorted(d for d in root.iterdir() if d.is_dir())
        if not subdirs:
            print(f"No subfolders in {root}")
            sys.exit(0)
        for subdir in subdirs:
            txt_list = sorted(subdir.glob("*.txt"))
            if not txt_list:
                print(f"  Skip {subdir.name}: no .txt file")
                continue
            # Use first .txt per subdir (or could run all; currently one per subdir)
            txt_path = txt_list[0]
            if len(txt_list) > 1:
                print(f"  Using first .txt in {subdir.name}: {txt_path.name}")
            print(f"Processing {txt_path}")
            run_plots_for_txt(txt_path, percents, exact_enumeration_time=args.exact_enumeration_time)
