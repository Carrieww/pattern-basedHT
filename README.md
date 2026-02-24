# GHT Subgraph

A toolkit for **graph sampling** and **hypothesis testing** on attributed graphs. It samples subgraphs from a large graph using various methods, extracts pattern instances (e.g., paths, edges, nodes), and evaluates how well the sample supports a given hypothesis (e.g., one-sample t-test on an attribute).

## Requirements

- Python 3.x
- Dependencies in `requirements.txt`:
  - `torch`, `scipy`, `pandas`, `networkx`, `littleballoffur`, `matplotlib`

Install:

```bash
pip install -r requirements.txt
```

## Quick Start

Run the pipeline with defaults (citation dataset, default hypothesis pattern, multiple sampling methods):

```bash
python main.py
```

## Main Options

| Option | Description | Default |
|--------|-------------|---------|
| `--dataset` | Dataset: `citation`, `yelp`, or `movielens` | `citation` |
| `--sampling_methods` | One or more sampling methods (see below) | Several methods including SIS, PHASE_OPT, SRW, etc. |
| `--sampling_percent` | Sampling proportions (e.g. node fraction) | `[0.1, 0.2, 0.4, 0.6, 0.8, 1, 2, 3]` |
| `--num_samples` | Number of samples per run | `30` |
| `--stop_time` | Max time (seconds) per sampling ratio before stopping | `300` |
| `--hypothesis_pattern` | Hypothesis pattern dict (see Config) | Citation path-3 pattern |
| `--output_folder` | Folder for result logs and outputs | `results` |
| `--seed` | Random seed | `2026` |

### Example: single method and dataset

```bash
python main.py --dataset citation --sampling_methods SRW --sampling_percent 0.1 0.5 1
```

### Example: custom hypothesis pattern

Pass a JSON-like hypothesis pattern (e.g. via a wrapper script or shell quoting). The pattern defines:

- **type**: `edge`, `node`, `path`, or `subgraph`
- **pattern**: structure (nodes, edges, labels, attributes)
- **target**: which node/edge attribute to test (e.g. `n_citation`)
- **test**: e.g. `{"type": "one-sample t-test", "agg": "mean"}`

See `config.py` (`--hypothesis_pattern` default) and `pattern.txt` for the exact schema.

## Supported Sampling Methods

- **Graph-level**: RNNS, SRW, ShortestPathS, MHRWS, CommunitySES, CNARW, FFS, SBS, FrontierS, NBRW, RW_Starter, RNS, DBS, PRBS, RES, RNES, RES_Induction, PHASE_OPT, SIS  
- **Instance-level**: VF2-UniformSampler  

List is in `main.py` (`SUPPORTED_SAMPLING_METHODS`) and `config.py` (choices for `--sampling_methods`).

## Data

- Graphs are loaded from **`datasets/<dataset>/`** (e.g. `datasets/citation/`).
- Dataset-specific loaders live in **`dataprep/`** (e.g. `citation_prep.py`, `yelp_prep.py`, `movielens_prep.py`). Prepare your graph (e.g. as a NetworkX pickle or via the prep scripts) according to the loader for that dataset.
- Ground-truth attribute lists can be cached in **`datasets/meta.json`** so later runs can skip full graph extraction.

## Output

- Results and logs are written under **`results/`** (or `--output_folder`), in timestamped run directories.
- Each run produces log files and result files (e.g. `.log`, `.txt`) with accuracy, confidence intervals, instance counts, and timing for each sampling method and ratio.

## Project Layout

- **`main.py`** — Entry point: load graph, compute or load ground truth, run sampling + hypothesis testing for each method/ratio.
- **`config.py`** — CLI arguments and default hypothesis pattern.
- **`pipeline.py`** — `HypothesisTestingPipeline`: sampling → instance extraction → attribute extraction → hypothesis testing.
- **`instance_extraction.py`** — Extract pattern instances (paths, edges, nodes, subgraphs) and their attributes.
- **`hypothesis_testing.py`** — One-sample t-test and related statistics.
- **`samplers/`** — Graph samplers (e.g. PHASE_OPT, SIS, and wrappers around `littleballoffur`).
- **`dataprep/`** — Dataset loading and preprocessing.
- **`utils/`** — Logging, dataloader, device/seed setup.

## Visualization

- **`visualization.py`** — Script to plot time vs. accuracy (or similar) from the saved results.
