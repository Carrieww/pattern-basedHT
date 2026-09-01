#!/usr/bin/env python3
"""
Launch RQ3 graph-size scalability jobs on nested DBLP RW subgraphs. 
TOTAL 11 jobs will be launched.

Budget is a fixed 5% of each subgraph. Checkpoints are {1, 5%} only.
Methods:
  path:          AntS + top-5 conventional (PHASE, SBS, FrontierS, RWR, ShortestPathS)
  tailed-square: AntS + top-4 conventional (ShortestPathS, RWR, FrontierS, SBS)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / "bin" / "python3.11"
if not PYTHON.is_file():
    PYTHON = Path(sys.executable)

SUBGRAPH_DIR = ROOT / "datasets" / "citation" / "rw_subgraphs"
SIZES = [200_000] #, 400_000, 600_000, 800_000, 1_000_000, 1_200_000, 1_400_000, 1_600_000]
OUTPUT_ROOT = "RQ3_efficiency_scalability"

PATH_PATTERN = (
    '{"citation-path4": {"type": "path", "pattern": {"nodes": '
    '[{"id": "n0", "label": "author", "attribute": {"author_org": "Peking"}}, '
    '{"id": "n1", "label": "paper", "attribute": {}}, '
    '{"id": "n2", "label": "author", "attribute": {"author_org": "China"}}], '
    '"edges": [{"from": "n1", "to": "n0"}, {"from": "n1", "to": "n2"}]}, '
    '"target": {"node": {"id": "n1", "attribute": "n_citation"}}, '
    '"test": {"type": "one-sample t-test", "agg": "mean"}}}'
)
TAILED_PATTERN = (
    '{"citation-tailed-square": {"type": "tailed_square", "pattern": {"nodes": '
    '[{"id": "n0", "label": "fos", "attribute": {"fos_name": "Combinatorics"}}, '
    '{"id": "n1", "label": "paper", "attribute": {}}, '
    '{"id": "n2", "label": "venue", "attribute": {"venue_type": "J"}}, '
    '{"id": "n3", "label": "paper", "attribute": {}}, '
    '{"id": "n4", "label": "author", "attribute": {"author_org": "Peking"}}], '
    '"edges": [{"from": "n1", "to": "n0"}, {"from": "n1", "to": "n2"}, '
    '{"from": "n3", "to": "n0"}, {"from": "n3", "to": "n2"}, '
    '{"from": "n3", "to": "n4"}]}, '
    '"target": {"node_diff": {"nodes": ["n1", "n3"], "attribute": "n_citation"}}, '
    '"test": {"type": "one-sample t-test", "agg": "mean"}}}'
)

# AntS plus conventional baselines ranked by DBLP 5% accuracy.
PATH_METHODS = [
    "ANTS",
    "PHASE_OPT",
    "SBS",
    "FrontierS",
    "RW_Starter",
    "ShortestPathS",
]
TAILED_METHODS = [
    "ANTS",
    "ShortestPathS",
    "RW_Starter",
    "FrontierS",
    "SBS",
]


@dataclass
class Job:
    name: str
    cmd: list[str]
    env: dict
    log: Path


def has_avg(output_root: str, hypo_tag: str, size: int, method: str) -> bool:
    d = ROOT / output_root / hypo_tag / f"n{size}" / method
    return bool(list(d.glob("**/*_avg.txt")))


def build_jobs(sizes, num_samples: int, seed: str, output_root: str) -> list[Job]:
    jobs: list[Job] = []
    hypos = [
        ("path", "citation-path4", PATH_PATTERN, PATH_METHODS),
        ("tailed_square", "citation-tailed-square", TAILED_PATTERN, TAILED_METHODS),
    ]
    for size in sizes:
        pickle_path = SUBGRAPH_DIR / f"G_{size}.pickle"
        if not pickle_path.is_file():
            raise FileNotFoundError(f"Missing subgraph pickle: {pickle_path}")
        budget = max(1, int(size * 0.05))
        for hypo_tag, condition, pattern, methods in hypos:
            for method in methods:
                out_folder = f"{output_root}/{hypo_tag}/n{size}/{method}"
                log_dir = ROOT / "logs_scalability_graph_size" / hypo_tag / f"n{size}"
                log_dir.mkdir(parents=True, exist_ok=True)
                log = log_dir / f"{method}.log"
                env = os.environ.copy()
                env["INCREMENTAL_FRAC_EARLY"] = "0.05"
                env["INCREMENTAL_STEP_EARLY"] = str(budget)
                env["INCREMENTAL_STEP_LATE"] = str(budget)
                env["MAX_BUDGET_RATIO"] = "0.05"
                cmd = [
                    str(PYTHON),
                    str(ROOT / "main.py"),
                    "--dataset",
                    "citation",
                    "--graph_pickle",
                    str(pickle_path),
                    "--sampling_methods",
                    method,
                    "--output_folder",
                    out_folder,
                    "--num_samples",
                    str(num_samples),
                    "--seed",
                    str(seed),
                    "--sis_frontier_frac",
                    "0.01",
                    "--hypothesis_pattern",
                    pattern,
                ]
                jobs.append(
                    Job(
                        name=f"{hypo_tag}/n{size}/{method}",
                        cmd=cmd,
                        env=env,
                        log=log,
                    )
                )
    return jobs


def run_jobs(jobs: list[Job], max_parallel: int, dry_run: bool) -> None:
    print(f"{len(jobs)} jobs, max_parallel={max_parallel}, python={PYTHON}", flush=True)
    if dry_run:
        for job in jobs:
            print("DRY_RUN", job.name)
            print(" ", " ".join(job.cmd[:8]), "...", flush=True)
        return

    pending = list(jobs)
    running: list[tuple[subprocess.Popen, object, Job]] = []
    n_ok = n_fail = 0

    def reap() -> None:
        nonlocal n_ok, n_fail, running
        still = []
        for proc, logf, job in running:
            rc = proc.poll()
            if rc is None:
                still.append((proc, logf, job))
                continue
            logf.close()
            if rc == 0:
                n_ok += 1
                print(f"[done] {job.name} rc=0  remaining={len(pending)+len(still)}", flush=True)
            else:
                n_fail += 1
                print(f"[FAIL] {job.name} rc={rc} log={job.log}", flush=True)
        running = still

    while pending or running:
        reap()
        while pending and len(running) < max_parallel:
            job = pending.pop(0)
            job.log.parent.mkdir(parents=True, exist_ok=True)
            logf = open(job.log, "w")
            proc = subprocess.Popen(
                job.cmd,
                cwd=str(ROOT),
                stdout=logf,
                stderr=subprocess.STDOUT,
                env=job.env,
            )
            running.append((proc, logf, job))
            print(
                f"[run ] {job.name} pid={proc.pid}  "
                f"active={len(running)} queued={len(pending)}",
                flush=True,
            )
        if running:
            time.sleep(15)

    print(f"All jobs finished. ok={n_ok} fail={n_fail}", flush=True)
    if n_fail:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    ap.add_argument("--num_samples", type=int, default=30)
    ap.add_argument("--seed", default="2026")
    ap.add_argument("--max_parallel", type=int, default=8)
    ap.add_argument("--output_root", default=OUTPUT_ROOT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--skip-completed",
        action="store_true",
        help="Skip jobs that already have a *_avg.txt result under output_root.",
    )
    ap.add_argument(
        "--extract-if-missing",
        action="store_true",
        help="Run extract_rw_subgraphs.py first if pickles are missing.",
    )
    args = ap.parse_args()

    missing = [s for s in args.sizes if not (SUBGRAPH_DIR / f"G_{s}.pickle").is_file()]
    if missing:
        if not args.extract_if_missing:
            raise SystemExit(
                f"Missing subgraph pickles for sizes {missing}. "
                "Run extract_rw_subgraphs.py or pass --extract-if-missing."
            )
        print("Extracting nested RW subgraphs ...", flush=True)
        rc = subprocess.call(
            [str(PYTHON), str(ROOT / "extract_rw_subgraphs.py"), "--sizes", *[str(s) for s in args.sizes]],
            cwd=str(ROOT),
        )
        if rc != 0:
            raise SystemExit(f"extract_rw_subgraphs.py failed with rc={rc}")

    jobs = build_jobs(args.sizes, args.num_samples, args.seed, args.output_root)
    if args.skip_completed:
        all_jobs = jobs
        kept = []
        for j in jobs:
            hypo_tag, size_str, method = j.name.split("/", 2)
            size = int(size_str.removeprefix("n"))
            if has_avg(args.output_root, hypo_tag, size, method):
                continue
            kept.append(j)
        jobs = kept
        print(
            f"skip-completed: {len(all_jobs) - len(jobs)} done, {len(jobs)} to run",
            flush=True,
        )
    if not jobs:
        print("Nothing to run.", flush=True)
        return
    run_jobs(jobs, args.max_parallel, args.dry_run)


if __name__ == "__main__":
    main()
