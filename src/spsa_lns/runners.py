from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

# Trigger plugin auto-registration.
import spsa_lns.methods  # noqa: F401
import spsa_lns.scenarios  # noqa: F401
from spsa_lns.methods.registry import get as get_method
from spsa_lns.metrics import aggregate_runs, score
from spsa_lns.model import ANCHORS, circular_motion, pseudoranges, stationary_truth
from spsa_lns.scenarios.registry import build as build_sources

TRAJECTORIES = {
    "stationary": lambda cycles: stationary_truth(cycles),
    "circular": lambda cycles: circular_motion(cycles, speed=0.3)[0][:cycles],
}


def _make_observations(
    truth: np.ndarray,
    sources: list,
    rng: np.random.Generator,
    anchors: np.ndarray = ANCHORS,
) -> tuple[np.ndarray, np.ndarray]:
    observed = pseudoranges(truth, anchors)
    present = np.ones(observed.shape, dtype=bool)
    for source in sources:
        observed, present = source.apply(observed, present, truth, rng)
    return observed, present


def _run_trajectory(method, observed: np.ndarray, present: np.ndarray) -> np.ndarray:
    cycles = observed.shape[0]
    estimates = np.full((cycles, 2), np.nan)
    for k in range(cycles):
        out = method.step(observed[k], present[k])
        if out is not None:
            estimates[k] = out
    return estimates


def run_trial(
    method_name: str,
    scenario_spec: list[dict[str, Any]],
    trajectory_name: str,
    *,
    cycles: int,
    warmup: int,
    seed: int,
    anchors: np.ndarray = ANCHORS,
) -> dict:
    rng = np.random.default_rng(seed)
    truth = TRAJECTORIES[trajectory_name](cycles)
    sources = build_sources(scenario_spec)
    observed, present = _make_observations(truth, sources, rng, anchors)
    method_cls = get_method(method_name)
    method = method_cls(anchors=anchors)
    method.set_seed(int(rng.integers(1 << 32)))
    estimates = _run_trajectory(method, observed, present)
    return score(estimates, truth, warmup)


def run_sweep(
    config_path: str,
    out_dir: str,
    *,
    runs_override: Optional[int] = None,
) -> Path:
    config = yaml.safe_load(Path(config_path).read_text())
    cycles = int(config["cycles"])
    warmup = int(config["warmup"])
    runs = int(runs_override if runs_override is not None else config["runs"])
    base_seed = int(config["seed"])
    methods = list(config["methods"])
    scenarios: dict[str, list] = dict(config["scenarios"])
    trajectories = list(config["trajectories"])

    rows: list[dict] = []
    t0 = time.time()
    for trajectory in trajectories:
        for scen_name, scen_spec in scenarios.items():
            for method in methods:
                per_run = []
                for r in range(runs):
                    seed_seq = np.random.SeedSequence(
                        [base_seed, hash(trajectory) & 0xFFFFFFFF,
                         hash(scen_name) & 0xFFFFFFFF, hash(method) & 0xFFFFFFFF, r]
                    )
                    seed = int(seed_seq.generate_state(1)[0])
                    per_run.append(run_trial(
                        method, scen_spec, trajectory,
                        cycles=cycles, warmup=warmup, seed=seed,
                    ))
                aggr = aggregate_runs(per_run)
                rows.append({
                    "trajectory": trajectory,
                    "scenario": scen_name,
                    "method": method,
                    **aggr,
                })
                print(
                    f"[{time.time() - t0:6.1f}s] "
                    f"{trajectory:10s} {scen_name:22s} {method:8s}  "
                    f"rmse={aggr['rmse_median']:7.3f}  "
                    f"p95={aggr['p95_median']:7.3f}  "
                    f"outlier={aggr['outlier_rate_median'] * 100:5.1f}%  "
                    f"avail={aggr['availability_median'] * 100:5.1f}%"
                )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / f"{Path(config_path).stem}.csv"
    with open(csv_path, "w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"→ {csv_path}")
    return csv_path
