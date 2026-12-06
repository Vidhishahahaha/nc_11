"""Reproduce the paper's four examples and write figures and metrics to results/.

Usage: ``python run_examples.py [seed]``.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from plotting.plotting import (  # noqa: E402
    animate_swarm, plot_lyapunov, plot_snapshots, plot_speeds, plot_trajectories,
)
from scenarios.scenario_utils import scn_ex5_1, scn_ex5_2, scn_ex5_3, scn_ex7_1  # noqa: E402
from sim.sim import compute_metrics, run_sim  # noqa: E402

RESULTS = Path("results")
# Snapshot times follow the paper's figures where it gives them (Figs. 1, 5, 8).
EXAMPLES = {
    "ex5_1": (scn_ex5_1, [0, 17, 40, 60]),
    "ex5_2": (scn_ex5_2, [0, 10, 20, 35]),
    "ex5_3": (scn_ex5_3, [8, 13, 23, 33]),
    "ex7_1": (scn_ex7_1, [42, 50, 60, 70]),
}


def main(seed: int = 0) -> None:
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for key, (build, times) in EXAMPLES.items():
        res = run_sim(build(seed=seed))
        out = str(RESULTS / key)
        plot_trajectories(res, save_path=f"{out}_trajectories")
        plot_lyapunov(res, save_path=f"{out}_lyapunov")
        plot_speeds(res, save_path=f"{out}_speeds")
        plot_snapshots(res, times, save_path=f"{out}_snapshots")
        animate_swarm(res, f"{out}.gif", max_frames=150)
        row = {"example": key, "seed": seed, "reason": res.events.reason.value,
               "t_stop": round(res.events.t_stop, 2), **compute_metrics(res)}
        rows.append(row)
        print(row, flush=True)
    with open(RESULTS / "examples_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
