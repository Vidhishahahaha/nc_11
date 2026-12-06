"""Assessment experiments (Phase 2). Writes tables and figures to results/.

Usage: ``python run_experiments.py [local_minima|sweeps|final_config|gradient]``
(no argument runs all four).
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from interfaces.interfaces import SimOpts  # noqa: E402
from plotting.plotting import plot_trajectories  # noqa: E402
from scenarios.scenario_utils import (  # noqa: E402
    make_scenario, scn_ex5_1, scn_ex5_3,
)
from sim.sim import compute_metrics, run_sim, run_sweep  # noqa: E402

RESULTS = Path("results")


def _write_csv(name: str, rows: list[dict]) -> None:
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def _print_table(rows: list[dict]) -> None:
    cols = list(rows[0])
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c]) for c in cols))


# --------------------------------------------------------------------------- local minima

def _line_scn(P0, obs, target=(0.0, 100.0), mu=0.001, t_final=600.0):
    scn = make_scenario(n=len(P0), P0=np.array(P0, float), obs=np.array(obs, float), seed=0)
    scn.target.c, scn.target.r = np.array(target, float), 5.0
    scn.gains.mu[:], scn.gains.phi[:] = mu, mu
    scn.t_final = t_final
    return scn


def exp_local_minima() -> list[dict]:
    """Mirror-symmetric swarms with an obstacle straight between swarm and target."""
    cases = {
        "1 agent on axis": ([[0, 0]], [[0, 40, 10]]),
        "3 agents, middle on axis": ([[-6, 0], [0, 0], [6, 0]], [[0, 40, 10]]),
        "6 agents, 3-obstacle wall": (
            [[-6, 0], [-6, 5], [-6, 10], [6, 0], [6, 5], [6, 10]],
            [[-14, 40, 8], [14, 40, 8], [0, 40, 8]],
        ),
        "6 agents, one obstacle, none on axis": (
            [[-6, 0], [-6, 5], [-6, 10], [6, 0], [6, 5], [6, 10]], [[0, 40, 10]],
        ),
    }
    rows, results = [], {}
    for name, (P0, obs) in cases.items():
        res = run_sim(_line_scn(P0, obs))
        results[name] = res
        c = res.P[:, :, -1].mean(axis=0)
        rows.append({"case": name, "reason": res.events.reason.value,
                     "t_stop": res.events.t_stop,
                     "centroid_x": c[0], "centroid_y": c[1],
                     "dist_to_target": float(np.linalg.norm(c - res.scn.target.c))})
    _write_csv("local_minima.csv", rows)
    fig, axes = plt.subplots(1, len(cases), figsize=(4 * len(cases), 5))
    for ax, (name, res) in zip(axes, results.items()):
        plot_trajectories(res, ax=ax)
        ax.set_title(f"{name}\n{res.events.reason.value}", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "local_minima.png", dpi=200)
    return rows


# --------------------------------------------------------------------------- sweeps

def exp_sweeps() -> list[dict]:
    """beta x lambda x mu on Example 5.3 (seed 0)."""
    base = scn_ex5_3(seed=0)
    grid = {"beta": [10.0, 50.0, 200.0], "lambda": [25.0, 100.0, 400.0],
            "mu": [0.0005, 0.001, 0.002]}
    rows = run_sweep(base, grid, SimOpts())
    _write_csv("sweeps.csv", rows)
    return rows


# --------------------------------------------------------------------------- final configs

def exp_final_config() -> list[dict]:
    """Where do individual agents end up? The paper only drives the centroid."""
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (name, build) in zip(axes, (("ex5_1", scn_ex5_1), ("ex5_3", scn_ex5_3))):
        res = run_sim(build(seed=0), SimOpts(stop_on_arrival=False, t_final=600.0))
        P = res.P[:, :, -1]
        tgt, r = res.scn.target.c, res.scn.target.r
        d_target = np.linalg.norm(P - tgt, axis=1)
        d_centroid = np.linalg.norm(P - P.mean(axis=0), axis=1)
        rows.append({"example": name, "reason": res.events.reason.value,
                     "t_stop": res.events.t_stop,
                     "centroid_error": float(np.linalg.norm(P.mean(axis=0) - tgt)),
                     "agents_inside_target": int(np.sum(d_target <= r)),
                     "n": res.scn.n,
                     "spread_max": float(d_centroid.max()),
                     "spread_mean": float(d_centroid.mean()),
                     "min_agent_dist": compute_metrics(res)["min_agent_dist"]})
        plot_trajectories(res, ax=ax)
        ax.set_title(f"{name}: final configuration")
    _write_csv("final_config.csv", rows)
    fig.tight_layout()
    fig.savefig(RESULTS / "final_config.png", dpi=200)
    return rows


# --------------------------------------------------------------------------- gradient exactness

def exp_gradient() -> list[dict]:
    """Does L stay non-increasing when gamma is random or beta asymmetric?

    The printed gradients are exact only for uniform gamma and symmetric beta
    (note 7.2 of the equations doc), so the closed loop no longer follows the
    true gradient of L otherwise.
    """
    rows = []
    for variant in ("paper", "random gamma", "asymmetric beta"):
        for seed in range(5):
            scn = scn_ex5_1(seed=seed)
            rng = np.random.default_rng(100 + seed)
            if variant == "random gamma":
                scn.gains.gamma = rng.uniform(0.2, 5.0, scn.n)
            elif variant == "asymmetric beta":
                scn.gains.beta = scn.gains.beta * rng.uniform(0.2, 2.0, (scn.n, scn.n))
            res = run_sim(scn, SimOpts(t_final=70.0))
            dL = np.diff(res.L)
            rows.append({"variant": variant, "seed": seed,
                         "reason": res.events.reason.value,
                         "L_nonincreasing": bool(np.all(dL <= 1e-6 * res.L[0])),
                         "max_L_rise_rel": float(max(dL.max(), 0.0) / res.L[0])})
    _write_csv("gradient_exactness.csv", rows)
    return rows


EXPERIMENTS = {"local_minima": exp_local_minima, "sweeps": exp_sweeps,
               "final_config": exp_final_config, "gradient": exp_gradient}

if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    for name in (sys.argv[1:] or EXPERIMENTS):
        print(f"\n== {name} ==", flush=True)
        _print_table(EXPERIMENTS[name]())
