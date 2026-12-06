# Swarm simulator (Python prototype)

Rebuild of Kumar, Vanualailai & Sharma, *Lyapunov Functions for a Planar Swarm
Model with Application to Nonholonomic Planar Vehicles* (IEEE CCA, 2015).
This repo is the reference implementation; the final deliverable is MATLAB, and
the Python code and its outputs serve as the oracle for the port.

## Setup

```sh
uv venv --python 3.12 .venv          # needs Python >= 3.11
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pytest                      # 45 tests, a few seconds
```

## Layout

| Folder / file | Module | Contents |
| --- | --- | --- |
| `interfaces/` | contract | `Scenario`, `Results`, `Gains`, `Car`, `Target`, `Events`, `SimOpts` |
| `scenarios/` | 1 | `make_scenario`, `scn_ex5_1/2/3`, `scn_ex7_1`, `pack_state` / `unpack_state`, `validate_scenario` |
| `lyap/` | 2 | `lyap_value`, `lyap_gradient`, `lyap_gradient_fd`, `in_domain` |
| `models/` | 3 | `point_controller`, `car_controller`, `car_kinematics`, `swarm_rhs` |
| `sim/` | 4 | `run_sim`, `sim_events`, `compute_metrics`, `run_sweep` |
| `plotting/` | 5 | trajectories, L(t), speeds, snapshots, animation |
| `fixtures/` | tests | hand-made `Results` (`res_lines`, `res_cars`) and their `.mat` exports |
| `tests/` | | pytest files, one per module |
| `docs/` | | module plan, paper equations, `notes.md` (findings and decisions) |

## Running

```sh
.venv/bin/python run_examples.py [seed]        # paper examples -> results/
.venv/bin/python run_experiments.py [name]     # local_minima | sweeps | final_config | gradient
.venv/bin/python -m fixtures.fixtures          # regenerate fixtures/*.mat
```

`results/` is git-ignored; everything in it regenerates. Default solver is
`BDF` (MATLAB `ode15s`): the car model is stiff and `RK45` is about 20x slower
on Example 7.1.

## Python to MATLAB cheat sheet

| Python | MATLAB |
| --- | --- |
| dataclasses (`Scenario`, `Results`) | structs `scn`, `res` (same field names; `lambda_` is `lambda`) |
| `P` shape `(n, 2)`, `U`/`P` over time `(n, 2, K)` | identical layout |
| `th` over time `(n, K)` or `None` | `(n, K)` or `[]` |
| 0-based indices; obstacle `k` in `events.agents` is `n + k` | 1-based; adjust the obstacle offset |
| `~np.eye(n, dtype=bool)` mask | `~eye(n)` |
| `solve_ivp(..., method="BDF", events=...)` | `ode15s` with `odeset('Events', ...)` |
| `sim_events` returns `(value, isterminal, direction)` | same signature for `odeset` |
| `plotting/` | `/viz` in the module plan |
| `pytest` | `runtests('tests')` |

Loops that map one-to-one to MATLAB were kept where clarity matters; pairwise
terms use `i != j` masks.

## Notes

Findings, decisions and open questions live in `docs/notes.md`; the paper's
equations as printed (plus our implementation notes) in
`docs/kumar2015_equations.md`.

## MATLAB port (flat, final deliverable)

```
./run_matlab.sh                 # runs matlab/main.m: 5 scenarios -> results/matlab/*.png, *.mp4
```

MATLAB is not on `PATH`; `run_matlab.sh` uses `/Applications/MATLAB_R2026b.app/bin/matlab`
(override with `MATLAB_BIN`). Files in `matlab/`: `swarm_scenarios` (point, point_obs,
point_moving, car, car_obs, ex5_2), `lyap_fg` (single Lyapunov/gradient, obstacles =
rows of `scn.obs`, empty for none), `swarm_rhs`, `run_swarm` (ode15s + events),
`plot_swarm` (PNGs and an MP4 per scenario), `main`. Initial positions come from
`matlab/data/golden.mat` (regenerate with `.venv/bin/python matlab/data/export_golden.py`);
`main` asserts L, F, G at t=0 match Python and prints Python/MATLAB arrival times.
