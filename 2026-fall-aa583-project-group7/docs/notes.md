# Implementation notes

Findings and decisions that belong in the report. Equation numbers refer to
Kumar, Vanualailai & Sharma (2015); see `kumar2015_equations.md`.

## Car steering bound (eqs. 22-25)

The paper derives `phi_max = atan(2)` from `|v_i| <= v_max` and
`v_i^2 >= rho^2 w_i^2` (eq. 24) with `rho = eta/2`. Only the first holds for
the control law (20), (23). The second is not guaranteed pointwise: `v_i` and
`w_i` are different projections of `(f_i, g_i)` onto the heading, so `v_i`
can be zero while `w_i` is not (gradient perpendicular to the heading).

What the law does guarantee, from (22) and (23):

- `|v_i| < v_max`
- `|w_i| <= 2 v_max / eta`

so the turn rate is bounded, but the steering angle `atan(eta w / v)` (from `rho = eta / tan(phi)`) is not
bounded by `atan(2)` at every instant (a car turning in place has `v = 0`).
The paper's bound is therefore a bound on the *ratio of the limits*, not a
pointwise guarantee. `tests/test_models.py` checks the two bounds that do
hold and does not test the steering angle. Worth one sentence in the report.

## Other findings so far

- The printed gradients (10), (11), (16), (17) differ from the exact gradient
  of L for non-uniform `gamma_i` or asymmetric `beta_ij` (see 7.2 in the
  equations doc). `tests/test_lyap.py` prints the discrepancy.
- For cars, `Q_ij` and `W_ik` use `ra = rv = 1.25` (our choice, the paper
  does not say).
- Scenario geometry for Exs. 5.3 and 7.1 comes from our figure measurements
  (equations doc, Section 6), good to about +-2 units. Targets' radius
  `r_tau = 10` and the start-region radius (30) are our choices.

## Solver choice (Module 4)

The closed loop is stiff for the car model. Example 7.1 (seed 0) over 15
time units, same final positions to 1e-4:

| solver | rtol | time |
| --- | --- | --- |
| RK45 (`ode45`) | 1e-8 | 50 s |
| RK45 | 1e-6 | 33 s |
| BDF (`ode15s`) | 1e-6 | 1.5 s |
| Radau | 1e-6 | 2.2 s |

The full run (arrival at t = 73.7) takes 87 s with RK45 and 4.4 s with BDF.
Examples 5.1-5.3 are not stiff (under 1 s with either), and BDF gives the
same arrival times (59.36, 37.71, 43.92). Default is therefore
`BDF`, rtol 1e-6, atol 1e-8; use `ode15s` in the MATLAB port.

## Phase 2 results (`run_examples.py`, `run_experiments.py`, seed 0)

Regenerate everything with `python run_examples.py` and
`python run_experiments.py`; outputs go to `results/` (git-ignored).

**Paper examples** (all end in arrival, L non-increasing, no collisions):

| Example | arrival t | min agent dist | min obstacle clearance | max speed |
| --- | --- | --- | --- | --- |
| 5.1 | 59.4 | 4.69 | - | 153 |
| 5.2 | 37.7 | 3.12 | - | 531 |
| 5.3 | 43.9 | 3.58 | 1.09 | 134 |
| 7.1 | 73.7 | 4.55 | 1.17 | 1.79 (v_max = 1.8) |

Ex. 5.1 arrives near t = 60, matching the time axis of Fig. 2b. **Fig. 2b
check passed (by the team): our speeds match the paper's.** Ex. 5.1, seed 0:
max speed 153 at t = 0, 7.9 at t = 0.5, 4.4 at t = 1, then a plateau of about
3.5-4. The large initial peak comes from the centroid-cohesion term
`mu * gamma_i * T * (x_i - x_C)`: T = 0.5 |x_C - target|^2 is about 5200 at the
start, so the cohesion gain mu * T is about 5 per second and each agent is
pulled toward the centroid at about 5 times its distance from it (mean 95,
max 167). Target attraction adds about 20 and pairwise repulsion about 7. The
swarm contracts exponentially, so the speed falls below 5 within a second. The
point model has no speed limit, so this peak is physically unrealistic but
faithful to the equations. Starts with a very close pair (seed 1: two agents
2.2 apart) are dominated by repulsion instead (peak 5098). Fig. 2a (L over
t in [0, 2]) not yet compared.

**Local minima.** Mirror-symmetric swarms with an obstacle straight between
swarm and target do get stuck: 1 agent on the axis (creeps, never arrives),
3 agents with the middle one on the axis (stall at t = 44, centroid y = 23),
and 6 agents behind a 3-obstacle wall (stall at t = 256). The same 6 agents
with one obstacle and nobody on the axis split around it and arrive. A stuck
agent on the axis is an unstable equilibrium: a 0.01 offset still did not
escape within t = 600.

**Parameter sweeps** (Ex. 5.3, beta x lambda x mu, `results/sweeps.csv`):

- Arrival time is proportional to 1/mu (43.9 at mu = 0.001, 87.8 at 0.0005,
  22.0 at 0.002). With phi = mu uniform, mu only rescales time: paths, minimum
  distance and clearance are identical across mu, and peak speed scales with mu.
- Larger beta is faster (beta = 200: 21.6 vs 43.9 at beta = 50) with the same
  minimum agent distance, but peak speed rises (339 vs 134).
- Larger lambda buys clearance (0.54, 1.09, 2.44 at lambda = 25, 100, 400 with
  beta = 50) at a small time cost (43.8, 43.9, 47.0).
- Runs marked time_limit with beta = 10 were cut off at t = 100, not stuck.

**Where agents end up.** The paper stops when the centroid reaches the target.
Running on (`stop_on_arrival=False`) the centroid converges to the target
centre (error 0.003 in Ex. 5.1, 0.002 in Ex. 5.3, stall at t = 272 and 204)
and every agent finishes inside the target disk (10/10 and 15/15), at most
7.9 and 9.8 from the centroid.

**Gradient exactness** (Ex. 5.1, 5 seeds each, `results/gradient_exactness.csv`).
With random gamma (0.2-5) L stayed non-increasing in all 5 runs, despite the
printed gradient being about 4% off. With asymmetric beta, L rose slightly in
3 of 5 runs (at most 6e-4 of L(0)). So the printed gradient is wrong for
non-uniform parameters but the violation is small in practice; the paper's
stability claim is only rigorous for uniform gamma and symmetric beta.

## Open decision: minimum start separation

`_sample_valid_start` only requires every pair to be more than `2 * ra` apart,
so a seed can start two agents almost touching (Ex. 5.1 seed 1: 2.2 apart,
peak speed 5098 instead of about 150). A minimum start separation such as
`4 * ra` would avoid these single-pair transients. **Not changed:** it would
alter the start positions every seed produces. Decide before the final runs
and re-run `run_examples.py` / `run_experiments.py` if it is adopted.
