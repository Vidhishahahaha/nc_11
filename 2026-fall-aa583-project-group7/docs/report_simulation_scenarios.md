# Report section draft: Simulation Scenarios and Parameter Selection

Draft text for the report. It covers the simulation scenarios and how we
chose their parameters. Every number here comes from the code in this repo:
`scenarios/scenario_utils.py`, `interfaces/interfaces.py`, `sim/sim.py`,
`run_examples.py`, `run_experiments.py`, `matlab/swarm_scenarios.m` and
`matlab/run_swarm.m`. The Python results were re-run on 2026-12-06 with seed 0
and match `docs/notes.md`. Equation numbers refer to Kumar, Vanualailai & Sharma
(IEEE CCA 2015).

Parts marked **[check]** need a team decision or a number from a run we could
not repeat here (the MATLAB runs).

---

## 1. Overview

We ran two groups of simulations:

1. **Reproductions of the paper's four examples**: Ex. 5.1 (parallel
   formation), Ex. 5.2 (emergent leader), Ex. 5.3 (split and rejoin around
   obstacles) and Ex. 7.1 (car-like vehicles tunnelling through a gap). These
   check that our implementation behaves like the paper's.
2. **Assessment experiments**: these test claims and gaps in the paper. They
   cover local minima, a sweep over β, λ and μ, where individual agents end
   up, and whether the printed gradient is exact for non-uniform gains. The
   MATLAB version adds two scenarios: a car swarm without obstacles and a
   moving target.

The paper gives the gains and car parameters but not the geometry. It does not
state the agent radius, target radius, target position, obstacle layout,
initial positions or run length. It says only that "parameters and initial
configurations are randomized." We therefore had to choose these values. The
sections below give each value and say where it came from: the paper, our
measurements of the paper's figures, or our own choice.

## 2. Common simulation setup

| Item | Value | Source / reason |
| --- | --- | --- |
| Units | Unitless, angles in radians | As in the paper |
| Agent radius r_a | 1 for point agents; 1.25 for cars | Paper does not say. For cars we use the enclosing-circle radius r_v = 1.25, the safe choice for collision avoidance |
| Target radius r_τ | 10 (Python); r_a in the MATLAB port | Our choice; see Section 5 for the MATLAB difference |
| Initial positions | Uniform in a disk around a start centre, redrawn until every pair is more than 2r_a apart and every agent clears every obstacle (Q_ij > 0, W_ik > 0) | So every run starts inside the Lyapunov domain D₂ |
| Start-disk radius | 10·r_a·√n (Ex. 5.1: 31.6; Ex. 5.2: 44.7); 30 for Ex. 5.3 and 7.1 | Chosen so the spread matches the figures (agents roughly in z₂ ∈ [5, 65]) |
| Car headings θ_i(0) | Uniform in [0, 2π) | Paper randomizes; no values given |
| Random seed | 0 for all Python results (MATLAB port: seed 1) | Each scenario stores its seed, so any run can be reproduced |
| Solver | Implicit BDF (`solve_ivp`, MATLAB `ode15s`), rtol 10⁻⁶, atol 10⁻⁸, max step 1 | The car model is stiff: RK45/`ode45` took 87 s for Ex. 7.1 against 4.4 s for BDF, with the same final positions to 10⁻⁴ |
| Output spacing | Δt = 0.1 | For plots and metrics |
| Run length | Up to t = 100 (Python examples), 300 (MATLAB port) | Upper bound only; runs normally end on an event first |
| Stopping events | **Arrival**: the centroid enters the target disk. **Collision**: an agent disk touches another agent or an obstacle. **Stall**: every agent's speed falls below 10⁻⁴ while the centroid is still outside the target. **Time limit**. | The paper stops when the centroid reaches the target. Stall is how a local minimum shows up |

**Metrics recorded for every run:** minimum distance between agent centres,
minimum gap between an agent and an obstacle, final distance from the centroid
to the target centre, arrival time, peak speed, and whether L(t) was
non-increasing (no rise larger than 10⁻⁶·L(0)).

## 3. Parameter selection

### 3.1 Controller gains (from the paper)

| Example | Agents | α | γ_i | β_ij | λ_ik | μ_i = φ_i |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 Parallel formation | 10 point | 1 | 1 | 50 | none | 0.001 |
| 5.2 Emergent leader | 20 point | 1 | 1 | 10 | none | random, uniform in [0.001, 0.003] per agent |
| 5.3 Split and rejoin | 15 point | 1 | 1 | 50 | 100 | 0.001 |
| 7.1 Tunnelling | 10 cars | 1 | 1 | 50 | 100 | not used (cars use κ_i, eq. 23) |

**Car parameters (Section VII, all vehicles):** l = 1, η = 2,
ε₁ = ε₂ = 0.1, r_v = 1.25, v_max = 1.8, χ = 1.

Choices we had to make about the gains:

- **Ex. 5.2:** the paper says "φ_i = μ_i are randomized between 0.001 to 0.003".
  We draw one μ_i per agent and set φ_i = μ_i. Drawing φ_i separately is
  another possible reading.
- **γ_i uniform, β_ij symmetric:** we keep them as in the paper. The printed
  gradients (10), (11), (16), (17) equal the true gradient of L only in this
  case (Section 6.4).
- **κ_i for cars:** we use eq. (23), κ_i = v_max / (χ + |f_i| + |g_i|). This
  keeps |v_i| < v_max = 1.8, and the measured peak car speed was 1.79.

### 3.2 Geometry (measured from the paper's figures)

The paper gives no coordinates. We read targets, start points and obstacle
centres off Figs. 1, 3, 4 and 7. Obstacle centres and radii were measured
from figure pixels; targets and start points were read by eye. They are
accurate to about ±2 units.

| Example | Target centre (a, b) | Start centre | Obstacles (centre), radius 4.5 |
| --- | --- | --- | --- |
| 5.1 (Fig. 1) | (72, 120) | (49, 30) | none |
| 5.2 (Fig. 3) | (79, 120) | (57, 37) | none |
| 5.3 (Fig. 4) | (47, 120) | (56, 33) | (19, 78), (49, 79), (71, 70), (97, 83) |
| 7.1 (Fig. 7) | (76, 117) | (54, 40) | (23, 56), (45, 59), (47, 53), (57, 68), (74, 77), (77, 71), (85, 40), (60, 28) |

In Fig. 7, the pairs (45, 59)/(47, 53) and (74, 77)/(77, 71) overlap into
single shapes. We split each into two discs by eye; together they form the
narrow gap the cars tunnel through.

## 4. Reproduction of the paper's examples (Python, seed 0)

| Example | n | m | Stop reason | Arrival t | Min agent dist | Min obstacle clearance | Peak speed | L non-increasing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5.1 | 10 | 0 | arrival | 59.4 | 4.69 | n/a | 153 | yes |
| 5.2 | 20 | 0 | arrival | 37.7 | 3.12 | n/a | 531 | yes |
| 5.3 | 15 | 4 | arrival | 43.9 | 3.58 | 1.09 | 134 | yes |
| 7.1 | 10 | 8 | arrival | 73.7 | 4.55 | 1.17 | 1.79 (v_max = 1.8) | yes |

All four runs reach the target with no collisions, and L(t) never increases.
The minimum agent distance is always above 2r_a (2 for point agents, 2.5 for
cars). Ex. 5.1 arrives at t ≈ 60, the end of the time axis in the paper's
Fig. 2b, and the team checked that our speed profile matches that figure.
Snapshot times follow the paper's figures: t = 8, 13, 23, 33 for Ex. 5.3
(Fig. 5) and t = 42, 50, 60, 70 for Ex. 7.1 (Fig. 8).

**Peak speed.** For point agents the speed peaks at t = 0 (153 in Ex. 5.1)
and falls below 8 within half a time unit. Most of the peak comes from the
cohesion term μ·γ_i·T·(x_i − x_C). At the start the centroid is about 100 units
from the target, so T ≈ 5200. The point model has no speed limit, so the peak
is unrealistic for a real vehicle but follows the equations exactly. The car
model avoids it through κ_i.

## 5. Scenarios in the MATLAB version (final deliverable)

`matlab/swarm_scenarios.m` defines five scenarios, plus Ex. 5.2 as an extra.
They use the same gains and geometry as above.

| MATLAB name | Model | Based on | Additions / changes |
| --- | --- | --- | --- |
| `point` | point, n = 10 | Ex. 5.1 | none |
| `point_obs` | point, n = 15 | Ex. 5.3 | none |
| `point_moving` | point, n = 10 | Ex. 5.1 | Target centre moves: c(t) = (72, 120) + (0.3, 0)·t. Runs to t = 120 with no arrival stop. The controller uses the static-target law at the current target position, without feed-forward |
| `car` | car, n = 10 | Ex. 7.1 | Obstacles removed; isolates the car kinematics |
| `car_obs` | car, n = 10 | Ex. 7.1 | none |
| `ex5_2` | point, n = 20 | Ex. 5.2 | β = 10, random μ_i |

Differences from the Python runs:

- **Initial positions** are loaded from `matlab/data/golden.mat`, which the
  Python code exported with **seed 1**. MATLAB cannot reproduce NumPy's random
  numbers. At start-up `main.m` checks that L, f_i and g_i at t = 0 match
  Python to a relative error of 10⁻⁹.
- **Target radius r_τ = r_a** (1 for point agents, 1.25 for cars) instead of
  10. Arrival therefore means the centroid is within one agent radius of the
  target centre, a much stricter condition. This makes arrival times longer
  than in Section 4.
- **t_final = 300**, and only the arrival and collision events are used (there
  is no stall event).

As a guide, the Python simulator with the same settings (seed 1, r_τ = r_a)
gives these arrival times: `point` 115.3, `point_obs` 87.6, `car` 65.5 and
`car_obs` 76.1. All four arrive with no collision and with L non-increasing.
**[check]**: replace these with the times printed by `./run_matlab.sh`.

**Note on seed 1:** two agents in the Ex. 5.1 start are only 2.2 apart, just
outside the 2r_a = 2 contact distance. The repulsion term then dominates the
first instant and the peak speed is 5098 (30 663 in `point_obs`), against
about 150 for seed 0. The runs stay collision-free and L still decreases, but
the speed plots show the spike. See Section 7.

## 6. Assessment experiments

### 6.1 Local minima

**Setup:** mirror-symmetric swarms with one or more obstacles directly between
the swarm and a target at (0, 100). Target radius 5, μ = φ = 0.001, runs up to
t = 600 with stall detection.

| Case | Result | Centroid at end | Distance to target |
| --- | --- | --- | --- |
| 1 agent on the axis, obstacle (0, 40), r = 10 | No arrival by t = 600 (creeps) | (0, 13.4) | 86.6 |
| 3 agents, middle one on the axis | Stall at t = 44 | (0, 23.4) | 76.6 |
| 6 agents behind a 3-obstacle wall | Stall at t = 256 | (5.5, 25.3) | 74.9 |
| 6 agents, one obstacle, none on the axis | Arrival at t = 154 | (−1.8, 95.3) | 5.0 |

**Why these parameters:** a potential-field controller can only get stuck
where attraction and repulsion cancel. Symmetric layouts put that point on
the axis. The last case is the control: the same swarm splits around the
obstacle and arrives. A stuck agent on the axis is an unstable equilibrium;
moving it 0.01 off the axis still did not free it by t = 600. So the paper's
stability claim does not mean the swarm always reaches the target.

### 6.2 Parameter sweep (β × λ × μ)

**Setup:** Ex. 5.3, seed 0, full 3 × 3 × 3 grid with β ∈ {10, 50, 200},
λ ∈ {25, 100, 400} and μ = φ ∈ {0.0005, 0.001, 0.002}: 27 runs. The values
are about 4× and 2× below and above the paper's values (β = 50, λ = 100,
μ = 0.001).

Arrival time (time limit 100):

| β | λ | μ = 0.0005 | μ = 0.001 | μ = 0.002 |
| --- | --- | --- | --- | --- |
| 10 | 25 | not reached | not reached | 53.5 |
| 10 | 100 | not reached | not reached | 50.5 |
| 10 | 400 | not reached | 89.8 | 44.9 |
| 50 | 25 | 87.5 | 43.8 | 21.9 |
| 50 | 100 | 87.8 | **43.9** (paper) | 22.0 |
| 50 | 400 | 94.0 | 47.0 | 23.5 |
| 200 | 25 | 42.6 | 21.3 | 10.7 |
| 200 | 100 | 43.1 | 21.6 | 10.8 |
| 200 | 400 | 42.2 | 21.1 | 10.6 |

Minimum obstacle clearance (the same for every μ):

| β | λ = 25 | λ = 100 | λ = 400 |
| --- | --- | --- | --- |
| 10 | 0.83 | 1.78 | 3.84 |
| 50 | 0.54 | 1.09 | 2.44 |
| 200 | 0.51 | 0.94 | 1.77 |

Findings:

- **μ only rescales time.** With φ = μ uniform, doubling μ halves the arrival
  time. Paths, minimum distances and clearances are unchanged, and peak speed
  doubles (67 → 134 → 269 at β = 50).
- **β (agent repulsion) sets speed.** β = 200 arrives about twice as fast as
  β = 50, but peak speed rises from 134 to 339. β = 10 is about twice as slow;
  the "not reached" runs were cut off at t = 100 while still moving, not
  stuck (centroid 10 to 44 from the target).
- **λ (obstacle repulsion) sets clearance.** Clearance grows with λ: 0.54 →
  1.09 → 2.44 at β = 50, for at most 7% more time. Larger β lowers clearance
  slightly, because agents push each other toward the obstacles.
- **Minimum agent distance** is 3.58 for every β ≥ 50, which is the closest
  pair at t = 0. Agents never got closer than they started.
- **Why we kept the paper's values:** β = 50, λ = 100, μ = 0.001 sit in the
  middle of the grid. They arrive at all μ values with clearance about one
  agent radius. That is a balanced choice, not an optimum.

### 6.3 Final configuration of individual agents

The paper's controller drives only the centroid to the target. To see where
the agents end up, we ran Ex. 5.1 and 5.3 (seed 0) without the arrival stop,
up to t = 600.

| Example | Stops (stall) at | Centroid error | Agents inside target (r = 10) | Max / mean distance from centroid |
| --- | --- | --- | --- | --- |
| 5.1 | t = 272 | 0.003 | 10 / 10 | 7.9 / 6.1 |
| 5.3 | t = 204 | 0.002 | 15 / 15 | 9.8 / 7.1 |

The centroid converges to the target centre. Each agent settles in a ring
around it, held apart by β and pulled in by γ. The paper does not guarantee
this, since L = 0 whenever the centroid is at the target, whatever the
formation.

### 6.4 Exactness of the printed gradient

**Setup:** Ex. 5.1, seeds 0 to 4, t ≤ 70, in three variants: the paper's
gains; random γ_i ∈ [0.2, 5]; and asymmetric β_ij = 50 × U[0.2, 2].

| Variant | Runs with L non-increasing | Largest rise in L (relative to L(0)) |
| --- | --- | --- |
| Paper (γ = 1, β = 50) | 5 / 5 | 0 |
| Random γ_i | 5 / 5 | 0 |
| Asymmetric β_ij | 2 / 5 | 6.1 × 10⁻⁴ |

**Why:** the printed gradient is exact only for uniform γ and symmetric β.
Compared with finite differences, its relative error is 6 × 10⁻⁹ for the
paper's gains, 4 × 10⁻² for random γ and 4 × 10⁻⁴ for asymmetric β. The
paper's examples are not affected. With asymmetric β, however, L can rise, so
the guarantee dL/dt ≤ 0 no longer holds strictly.

## 7. Limitations of our choices

- **Geometry is approximate.** Targets and obstacles are measured from
  figures (±2 units), and starts are random. Arrival times can be compared with
  the paper only roughly.
- **Start separation.** The sampler only requires a pair distance above 2r_a,
  so some seeds start two agents almost touching (seed 1: 2.2 apart), which
  causes a large repulsion spike at t = 0. A minimum start separation of about
  4r_a would avoid this. **[check]**: the team has not decided whether to
  adopt it; if adopted, all runs must be repeated.
- **Car radius.** r_a = r_v = 1.25 is our assumption.
- **Steering angle.** The control law keeps |v_i| < v_max and
  |w_i| ≤ 2v_max/η. The paper's φ_max = atan 2 bounds the ratio of these
  limits, not the steering angle at every instant: when v_i = 0 and w_i ≠ 0
  the car turns in place.
- **Moving target.** The `point_moving` scenario uses the static-target law
  without feed-forward, so the swarm is expected to lag behind the target.

---

## Short version (one paragraph for the report)

> We reproduced the paper's four examples (5.1, 5.2, 5.3, 7.1) with the gains
> the paper states: α = 1, γ_i = 1, β_ij = 50 (10 in Ex. 5.2), λ_ik = 100,
> μ_i = φ_i = 0.001 (uniform in [0.001, 0.003] in Ex. 5.2), and for the cars
> l = 1, η = 2, r_v = 1.25, v_max = 1.8, χ = 1. The paper gives no geometry,
> so we measured target and obstacle positions from Figs. 1, 3, 4 and 7
> (±2 units; obstacle radius 4.5). We set the agent radius to 1 (1.25 for
> cars) and the target radius to 10, and drew initial positions uniformly in
> a disk around the measured start point, rejecting any draw outside the
> Lyapunov domain (Q_ij, W_ik > 0). All runs use seed 0, the stiff solver
> BDF/`ode15s` (rtol 10⁻⁶, atol 10⁻⁸), and stop on arrival, collision or
> stall. All four examples arrived (t = 59.4, 37.7, 43.9 and 73.7) without
> collisions, and L(t) never increased. We then ran four assessment
> experiments: symmetric local-minimum cases, a 27-run sweep of β, λ and μ on
> Ex. 5.3, the final positions of individual agents, and runs with
> non-uniform γ and β to test the printed gradient.
