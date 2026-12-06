# Swarm Simulator: Module Plan

Nov 17, 2026 · @Alex Samland

## Overview

We rebuild Kumar, Vanualailai & Sharma (IEEE CCA 2015) in MATLAB as five modules, one owner each, then reproduce their four examples and run our own assessment experiments. Modules talk only through the structs and function signatures in this doc, so everyone can build and test against stubs from day one.

| # | Module | Covers in the paper | Uses from other modules |
| --- | --- | --- | --- |
| 1 | Scenarios and state | Agents, target, obstacles, gains; setups for Examples 5.1–5.3 and 7.1 | none |
| 2 | Lyapunov function and gradients | L1, L2 (eqs. 9, 15) and gradients f\_i, g\_i (eqs. 10–11, 16–17) | scn |
| 3 | Agent models and controllers | Point-mass law (12)/(18); car model (19), steering laws (20), speed scaling (23) | scn, gradients |
| 4 | Simulation, metrics and experiments | Integration, stopping events, L(t) logging, parameter sweeps | scn, RHS, L |
| 5 | Plots and animation | Figure styles of Figs. 1–8, animation for the presentation | scn, res |

Target examples from the paper:

- **Ex. 5.1:** 10 point agents, no obstacles (parallel formation)
- **Ex. 5.2:** 20 point agents, randomized μ\_i and φ\_i (emergent leader)
- **Ex. 5.3:** 15 point agents with obstacles (split and rejoin)
- **Ex. 7.1:** 10 car-like vehicles through a narrow gap (tunnelling)

&#91;embedded content: module data flow · 5 modules\]

Each arrow is one interface. Module 3 never computes L itself and Module 5 never runs a simulation, so each can be tested with stubs before the others exist.

## Shared conventions

Two structs are the whole contract between modules: `scn` (built by Module 1, read by everyone) and `res` (built by Module 4, read by Module 5). Change a field only after updating this doc and telling the affected owners.

- **State layout:** positions `P` are n×2 (`[x y]`, one row per agent), headings `th` are n×1. The ODE state `z` is a column in the paper's order: `[x1;y1;x2;y2;…]` for point agents, `[x1;y1;θ1;…]` for cars. Only `pack_state` / `unpack_state` touch this layout.
- **Units:** unitless, as in the paper; angles in radians.
- **Folders:** `/scenarios`, `/lyap`, `/models`, `/sim`, `/viz`, `/tests`, `/fixtures`, `/results`. One owner per folder.
- **Tests:** function-based `matlab.unittest` files named `tests/test_<module>.m`. `runtests('tests')` must pass before merging. Fix `rng` seeds in every test that uses randomness.
- **Git:** one branch per module; merge to main only with passing tests.

**`scn` (scenario)**

| Field | Size / type | Meaning |
| --- | --- | --- |
| `name` | char | e.g. `'ex5_3_split_rejoin'` |
| `model` | `'point'` or `'car'` | which agent model |
| `n`, `m` | scalars | number of agents, number of obstacles |
| `ra` | scalar | agent disk radius used in Q\_ij (cars: open question, see Module 1) |
| `target` | struct: `c` (1×2), `r` | target disk for the centroid |
| `obs` | m×3 | `[o_k1 o_k2 r_Ok]` per obstacle |
| `gains` | struct | `alpha`; `gamma`, `mu`, `phi` (n×1); `beta` (n×n); `lambda` (n×m) |
| `car` | struct | `l`, `eta`, `eps1`, `eps2`, `rv`, `vmax`, `chi` (car model only) |
| `P0`, `th0` | n×2, n×1 | initial state |
| `tFinal`, `seed` | scalars | run length, random seed used to build the scenario |

**`res` (simulation result)**

| Field | Size | Meaning |
| --- | --- | --- |
| `t` | K×1 | output times |
| `P` | n×2×K | positions over time |
| `th` | n×K | headings (car model; empty otherwise) |
| `U` | n×2×K | commanded velocities (point: v, w; car: speed, turn rate) |
| `L`, `dL` | K×1 | Lyapunov value and its time derivative along the run |
| `events` | struct | why the run stopped and when (arrival, collision, time limit, stall) |
| `scn` | struct | copy of the scenario that produced it |

## Module 1: Scenarios and state

Module 1 produces every `scn` the team uses and owns the state-vector layout. It has no dependencies, so it should land first; until then, others hand-build a tiny `scn` in their tests.

**Functions**

| Signature | Returns |
| --- | --- |
| `scn = make_scenario(opts)` | a validated `scn` from a struct of overrides (defaults = paper values) |
| `scn = scn_ex5_1()`, `scn_ex5_2()`, `scn_ex5_3()`, `scn_ex7_1()` | the four paper setups |
| `z = pack_state(P, th, scn)` | ODE column vector |
| `[P, th] = unpack_state(z, scn)` | n×2 positions, n×1 headings |
| `[ok, msg] = validate_scenario(scn)` | sizes consistent, gains positive, start inside the domain |

**Notes**

- Paper gains: α = 1, γ\_i = 1, β\_ij = 50 (10 in Ex. 5.2), λ\_ik = 100, μ\_i = φ\_i = 0.001 (randomized in 0.001–0.003 for Ex. 5.2). Car values: l = 1, η = 2, ε1 = ε2 = 0.1, r\_v = 1.25, v\_max = 1.8, χ = 1.
- Initial positions are randomized and obstacle locations are only shown in figures, so we choose and document them (e.g., read approximate positions off Figs. 4 and 7).
- "Start inside the domain" means every Q\_ij > 0 and W\_ik > 0 at t = 0 (no overlapping disks).

**Tests to write**

- `pack_state` then `unpack_state` returns the original `P` and `th` for both models.
- Each paper scenario passes `validate_scenario`; a scenario with two overlapping agents fails it.
- The same seed gives the same initial positions; a different seed gives different ones.
- Field sizes match the `scn` table (e.g., `beta` is n×n, `lambda` is n×m).

**Open questions**

- For cars, which radius goes into Q\_ij: r\_v = 1.25, or something else? Check Section VI.
- Do we randomize β\_ij, λ\_ik per pair, or keep them uniform as in the paper?

## Module 2: Lyapunov function and gradients

Module 2 is the mathematical core: it evaluates L and its gradient for any positions, and everything the controllers do depends on it being exactly right. It needs only `scn`, so it can be built and tested completely on its own.

**Functions**

| Signature | Returns |
| --- | --- |
| `[L, parts] = lyap_value(P, scn)` | scalar L (eq. 9 if m = 0, eq. 15 otherwise); `parts` holds T, R\_i, Q\_ij, W\_ik |
| `[F, G] = lyap_gradient(P, scn)` | n×1 vectors of f\_i, g\_i (eqs. 10–11 or 16–17) |
| `[F, G] = lyap_gradient_fd(P, scn, h)` | the same by central finite differences (testing only) |
| `inD = in_domain(P, scn)` | true if every Q\_ij > 0 and W\_ik > 0 |

**Notes**

- The heading (θ) does not enter L, so the car model reuses the same gradient (eq. 21).
- Pairwise terms are n×n; an `i ≠ j` mask is easier to test than nested loops. Loops are fine at n = 20 if they are tested.

**Tests to write**

- `lyap_gradient` matches `lyap_gradient_fd` at random valid configurations, with and without obstacles. This is the most important test in the project.
- L = 0 whenever the centroid is on the target point, and L > 0 elsewhere in the domain.
- L is unchanged when agent labels are permuted (uniform gains).
- One agent near another: the repulsion part of the gradient points away from the neighbour and grows as Q\_ij shrinks.
- `in_domain` is false for overlapping disks or an agent inside an obstacle.

**Open questions**

- The printed f\_i (eq. 10) has only γ\_i T (x\_i − x\_C) for the centroid-attraction part. Moving one agent also moves the centroid, so with non-uniform γ\_i the exact gradient may have extra terms. Use the finite-difference test to decide whether the paper's formula is exact; if it is not, V-dot ≤ 0 is no longer guaranteed. This is a good report finding either way.
- Write the gradient from the paper's formulas or derive our own? Doing both and comparing is cheap.

## Module 3: Agent models and controllers

Module 3 turns gradients into motion: it computes each agent's commands and the ODE right-hand side for both agent models. Until Module 2 lands, test it against a stub gradient, e.g. `F = P(:,1) - a`, `G = P(:,2) - b` (pure attraction to the target).

**Functions**

| Signature | Returns |
| --- | --- |
| `U = point_controller(P, scn)` | n×2 velocities `[v w] = [-mu.*F, -phi.*G]` (eqs. 12, 18) |
| `[v, w, kappa] = car_controller(P, th, scn)` | forward speed, turn rate (eq. 20) with κ\_i from eq. 23 |
| `dz = car_kinematics(P, th, v, w, scn)` | state derivative from eq. 19 |
| `dz = swarm_rhs(t, z, scn)` | ODE right-hand side; dispatches on `scn.model` and calls the above |

**Notes**

- `swarm_rhs` is the only function Module 4 calls, so its signature must match what `ode45` expects.
- For cars, eq. 19 tracks an off-axis point at distance η/2 ahead of the axle. That is why the position follows the gradient exactly (eq. 21) whatever the heading.

**Tests to write**

- Point model: dL/dt computed as the gradient times `U` equals −Σ(v\_i²/μ\_i + w\_i²/φ\_i) (eq. 12's identity).
- Car model: the position part of `car_kinematics` equals (−κ\_i f\_i, −κ\_i g\_i) for any heading (eq. 21).
- Car limits: |v\_i| ≤ v\_max and the implied steering angle ≤ atan(2) at random configurations (eqs. 22–25).
- With zero gradient, all commands are zero.
- A car driving with w = 0 moves straight along its heading.

**Open questions**

- Eq. 23 makes κ\_i depend on the state. Confirm that the eq. 21 identity still gives dL/dt ≤ 0 for the car model, or flag it as a gap.
- Should we add actuator saturation for the point model too, for a fairer comparison?

## Module 4: Simulation, metrics and experiments

Module 4 runs scenarios end to end and produces `res`, the metrics, and the parameter sweeps behind our assessment. Before Modules 2–3 exist, test it with a stub right-hand side such as `dz = -z` (every agent decays to the origin).

**Functions**

| Signature | Returns |
| --- | --- |
| `res = run_sim(scn, simopts)` | integrates `swarm_rhs`, logs L and dL/dt, fills `res` |
| `[value, isterminal, direction] = sim_events(t, z, scn)` | stop on arrival, collision (Q\_ij or W\_ik ≤ 0) or stall |
| `met = compute_metrics(res)` | min inter-agent distance, min obstacle clearance, final centroid error, arrival time, max speed, whether L was non-increasing |
| `tbl = run_sweep(baseScn, grid, simopts)` | a table of metrics over parameter values or seeds |

`simopts` fields to agree on: `solver`, `RelTol`, `AbsTol`, `tFinal`, `stallSpeed`, `outputDt`.

**Notes**

- The repulsion terms blow up near contact, so `ode45` may take tiny steps. Compare it with `ode15s` early.
- A "stall" means speeds near zero while the centroid is still outside the target. That is how a potential-field local minimum shows up.

**Tests to write**

- With the stub RHS, `res` has the right sizes and `res.t` is increasing.
- With the real modules on a 2-agent obstacle-free case, L(t) is non-increasing within solver tolerance.
- The collision event fires when two agents start just touching.
- `compute_metrics` returns hand-computed values on a fixture trajectory (`/fixtures/res_lines.mat`, agents moving in straight lines).
- The same `scn` and seed give identical results.

**Experiments this module should make easy**

- Reproduce Examples 5.1–5.3 and 7.1 and compare with the paper's figures.
- Search for local minima, e.g. one obstacle directly between a symmetric swarm and the target.
- Sweep β, λ and μ: how do they affect arrival time and minimum clearance?
- Check the final configurations: the paper only drives the centroid to the target, so where do individual agents end up?

## Module 5: Plots and animation

Module 5 turns `res` into every figure in the report and the animation for the presentation (animation is 2 of the presentation points). It reads only `res`, so it can be built entirely against hand-made fixtures.

**Functions**

| Signature | Produces |
| --- | --- |
| `plot_trajectories(res, opts)` | paper style: thin agent paths, dashed centroid path, open start disks, filled end disks, obstacles, target |
| `plot_lyapunov(res)` | L and dL/dt versus time (as in Fig. 2a) |
| `plot_speeds(res)` | per-agent speeds versus time (as in Fig. 2b) |
| `plot_snapshots(res, times)` | a panel of frames at chosen times (as in Figs. 5 and 8) |
| `animate_swarm(res, file, opts)` | MP4 or GIF; disks for point agents, oriented arrows for cars |

**Notes**

- Build two fixtures early: `res_lines.mat` (point agents on straight lines) and `res_cars.mat` (cars turning in circles). They let you finish everything before the simulator exists.
- Use one color per agent across all plots, and save figures as both `.fig` and `.png`.

**Tests to write**

- Every plot function runs on both fixtures without errors, with figures invisible (headless).
- `animate_swarm` writes a non-empty file with the expected frame count.
- `plot_trajectories` draws one line per agent plus one for the centroid.
- Car arrows point along `th` (check one frame's arrow direction).

**Open questions**

- Fixed axes for the animation, or follow the swarm?
- Do we want a live-updating plot of L(t) beside the animation for the presentation?

## Integration plan and milestones

Integrate in small steps: stubs first, then the point-mass model without obstacles, and only then obstacles and cars, so a bug always points at one new piece. The report, slides and video are due Dec 9 at 10 pm, and the presentation is Dec 10.

1. **Nov 17–19, interfaces and stubs:** agree on this doc, set up the repo, and have each owner commit stubs that return correctly sized dummy outputs. `runtests('tests')` runs (and fails) end to end.
2. **Nov 20–25, modules:** build each module against stubs and fixtures until its own tests pass. Thanksgiving is Nov 26, so plan around it.
3. **Nov 27–Dec 1, first integration:** run Ex. 5.1 (point agents, no obstacles) end to end, then Ex. 5.3 (obstacles). Gate: L(t) is non-increasing and no collisions occur.
4. **Dec 2–4, cars and assessment:** run Ex. 7.1, the gradient check, the local-minimum search and the parameter sweeps.
5. **Dec 5–9, deliverables:** final figures, animation, report (with MATLAB code in the appendix), slides and the recorded video.

**Decisions to make this week**

- [ ] Who owns integration and the main branch (suggestion: the Module 4 owner)
- [ ] Obstacle positions and initial conditions for each example
- [ ] Solver choice (`ode45` or `ode15s`) after a quick stiffness test
- [ ] Which assessment experiments go in the 3-minute presentation
