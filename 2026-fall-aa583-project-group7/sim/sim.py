"""Module 4: simulation, metrics and parameter sweeps."""

import dataclasses
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from interfaces.interfaces import (
    EventReason, Events, Model, Results, Scenario, SimOpts,
)
from lyap.lyap import in_domain, lyap_gradient, lyap_value
from models.models import car_controller, swarm_rhs
from scenarios.scenario_utils import pack_state, unpack_state

Rhs = Callable[[float, np.ndarray, Scenario], np.ndarray]


# --------------------------------------------------------------------------- geometry

def _gaps(P: np.ndarray, scn: Scenario) -> tuple[float, list[int], float]:
    """Smallest disk gap over agent pairs and over agent-obstacle pairs.

    Returns:
        tuple: ``(gap, involved, pair_gap)`` where ``gap`` is the smaller of
        the two minima (<= 0 means contact), ``involved`` the indices of the
        offending pair (obstacle k is reported as ``n + k``), and
        ``pair_gap`` the agent-agent minimum alone.
    """
    n = scn.n
    d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1) - 2 * scn.ra
    d[np.tril_indices(n)] = np.inf  # each pair once, no self-pairs
    pair_best = float(d.min()) if n > 1 else np.inf
    best, involved = pair_best, []
    if n > 1:
        i, j = np.unravel_index(np.argmin(d), d.shape)
        involved = [int(i), int(j)]
    if scn.m > 0:
        dobs = np.linalg.norm(P[:, None, :] - scn.obs[None, :, :2], axis=-1) - (scn.obs[None, :, 2] + scn.ra)
        if dobs.min() < best:
            i, k = np.unravel_index(np.argmin(dobs), dobs.shape)
            best, involved = float(dobs.min()), [int(i), n + int(k)]
    return float(best), involved, pair_best


def _centroid_gap(P: np.ndarray, scn: Scenario) -> float:
    """Distance from the centroid to the target disk (<= 0 means arrived)."""
    return float(np.linalg.norm(P.mean(axis=0) - scn.target.c) - scn.target.r)


# --------------------------------------------------------------------------- events

def sim_events(
    t: float, z: np.ndarray, scn: Scenario, opts: SimOpts, rhs: Rhs = swarm_rhs
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Event functions ``[arrival, collision, stall]`` (MATLAB ``odeset`` style).

    Returns:
        tuple: ``(value, isterminal, direction)``, each shape (3,). Each
        event fires when its value crosses zero downward.

        - arrival: centroid distance to the target disk
        - collision: smallest disk gap (agent-agent or agent-obstacle)
        - stall: ``max(max_speed - stall_speed, -arrival_gap)``, so it only
          fires while the centroid is still outside the target (unless
          ``opts.stop_on_arrival`` is False). Events
          detect downward crossings, so a run that starts already below
          ``stall_speed`` never fires it.
    """
    P, _ = unpack_state(z, scn)
    arrival = _centroid_gap(P, scn)
    collision = _gaps(P, scn)[0]
    if in_domain(P, scn):
        dP, _ = unpack_state(rhs(t, z, scn), scn)
        speed = float(np.max(np.linalg.norm(dP, axis=1)))
    else:
        speed = np.inf
    stall = max(speed - opts.stall_speed, -arrival if opts.stop_on_arrival else -np.inf)
    return np.array([arrival, collision, stall]), np.ones(3), -np.ones(3)


# --------------------------------------------------------------------------- run

def run_sim(scn: Scenario, simopts: SimOpts | None = None, rhs: Rhs = swarm_rhs) -> Results:
    """Integrate the closed-loop swarm and log the run.

    Stops at the first of arrival, collision, stall or ``t_final``. Output
    samples whose state leaves the Lyapunov domain (the contact instant of a
    collision) are dropped, since L is undefined there; ``events.t_stop``
    still records the exact stop time.

    Args:
        scn: Scenario to run.
        simopts: Solver and event options; defaults to ``SimOpts()``.
        rhs: Right-hand side ``rhs(t, z, scn)``. Defaults to ``swarm_rhs``;
            tests pass stubs.

    Returns:
        Results: Logged run. ``U`` holds ``(v, w)`` (velocities for the point
        model; speed and turn rate for cars).
    """
    opts = simopts or SimOpts()
    t_end = scn.t_final if opts.t_final is None else opts.t_final

    def safe_rhs(t, z):
        P, _ = unpack_state(z, scn)
        if not in_domain(P, scn):
            return np.zeros_like(z)
        return rhs(t, z, scn)

    cache: dict = {}

    def event_values(t, z):
        key = (t, z.tobytes())
        if cache.get("key") != key:  # the three events share one evaluation
            cache["key"], cache["val"] = key, sim_events(t, z, scn, opts, rhs)[0]
        return cache["val"]

    event_fns = []
    for idx in range(3):
        def fn(t, z, idx=idx):
            return event_values(t, z)[idx]
        fn.terminal, fn.direction = (opts.stop_on_arrival or idx != 0), -1
        event_fns.append(fn)

    z0 = pack_state(scn.P0, scn.th0, scn)
    sol = solve_ivp(
        safe_rhs, (0.0, t_end), z0, method=opts.solver, rtol=opts.rtol,
        atol=opts.atol, max_step=opts.max_step, events=event_fns, dense_output=True,
    )
    t_stop = float(sol.t[-1])
    fired = [i for i, te in enumerate(sol.t_events)
             if len(te) > 0 and (opts.stop_on_arrival or i != 0)]

    if fired:
        reason = (EventReason.ARRIVAL, EventReason.COLLISION, EventReason.STALL)[min(fired)]
    else:
        reason = EventReason.TIME_LIMIT
    P_stop, _ = unpack_state(sol.y[:, -1], scn)
    involved = _gaps(P_stop, scn)[1] if reason == EventReason.COLLISION else []

    grid = np.append(np.arange(0.0, t_stop, opts.output_dt), t_stop)
    grid = grid[np.concatenate(([True], np.diff(grid) > 1e-12))]
    Z = sol.sol(grid)

    keep, P_log, th_log, U_log, L_log, dL_log = [], [], [], [], [], []
    for k, t in enumerate(grid):
        P, th = unpack_state(Z[:, k], scn)
        if not in_domain(P, scn):
            continue
        F, G = lyap_gradient(P, scn)
        dP, _ = unpack_state(rhs(t, Z[:, k], scn), scn)
        if scn.model == Model.CAR:
            v, w, _ = car_controller(P, th, scn)
            U = np.column_stack((v, w))
        else:
            U = dP
        keep.append(k)
        P_log.append(P)
        th_log.append(th)
        U_log.append(U)
        L_log.append(lyap_value(P, scn)[0])
        dL_log.append(float(np.sum(F * dP[:, 0] + G * dP[:, 1])))

    return Results(
        t=grid[keep],
        P=np.stack(P_log, axis=2),
        th=np.stack(th_log, axis=1) if scn.model == Model.CAR else None,
        U=np.stack(U_log, axis=2),
        L=np.array(L_log),
        dL=np.array(dL_log),
        events=Events(reason=reason, t_stop=t_stop, agents=involved),
        scn=scn,
    )


# --------------------------------------------------------------------------- metrics

def compute_metrics(res: Results) -> dict[str, float | bool]:
    """Summary metrics of one run.

    Returns:
        dict with keys

        - ``min_agent_dist``: smallest center-to-center distance between agents
        - ``min_obstacle_clearance``: smallest gap between an agent disk and an
          obstacle disk (``nan`` without obstacles)
        - ``final_centroid_error``: distance from the final centroid to the
          target center
        - ``arrival_time``: stop time if the run ended in arrival, else ``nan``
        - ``max_speed``: largest agent speed (point model: norm of
          ``(v, w)``; car model: ``|v|``)
        - ``L_nonincreasing``: whether L never rose by more than 1e-6 of L(0)
    """
    scn, P = res.scn, res.P
    n, K = P.shape[0], P.shape[2]

    dist = np.linalg.norm(P[:, None, :, :] - P[None, :, :, :], axis=2)  # (n, n, K)
    iu = np.triu_indices(n, k=1)
    min_agent = float(dist[iu].min()) if n > 1 else np.nan

    if scn.m > 0:
        d_obs = np.linalg.norm(P[:, None, :, :] - scn.obs[None, :, :2, None], axis=2)
        clearance = float((d_obs - (scn.obs[None, :, 2, None] + scn.ra)).min())
    else:
        clearance = np.nan

    centroid_end = P[:, :, -1].mean(axis=0)
    speed = np.abs(res.U[:, 0, :]) if scn.model == Model.CAR else np.linalg.norm(res.U, axis=1)

    return {
        "min_agent_dist": min_agent,
        "min_obstacle_clearance": clearance,
        "final_centroid_error": float(np.linalg.norm(centroid_end - scn.target.c)),
        "arrival_time": res.events.t_stop if res.events.reason == EventReason.ARRIVAL else np.nan,
        "max_speed": float(speed.max()),
        "L_nonincreasing": bool(K < 2 or np.all(np.diff(res.L) <= 1e-6 * abs(res.L[0]))),
    }


# --------------------------------------------------------------------------- sweeps

_GAIN_SCALARS = {"alpha"}
_GAIN_UNIFORM = {"gamma", "mu", "phi", "beta", "lambda"}


def _apply(scn: Scenario, name: str, value) -> Scenario:
    """Copy of ``scn`` with one swept parameter set (gains are set uniformly)."""
    scn = dataclasses.replace(scn, gains=dataclasses.replace(scn.gains))
    if name in _GAIN_SCALARS:
        scn.gains.alpha = float(value)
    elif name in _GAIN_UNIFORM:
        if name == "mu":  # the paper sets phi_i = mu_i
            scn.gains.phi = np.full_like(scn.gains.phi, float(value))
        key = "lambda_" if name == "lambda" else name
        setattr(scn.gains, key, np.full_like(getattr(scn.gains, key), float(value)))
    else:
        setattr(scn, name, value)
    return scn


def run_sweep(
    base: Scenario,
    grid: dict[str, list],
    simopts: SimOpts | None = None,
    builder: Callable[[int], Scenario] | None = None,
) -> list[dict]:
    """Run the full cross product of ``grid`` and collect metrics.

    Args:
        base: Scenario to vary.
        grid: ``{name: values}``. ``name`` is a gain (``alpha``, ``gamma``,
            ``mu`` (also sets ``phi``, as in the paper), ``phi``, ``beta``,
            ``lambda``; set uniformly) or a
            ``Scenario`` field. ``seed`` needs ``builder``.
        simopts: Options shared by every run.
        builder: ``builder(seed) -> Scenario``; used as the base for each
            swept seed (the initial positions depend on the seed).

    Returns:
        list[dict]: One row per run: the swept values plus the
        ``compute_metrics`` entries and ``reason`` (the stop reason).
    """
    names = list(grid)
    if "seed" in grid and builder is None:
        raise ValueError("Sweeping 'seed' requires a builder(seed) -> Scenario.")
    rows = []
    for combo in np.array(np.meshgrid(*[np.arange(len(grid[k])) for k in names], indexing="ij")).reshape(len(names), -1).T:
        values = {k: grid[k][i] for k, i in zip(names, combo)}
        scn = builder(values["seed"]) if "seed" in values else base
        for k, v in values.items():
            if k != "seed":
                scn = _apply(scn, k, v)
        res = run_sim(scn, simopts)
        rows.append({**values, "reason": str(res.events.reason), **compute_metrics(res)})
    return rows
