from interfaces.interfaces import Scenario, Target, Gains, Car, Model
import numpy as np


# Runs also stop early on Module 4's arrival/stall events, so this is an upper
# bound. With mu_i = 0.001 the paper's speed plot (Fig. 2b) runs to t ~ 60.
DEFAULT_T_FINAL = 100.0
MAX_START_TRIES = 1000
# Start-region radius for the obstacle examples (Figs. 4, 7: agents span about
# z2 in [5, 65] around the centroid start).
START_RADIUS = 30.0


# --------------------------------------------------------------------------- helpers

def _resolve_seed(seed: int | None) -> int:
    """Return ``seed``, or draw a fresh one so it can be stored in the scenario.

    Every scenario records the integer seed that actually produced it, so any
    run can be reproduced from its ``scn`` alone.
    """
    if seed is not None:
        return int(seed)
    return int(np.random.SeedSequence().entropy % (2**32))


def _paper_gains(
    n: int,
    m: int,
    beta: float = 50.0,
    mu: float | np.ndarray = 0.001,
    lam: float = 100.0,
) -> Gains:
    """Paper default gains, sized for ``n`` agents and ``m`` obstacles.

    Args:
        n: Number of agents.
        m: Number of obstacles.
        beta: Inter-agent repulsion gain beta_ij (50 in Exs. 5.1/5.3, 10 in 5.2).
        mu: Velocity gain mu_i, scalar or shape (n,). The paper sets
            phi_i = mu_i, so ``phi`` is a copy of ``mu``.
        lam: Obstacle repulsion gain lambda_ik.

    Returns:
        Gains: alpha = 1, gamma_i = 1, and the given beta, mu = phi, lambda.
    """
    mu_arr = np.broadcast_to(np.asarray(mu, dtype=float), (n,)).copy()
    return Gains(
        alpha=1.0,
        gamma=np.ones(n),
        mu=mu_arr,
        phi=mu_arr.copy(),
        beta=np.full((n, n), float(beta)),
        lambda_=np.full((n, m), float(lam)),
    )


def _start_is_collision_free(P0: np.ndarray, ra: float, obs: np.ndarray) -> bool:
    """True if every Q_ij > 0 and W_ik > 0 at the given positions.

    Q_ij > 0 means agent disks do not touch: ||p_i - p_j|| > 2 ra (strict).
    W_ik > 0 means no agent disk touches obstacle k: ||p_i - o_k|| > r_Ok + ra.
    """
    diff = P0[:, None, :] - P0[None, :, :]              # (n, n, 2)
    dist = np.linalg.norm(diff, axis=-1)                # (n, n)
    iu = np.triu_indices(P0.shape[0], k=1)
    if np.any(dist[iu] <= 2 * ra):
        return False
    if obs.shape[0] > 0:
        d_obs = np.linalg.norm(P0[:, None, :] - obs[None, :, :2], axis=-1)  # (n, m)
        if np.any(d_obs <= obs[None, :, 2] + ra):
            return False
    return True


def _sample_valid_start(
    n: int,
    ra: float,
    center: np.ndarray,
    obs: np.ndarray,
    rng: np.random.Generator,
    radius: float | None = None,
    max_tries: int = MAX_START_TRIES,
) -> np.ndarray:
    """Draw collision-free initial positions in a disk around ``center``.

    Each attempt draws new positions from ``rng`` (the same generator is
    advanced every time), so retries actually differ.

    Args:
        n: Number of agents.
        ra: Agent radius.
        center: Center of the sampling disk, shape (2,).
        obs: Obstacles, shape (m, 3).
        rng: Random generator; advanced by every attempt.
        radius: Sampling disk radius; defaults to 10 * ra * sqrt(n).
        max_tries: Attempts before giving up.

    Returns:
        np.ndarray: Positions, shape (n, 2), with every Q_ij > 0 and W_ik > 0.

    Raises:
        ValueError: If no valid configuration is found in ``max_tries`` attempts.
    """
    center = np.asarray(center, dtype=float)
    for _ in range(max_tries):
        P0 = generate_random_positions_radial(n, ra, rng=rng, radius=radius) + center
        if _start_is_collision_free(P0, ra, obs):
            return P0
    raise ValueError(
        f"No collision-free start for n={n}, ra={ra} around {center} "
        f"after {max_tries} attempts; try a larger sampling radius or move the start."
    )


# --------------------------------------------------------------------------- random draws

def generate_random_positions_square(
    n: int, ra: float, rng: np.random.Generator | int | None = None
) -> np.ndarray:
    """Generate random positions for ``n`` agents in a square domain.

    The square has side 10 * ra * sqrt(n). Positions are not guaranteed to be
    collision-free; use ``check_for_scenario_collisions`` to verify.

    Args:
        n: Number of agents.
        ra: Agent radius.
        rng: A ``np.random.Generator`` (advanced in place), an integer seed,
            or ``None`` for fresh entropy.

    Returns:
        np.ndarray: Random positions, shape (n, 2).
    """
    rng = np.random.default_rng(rng)
    side = 10 * ra * np.sqrt(n)
    return rng.random((n, 2)) * side


def generate_random_positions_radial(
    n: int,
    ra: float,
    rng: np.random.Generator | int | None = None,
    radius: float | None = None,
) -> np.ndarray:
    """Generate positions uniformly distributed over a disk centered at the origin.

    Radii are drawn as R * sqrt(U), which spreads points evenly over the disk
    area (R * U would bunch them near the center). Positions are not
    guaranteed to be collision-free; use ``check_for_scenario_collisions``.

    Args:
        n: Number of agents.
        ra: Agent radius.
        rng: A ``np.random.Generator`` (advanced in place), an integer seed,
            or ``None`` for fresh entropy.
        radius: Disk radius R; defaults to 10 * ra * sqrt(n).

    Returns:
        np.ndarray: Random positions, shape (n, 2).
    """
    rng = np.random.default_rng(rng)
    R = 10 * ra * np.sqrt(n) if radius is None else radius
    angles = rng.random(n) * 2 * np.pi
    radii = R * np.sqrt(rng.random(n))
    return np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))


def generate_random_headings(n: int, rng: np.random.Generator | int | None = None) -> np.ndarray:
    """Generate headings uniformly in [0, 2*pi).

    Args:
        n: Number of agents.
        rng: A ``np.random.Generator`` (advanced in place), an integer seed,
            or ``None`` for fresh entropy.

    Returns:
        np.ndarray: Headings in radians, shape (n,).
    """
    rng = np.random.default_rng(rng)
    return rng.random(n) * 2 * np.pi


# --------------------------------------------------------------------------- builders

def make_scenario(start_center: np.ndarray | None = None, **overrides) -> Scenario:
    """Build a validated scenario, starting from the paper's default values.

    Defaults follow Kumar et al. (2015): alpha = 1, gamma_i = 1,
    beta_ij = 50, lambda_ik = 100, mu_i = phi_i = 0.001, and the Section VII
    car parameters. Any field of ``Scenario`` can be overridden by keyword.

    Fields that depend on others are rebuilt unless you override them too:
    ``m`` follows ``obs``; ``gains`` is resized when ``n`` or ``obs``/``m``
    change; ``P0`` is drawn collision-free around ``start_center`` using
    ``seed``; ``th0`` is zeros (point model) or random (car model).

    Args:
        start_center: Center of the disk initial positions are drawn from,
            shape (2,). Defaults to the origin. Ignored if ``P0`` is given.
        **overrides: Scenario fields to replace, e.g. ``n=15``,
            ``model=Model.CAR``, ``obs=np.array([[60, 70, 5]])``.

    Returns:
        Scenario: A scenario that passes ``validate_scenario``.

    Raises:
        ValueError: If an override names an unknown field, if no
            collision-free start can be drawn, or if the resulting scenario
            fails validation. The message says which check failed.
    """
    scn = Scenario.make_default()
    unknown = [k for k in overrides if not hasattr(scn, k)]
    if unknown:
        raise ValueError(f"Unknown Scenario field(s): {unknown}")
    for key, value in overrides.items():
        setattr(scn, key, value)

    if "obs" in overrides and "m" not in overrides:
        scn.m = scn.obs.shape[0]
    if "gains" not in overrides and any(k in overrides for k in ("n", "m", "obs")):
        scn.gains = _paper_gains(scn.n, scn.m)

    scn.seed = _resolve_seed(overrides.get("seed", scn.seed))
    rng = np.random.default_rng(scn.seed)

    if "P0" not in overrides:
        center = np.zeros(2) if start_center is None else start_center
        scn.P0 = _sample_valid_start(scn.n, scn.ra, center, scn.obs, rng)
    if "th0" not in overrides:
        scn.th0 = generate_random_headings(scn.n, rng) if scn.model == Model.CAR else np.zeros(scn.n)

    ok, msg = validate_scenario(scn)
    if not ok:
        raise ValueError(f"Invalid scenario: {msg}")
    return scn


def scn_ex5_1(seed: int | None = None) -> Scenario:
    """Example 5.1: 10 point agents, no obstacles (parallel formation).

    Gains: alpha = 1, gamma_i = 1, beta_ij = 50, mu_i = phi_i = 0.001.
    Target and start region are our measurements from Fig. 1
    (docs/kumar2015_equations.md, Section 6). The paper randomizes the
    start, so record ``seed`` in the report.

    Args:
        seed: Random seed; if ``None``, a fresh one is drawn and stored in
            the returned scenario.

    Returns:
        Scenario: The Example 5.1 setup.
    """
    seed = _resolve_seed(seed)
    rng = np.random.default_rng(seed)
    n, ra = 10, 1.0
    obs = np.empty((0, 3))

    start_center = np.array([49.0, 30.0])

    return Scenario(
        name="Example 5.1",
        model=Model.POINT,
        n=n,
        m=0,
        ra=ra,
        target=Target(c=np.array([72.0, 120.0]), r=10.0),
        obs=obs,
        gains=_paper_gains(n, 0, beta=50.0),
        car=None,
        P0=_sample_valid_start(n, ra, start_center, obs, rng),
        th0=np.zeros(n),  # unused by the point model, but the field is required
        t_final=DEFAULT_T_FINAL,
        seed=seed,
    )


def scn_ex5_2(seed: int | None = None) -> Scenario:
    """Example 5.2: 20 point agents, no obstacles (emergent leader).

    Gains: alpha = 1, gamma_i = 1, beta_ij = 10, with mu_i drawn uniformly
    from [0.001, 0.003] per agent and phi_i = mu_i, as in the paper.

    Args:
        seed: Random seed; if ``None``, a fresh one is drawn and stored in
            the returned scenario.

    Returns:
        Scenario: The Example 5.2 setup.
    """
    seed = _resolve_seed(seed)
    rng = np.random.default_rng(seed)
    n, ra = 20, 1.0
    obs = np.empty((0, 3))

    mu = rng.uniform(0.001, 0.003, n)
    start_center = np.array([57.0, 37.0])  # Fig. 3 centroid start

    return Scenario(
        name="Example 5.2",
        model=Model.POINT,
        n=n,
        m=0,
        ra=ra,
        target=Target(c=np.array([79.0, 120.0]), r=10.0),
        obs=obs,
        gains=_paper_gains(n, 0, beta=10.0, mu=mu),
        car=None,
        P0=_sample_valid_start(n, ra, start_center, obs, rng),
        th0=np.zeros(n),
        t_final=DEFAULT_T_FINAL,
        seed=seed,
    )


def scn_ex5_3(seed: int | None = None) -> Scenario:
    """Example 5.3: 15 point agents with obstacles (split and rejoin).

    Gains: alpha = 1, gamma_i = 1, beta_ij = 50, lambda_ik = 100,
    mu_i = phi_i = 0.001. Target, obstacles and start region are our
    measurements from Fig. 4 (docs/kumar2015_equations.md, Section 6),
    good to about +-2 units. The swarm starts below the obstacles.

    Args:
        seed: Random seed; if ``None``, a fresh one is drawn and stored in
            the returned scenario.

    Returns:
        Scenario: The Example 5.3 setup.
    """
    seed = _resolve_seed(seed)
    rng = np.random.default_rng(seed)
    n, ra = 15, 1.0
    obs_r = 4.5
    obs = np.array([
        [19.0, 78.0, obs_r],
        [49.0, 79.0, obs_r],
        [71.0, 70.0, obs_r],
        [97.0, 83.0, obs_r],
    ])
    m = obs.shape[0]
    start_center = np.array([56.0, 33.0])

    return Scenario(
        name="Example 5.3",
        model=Model.POINT,
        n=n,
        m=m,
        ra=ra,
        target=Target(c=np.array([47.0, 120.0]), r=10.0),
        obs=obs,
        gains=_paper_gains(n, m, beta=50.0, lam=100.0),
        car=None,
        P0=_sample_valid_start(n, ra, start_center, obs, rng, radius=START_RADIUS),
        th0=np.zeros(n),
        t_final=DEFAULT_T_FINAL,
        seed=seed,
    )


def scn_ex7_1(seed: int | None = None) -> Scenario:
    """Example 7.1: 10 car-like vehicles through a narrow gap (tunnelling).

    Gains: alpha = 1, gamma_i = 1, beta_ij = 50, lambda_ik = 100.
    Car parameters: l = 1, eta = 2, eps1 = eps2 = 0.1, rv = 1.25,
    vmax = 1.8, chi = 1. Obstacle positions are read approximately from
    Fig. 7 of the paper.

    Args:
        seed: Random seed; if ``None``, a fresh one is drawn and stored in
            the returned scenario.

    Returns:
        Scenario: The Example 7.1 setup, with ``model=Model.CAR``.
    """
    seed = _resolve_seed(seed)
    rng = np.random.default_rng(seed)
    n = 10
    car = Car(l=1.0, eta=2.0, eps1=0.1, eps2=0.1, rv=1.25, vmax=1.8, chi=1.0)
    ra = car.rv  # enclosing-circle radius; the paper does not say (see notes)
    obs_r = 4.5
    centers = np.array([
        [23.0, 56.0], [45.0, 59.0], [47.0, 53.0], [57.0, 68.0],
        [74.0, 77.0], [77.0, 71.0], [85.0, 40.0], [60.0, 28.0],
    ])
    obs = np.column_stack((centers, np.full(len(centers), obs_r)))
    m = obs.shape[0]
    start_center = np.array([54.0, 40.0])

    return Scenario(
        name="Example 7.1",
        model=Model.CAR,
        n=n,
        m=m,
        ra=ra,
        target=Target(c=np.array([76.0, 117.0]), r=10.0),
        obs=obs,
        gains=_paper_gains(n, m, beta=50.0, lam=100.0),
        car=car,
        P0=_sample_valid_start(n, ra, start_center, obs, rng, radius=START_RADIUS),
        th0=generate_random_headings(n, rng),
        t_final=DEFAULT_T_FINAL,
        seed=seed,
    )


# --------------------------------------------------------------------------- state layout

def pack_state(P: np.ndarray, th: np.ndarray | None, scn: Scenario) -> np.ndarray:
    """Pack positions (and headings) into the flat ODE state vector.

    Uses the paper's ordering: ``[x1, y1, x2, y2, ...]`` for the point model
    and ``[x1, y1, th1, x2, y2, th2, ...]`` for the car model. This and
    ``unpack_state`` are the only functions that know this layout.

    Args:
        P: Agent positions, shape (n, 2).
        th: Agent headings in radians, shape (n,). Ignored (may be ``None``)
            for the point model.
        scn: Scenario; ``scn.model`` selects the layout.

    Returns:
        np.ndarray: State vector, shape (2n,) for the point model or
        (3n,) for the car model.

    Raises:
        ValueError: If shapes do not match ``scn.n``, or ``th`` is missing
            for the car model.
    """
    P = np.asarray(P, dtype=float)
    if P.shape != (scn.n, 2):
        raise ValueError(f"P has shape {P.shape}, expected {(scn.n, 2)}.")
    k = 2 if scn.model == Model.POINT else 3
    z = np.empty(k * scn.n)
    z[0::k] = P[:, 0]
    z[1::k] = P[:, 1]
    if scn.model == Model.CAR:
        if th is None:
            raise ValueError("Headings must be provided for the car model.")
        th = np.asarray(th, dtype=float)
        if th.shape != (scn.n,):
            raise ValueError(f"th has shape {th.shape}, expected {(scn.n,)}.")
        z[2::k] = th
    return z


def unpack_state(z: np.ndarray, scn: Scenario) -> tuple[np.ndarray, np.ndarray | None]:
    """Split the flat ODE state vector back into positions and headings.

    Inverse of ``pack_state``: ``unpack_state(pack_state(P, th, scn), scn)``
    returns ``(P, th)`` exactly. The returned arrays are copies, so modifying
    them never changes ``z``.

    Args:
        z: State vector, shape (2n,) or (3n,) depending on ``scn.model``.
        scn: Scenario; ``scn.model`` selects the layout.

    Returns:
        tuple: ``(P, th)`` where ``P`` has shape (n, 2) and ``th`` has shape
        (n,) for the car model, or is ``None`` for the point model.

    Raises:
        ValueError: If ``z`` has the wrong length for ``scn``.
    """
    z = np.asarray(z, dtype=float)
    k = 2 if scn.model == Model.POINT else 3
    expected = k * scn.n
    if z.size != expected:
        raise ValueError(f"State vector length {z.size} does not match expected {expected}.")
    P = np.column_stack((z[0::k], z[1::k]))  # column_stack copies
    th = z[2::k].copy() if scn.model == Model.CAR else None
    return P, th


# --------------------------------------------------------------------------- validation

def check_for_scenario_collisions(scn: Scenario) -> bool:
    """Check that a scenario has no collisions at t = 0.

    Checks:
        * Every Q_ij > 0: no two agent disks touch or overlap.
        * Every W_ik > 0: no agent disk touches or overlaps an obstacle.

    Args:
        scn: Scenario to check.

    Returns:
        bool: ``True`` if both checks pass; otherwise ``False``.
    """
    return _start_is_collision_free(scn.P0, scn.ra, scn.obs)


def validate_scenario(scn: Scenario) -> tuple[bool, str]:
    """Check that a scenario is consistent and starts in the safe domain.

    Checks, in order (the first failure is reported):
        * ``model`` is a ``Model``, and ``car`` is set exactly when the model
          is ``Model.CAR``.
        * ``n``, ``m``, ``ra``, ``t_final`` and the target radius are positive
          (``m`` may be 0), and ``m`` matches ``obs``.
        * Array shapes match ``n`` and ``m``: ``P0`` (n, 2), ``th0`` (n,),
          ``obs`` (m, 3), ``target.c`` (2,), ``gamma``/``mu``/``phi`` (n,),
          ``beta`` (n, n), ``lambda_`` (n, m).
        * All gains and obstacle radii are positive.
        * No collisions at t = 0 (see ``check_for_scenario_collisions``).

    Args:
        scn: Scenario to check.

    Returns:
        tuple: ``(ok, msg)``. ``ok`` is ``True`` if every check passes;
        otherwise ``msg`` names the first failing check.
    """
    if not isinstance(scn.model, Model):
        return False, f"model must be a Model, got {scn.model!r}"
    if (scn.model == Model.CAR) != (scn.car is not None):
        return False, "car must be set exactly when model is Model.CAR"

    n, m = scn.n, scn.m
    if n < 1:
        return False, f"n must be at least 1, got {n}"
    if m < 0:
        return False, f"m must be non-negative, got {m}"
    if scn.ra <= 0:
        return False, f"ra must be positive, got {scn.ra}"
    if scn.t_final <= 0:
        return False, f"t_final must be positive, got {scn.t_final}"
    if scn.target.r <= 0:
        return False, f"target radius must be positive, got {scn.target.r}"

    g = scn.gains
    shapes = {
        "P0": (np.shape(scn.P0), (n, 2)),
        "th0": (np.shape(scn.th0), (n,)),
        "obs": (np.shape(scn.obs), (m, 3)),
        "target.c": (np.shape(scn.target.c), (2,)),
        "gains.gamma": (np.shape(g.gamma), (n,)),
        "gains.mu": (np.shape(g.mu), (n,)),
        "gains.phi": (np.shape(g.phi), (n,)),
        "gains.beta": (np.shape(g.beta), (n, n)),
        "gains.lambda_": (np.shape(g.lambda_), (n, m)),
    }
    for name, (got, want) in shapes.items():
        if got != want:
            return False, f"{name} has shape {got}, expected {want}"

    if g.alpha <= 0:
        return False, f"gains.alpha must be positive, got {g.alpha}"
    for name in ("gamma", "mu", "phi", "beta", "lambda_"):
        arr = np.asarray(getattr(g, name))
        if arr.size and np.any(arr <= 0):
            return False, f"gains.{name} must be all positive"
    if m and np.any(scn.obs[:, 2] <= 0):
        return False, "obstacle radii must be positive"

    if not check_for_scenario_collisions(scn):
        return False, "collision at t = 0: some Q_ij <= 0 or W_ik <= 0"
    return True, ""
