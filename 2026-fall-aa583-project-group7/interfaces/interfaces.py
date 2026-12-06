"""Shared data contract between modules: ``Scenario`` in, ``Results`` out.

Equation numbers refer to Kumar, Vanualailai & Sharma (2015); see
``docs/kumar2015_equations.md``. Field names mirror the MATLAB structs in
``docs/Swarm Simulator Module Plan.md`` (``lambda_`` is ``lambda`` there).
"""
from dataclasses import dataclass
from enum import StrEnum, auto

import numpy as np


class EventReason(StrEnum):
    ARRIVAL = auto()
    COLLISION = auto()
    TIME_LIMIT = auto()
    STALL = auto()

class Model(StrEnum):
    POINT = auto()
    CAR = auto()

@dataclass
class Events:
    reason: EventReason
    t_stop: float
    agents: list[int]

@dataclass
class Car:
    """Car-model parameters for one swarm simulation run (Section VI-VII).

    Only ``eta``, ``vmax`` and ``chi`` enter the equations (19)-(23); the
    other geometry values are kept for drawing and for choosing ``Scenario.ra``.

    Attributes:
        l (float): Vehicle length (Fig. 6).
        eta (float): Distance parameter in the kinematics (19): the reference
            point tracks a point eta / 2 ahead of the axle.
        eps1 (float): Vehicle dimension (Fig. 6).
        eps2 (float): Vehicle dimension (Fig. 6).
        rv (float): Radius of the circle enclosing the vehicle.
        vmax (float): Maximum translational speed, used in kappa_i (23).
        chi (float): Positive constant in kappa_i (23) and the bounds (22).
    """
    l: float  # noqa: E741 (the paper's name)
    eta: float
    eps1: float
    eps2: float
    rv: float
    vmax: float
    chi: float


@dataclass
class Gains:
    """Controller gains for one swarm simulation run.

    Attributes:
        alpha (float): Centroid-to-target attraction gain in L, eqs. (9), (15).
        gamma (np.ndarray): Cohesion gain on R_i (attraction to the swarm
            centroid), shape (n,).
        mu (np.ndarray): Velocity gain of the x-input, ``v_i = -mu_i f_i``
            (12), (18), shape (n,). Unused by the car model.
        phi (np.ndarray): Velocity gain of the y-input, ``w_i = -phi_i g_i``,
            shape (n,). Unused by the car model.
        beta (np.ndarray): Inter-agent repulsion gains beta_ij, shape (n, n).
        lambda_ (np.ndarray): Obstacle repulsion gains lambda_ik, shape (n, m).
    """
    alpha: float
    gamma: np.ndarray
    mu: np.ndarray
    phi: np.ndarray
    beta: np.ndarray
    lambda_: np.ndarray

    def __post_init__(self):
        """Check that the shapes of the arrays are consistent with n and m."""
        n = self.gamma.shape[0]
        assert self.mu.shape == (n,)
        assert self.phi.shape == (n,)
        assert self.beta.shape == (n, n)
        m = self.lambda_.shape[1]
        assert self.lambda_.shape == (n, m)


@dataclass
class Target:
    """Target disk for the swarm centroid.

    Attributes:
        c (np.ndarray): Center of the target disk, shape (2,).
        r (float): Radius of the target disk.
    """
    c: np.ndarray
    r: float

    def __post_init__(self):
        """Check that the center is a 2D vector."""
        assert self.c.shape == (2,)


@dataclass
class Scenario:
    """Scene definition for one swarm simulation run.

    Holds everything needed to reproduce a run: the agent model, agent and
    obstacle geometry, controller gains, and the initial state.

    Attributes:
        name (str): Scenario identifier, e.g. ``'ex5_3_split_rejoin'``.
        model (Model): Agent model, either ``Model.POINT`` or ``Model.CAR``.
        n (int): Number of agents.
        m (int): Number of obstacles.
        ra (float): Agent disk radius r_a used in Q_ij (8) and W_ik (14).
            The paper does not say which radius cars use; we take the
            enclosing-circle radius ``car.rv`` (see ``docs/notes.md``).
        target (Target): Target disk for the swarm centroid, with center
            ``c`` (shape (2,)) and radius ``r``.
        obs (np.ndarray): Obstacles, shape (m, 3). Each row is
            ``[o_k1, o_k2, r_Ok]`` (center x, center y, radius).
        gains (Gains): Controller gains: ``alpha`` (float); ``gamma``,
            ``mu``, ``phi`` (shape (n,)); ``beta`` (shape (n, n));
            ``lambda_`` (shape (n, m)).
        car (Car | None): Car-model parameters ``l``, ``eta``,
            ``eps1``, ``eps2``, ``rv``, ``vmax``, ``chi``. ``None`` for the
            point model.
        P0 (np.ndarray): Initial positions, shape (n, 2).
        th0 (np.ndarray): Initial headings in radians, shape (n,).
        t_final (float): Simulation run length.
        seed (int): Random seed used to build the scenario.
    """
    name: str
    model: Model
    n: int
    m: int
    ra: float
    target: Target
    obs: np.ndarray
    gains: Gains
    car: Car | None
    P0: np.ndarray
    th0: np.ndarray
    t_final: float
    seed: int

    def __post_init__(self):
        """Check that the shapes of the arrays are consistent with n and m."""
        assert self.obs.shape == (self.m, 3)
        assert self.P0.shape == (self.n, 2)
        assert self.th0.shape == (self.n,)
        if self.model == Model.CAR:
            assert self.car is not None

    @staticmethod
    def make_default() -> "Scenario":
        """Return the default scenario: 10 point agents, no obstacles.

        The default values follow Kumar et al. (2015): alpha = 1, gamma_i = 1,
        beta_ij = 50, lambda_ik = 100, mu_i = phi_i = 0.001, and the Section VII
        car parameters. The target position and initial positions are our
        choices (the paper does not specify them).

        Returns:
            Scenario: The default scenario (n = 10, m = 0).
        """
        return Scenario(
            name="",
            model=Model.POINT,
            n=10,
            m=0,
            ra=1.0,
            target=Target(c=np.array([0, 0]), r=1.0),
            obs=np.empty((0, 3)),
            gains=Gains(
                alpha=1.0,
                gamma=np.ones(10),
                mu=np.full(10, 0.001),
                phi=np.full(10, 0.001),
                beta=np.full((10, 10), 50.0),
                lambda_=np.empty((10, 0)),
            ),
            car=None,
            P0=np.zeros((10, 2)),
            th0=np.zeros(10),
            t_final=10.0,
            seed=0,
        )


@dataclass
class Results:
    """Result of one swarm simulation run.

    Produced by ``run_sim`` (Module 4) and consumed by the plotting and
    animation functions (Module 5). Every time-indexed array shares the same
    K output times in ``t``.

    Attributes:
        t (np.ndarray): Output times, shape (K,), strictly increasing.
        P (np.ndarray): Agent positions over time, shape (n, 2, K).
            ``P[i, :, k]`` is agent i's (x, y) at time ``t[k]``.
        th (np.ndarray | None): Agent headings in radians, shape (n, K).
            ``None`` for the point model.
        U (np.ndarray): Commanded inputs over time, shape (n, 2, K).
            Point model: velocities (v_i, w_i). Car model: forward speed and
            turn rate (v_i, w_i).
        L (np.ndarray): Lyapunov function value along the run, shape (K,).
        dL (np.ndarray): Time derivative of L along the run, shape (K,).
            Should be <= 0 up to solver tolerance.
        events (Events): Why and when the run stopped: ``reason`` (one of
            ``'arrival'``, ``'collision'``, ``'time_limit'``, ``'stall'``)
            and ``t_stop`` (float). ``agents`` lists the agent (and obstacle)
            indices involved, if any.
        scn (Scenario): Copy of the scenario that produced this result.
    """
    t: np.ndarray
    P: np.ndarray
    th: np.ndarray | None
    U: np.ndarray
    L: np.ndarray
    dL: np.ndarray
    events: Events
    scn: Scenario


@dataclass
class SimOpts:
    """Options for ``run_sim`` (Module 4).

    Attributes:
        solver (str): ``scipy.integrate.solve_ivp`` method: ``'BDF'``
            (default; MATLAB ``ode15s``), ``'Radau'``, or ``'RK45'``
            (MATLAB ``ode45``). The car model is stiff: ``RK45`` takes
            about 20x longer on Example 7.1 for the same trajectory.
        rtol (float): Relative tolerance.
        atol (float): Absolute tolerance.
        t_final (float | None): Run length; ``None`` uses ``scn.t_final``.
        stall_speed (float): Stall when every agent's speed is below this
            while the centroid is still outside the target.
        output_dt (float): Spacing of the logged output times.
        stop_on_arrival (bool): Stop when the centroid enters the target
            disk. If ``False``, run on until stall or ``t_final`` (to see
            where the agents settle); stall then no longer requires the
            centroid to be outside the target.
        max_step (float): Largest solver step. Keeps a fast, smooth stretch
            from stepping straight over the target or a contact (an event
            is only detected if its value changes sign within a step).
    """
    solver: str = "BDF"
    rtol: float = 1e-6
    atol: float = 1e-8
    t_final: float | None = None
    stall_speed: float = 1e-4
    output_dt: float = 0.1
    stop_on_arrival: bool = True
    max_step: float = 1.0
