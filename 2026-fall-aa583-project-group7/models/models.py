"""Module 3: agent models and controllers."""

import numpy as np

from interfaces.interfaces import Model, Scenario
from lyap.lyap import lyap_gradient
from scenarios.scenario_utils import pack_state, unpack_state


def point_controller(P: np.ndarray, scn: Scenario) -> np.ndarray:
    """Point-mass control law, eqs. (12) and (18).

    Returns:
        np.ndarray: Velocities ``[v_i, w_i] = [-mu_i F_i, -phi_i G_i]``,
        shape (n, 2).
    """
    F, G = lyap_gradient(P, scn)
    return np.column_stack((-scn.gains.mu * F, -scn.gains.phi * G))


def car_controller(
    P: np.ndarray, th: np.ndarray, scn: Scenario
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Car steering laws (20) with state-dependent speed scaling (23).

    Returns:
        tuple: ``(v, w, kappa)``, each shape (n,): forward speed, turn rate
        and the gain kappa_i = vmax / (chi + |f_i| + |g_i|).
    """
    car = scn.car
    F, G = lyap_gradient(P, scn)
    kappa = car.vmax / (car.chi + np.abs(F) + np.abs(G))  # eq. (23)
    v = -kappa * (F * np.cos(th) + G * np.sin(th))  # eq. (20)
    w = (2 * kappa / car.eta) * (F * np.sin(th) - G * np.cos(th))
    return v, w, kappa


def car_kinematics(
    P: np.ndarray, th: np.ndarray, v: np.ndarray, w: np.ndarray, scn: Scenario
) -> np.ndarray:
    """Car kinematics (19); returns the state derivative in ``pack_state`` order."""
    half_eta = scn.car.eta / 2
    dx = v * np.cos(th) - half_eta * w * np.sin(th)
    dy = v * np.sin(th) + half_eta * w * np.cos(th)
    return pack_state(np.column_stack((dx, dy)), w, scn)


def swarm_rhs(t: float, z: np.ndarray, scn: Scenario) -> np.ndarray:
    """ODE right-hand side ``dz/dt``, dispatching on ``scn.model``.

    Signature matches ``scipy.integrate.solve_ivp`` (and MATLAB ``ode45``).
    """
    P, th = unpack_state(z, scn)
    if scn.model == Model.POINT:
        return pack_state(point_controller(P, scn), None, scn)
    v, w, _ = car_controller(P, th, scn)
    return car_kinematics(P, th, v, w, scn)
