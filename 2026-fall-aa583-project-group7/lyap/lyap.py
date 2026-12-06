"""Module 2: Lyapunov function and position gradients."""

import numpy as np

from interfaces.interfaces import Scenario


def _positions(P: np.ndarray, scn: Scenario) -> np.ndarray:
    positions = np.asarray(P, dtype=float)
    if positions.shape != (scn.n, 2):
        raise ValueError(f"P must have shape ({scn.n}, 2), got {positions.shape}")
    return positions


def _distinct_pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the ordered (i, j) indices with i != j."""
    return np.nonzero(~np.eye(n, dtype=bool))


def _clearances(
    P: np.ndarray, scn: Scenario, pairs: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    x, y = P.T
    obstacle_x, obstacle_y, obstacle_radius = scn.obs.T
    i, j = pairs

    dx_pair = x[i] - x[j]
    dy_pair = y[i] - y[j]
    dx_obstacle = x[:, None] - obstacle_x[None, :]
    dy_obstacle = y[:, None] - obstacle_y[None, :]

    # Equations (8) and (14).
    Q = np.zeros((scn.n, scn.n))
    Q[pairs] = 0.5 * (dx_pair**2 + dy_pair**2 - (2 * scn.ra)**2)
    W = 0.5 * (dx_obstacle**2 + dy_obstacle**2 - (scn.ra + obstacle_radius)**2)
    return Q, W


def _valid_clearances(Q_ij: np.ndarray, W: np.ndarray) -> bool:
    return bool(np.all(Q_ij > 0) and np.all(W > 0))


def in_domain(P: np.ndarray, scn: Scenario) -> bool:
    """Return whether the finite positions have strictly separated disks."""
    P = _positions(P, scn)
    if not np.isfinite(P).all():
        return False
    pairs = _distinct_pairs(scn.n)
    Q, W = _clearances(P, scn, pairs)
    return _valid_clearances(Q[pairs], W)


def _potential_terms(
    P: np.ndarray, scn: Scenario, pairs: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    if not np.isfinite(P).all():
        raise ValueError("P must contain only finite positions")
    Q, W = _clearances(P, scn, pairs)
    Q_ij = Q[pairs]
    if not _valid_clearances(Q_ij, W):
        raise ValueError("Lyapunov function requires Q_ij > 0 and W_ik > 0")

    x, y = P.T
    centroid_x, centroid_y = P.mean(axis=0)
    target_x, target_y = scn.target.c
    dx_target = centroid_x - target_x
    dy_target = centroid_y - target_y
    dx_centroid = x - centroid_x
    dy_centroid = y - centroid_y

    R = 0.5 * (dx_centroid**2 + dy_centroid**2)  # Equation (5).
    T = float(0.5 * (dx_target**2 + dy_target**2))  # Equation (7).

    gains = scn.gains
    pair_cost = np.zeros_like(Q)
    pair_cost[pairs] = gains.beta[pairs] / Q_ij

    # The bracket in (10)-(11) and (16)-(17), one value per agent.
    agent_terms = (
        gains.alpha / scn.n
        + gains.gamma * R
        + np.sum(pair_cost, axis=1)
        + np.sum(gains.lambda_ / W, axis=1)
    )
    return agent_terms, T, R, Q, W


def lyap_value(P: np.ndarray, scn: Scenario) -> tuple[float, dict[str, float | np.ndarray]]:
    """Evaluate (9) or (15) and return L and its components.

    T is scalar, R has shape (n,), Q has shape (n, n), and W has shape
    (n, m). Q's diagonal is zero and excluded from the calculations.
    """
    P = _positions(P, scn)
    pairs = _distinct_pairs(scn.n)
    agent_terms, T, R, Q, W = _potential_terms(P, scn, pairs)
    L = float(T * np.sum(agent_terms))
    return L, {"T": T, "R": R, "Q": Q, "W": W}


def lyap_gradient(P: np.ndarray, scn: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """Return the paper's gradient components ``(F, G) = (f_i, g_i)``, each shape (n,).

    Equations (10)-(11) (m = 0) and (16)-(17), with the first term read as a
    sum over all agents (note 7.1 of ``docs/kumar2015_equations.md``). These
    equal the true derivatives of L only when gamma is uniform and beta is
    symmetric (note 7.2); otherwise compare against ``lyap_gradient_fd``.
    """
    P = _positions(P, scn)
    pairs = _distinct_pairs(scn.n)
    agent_terms, T, _, Q, W = _potential_terms(P, scn, pairs)
    gains = scn.gains

    x, y = P.T
    centroid_x, centroid_y = P.mean(axis=0)
    target_x, target_y = scn.target.c
    obstacle_x, obstacle_y = scn.obs[:, :2].T

    dx_centroid = x - centroid_x
    dy_centroid = y - centroid_y
    dx_obstacle = x[:, None] - obstacle_x[None, :]
    dy_obstacle = y[:, None] - obstacle_y[None, :]

    # Inner averages and outer sums in the first terms of F and G.
    mean_dx_target = np.sum(x - target_x) / scn.n
    mean_dy_target = np.sum(y - target_y) / scn.n
    target_term_x = np.sum(mean_dx_target * agent_terms) / scn.n
    target_term_y = np.sum(mean_dy_target * agent_terms) / scn.n

    obstacle_weight = gains.lambda_ * T / W**2
    # Pairwise repulsion; the diagonal of Q is zero, so mask i == j out.
    off_diag = ~np.eye(scn.n, dtype=bool)
    pair_weight = np.zeros((scn.n, scn.n))
    pair_weight[off_diag] = gains.beta[off_diag] * T / Q[off_diag] ** 2
    pair_sum_x = np.sum(pair_weight * (x[:, None] - x[None, :]), axis=1)
    pair_sum_y = np.sum(pair_weight * (y[:, None] - y[None, :]), axis=1)

    # Equations (10)-(11) and (16)-(17); the obstacle sums are empty when m = 0.
    F = (
        target_term_x
        + gains.gamma * T * dx_centroid
        - 2 * pair_sum_x
        - np.sum(obstacle_weight * dx_obstacle, axis=1)
    )
    G = (
        target_term_y
        + gains.gamma * T * dy_centroid
        - 2 * pair_sum_y
        - np.sum(obstacle_weight * dy_obstacle, axis=1)
    )
    return F, G


def lyap_gradient_fd(
    P: np.ndarray, scn: Scenario, h: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Return dL/dx_i and dL/dy_i by central differences (testing only)."""
    P = _positions(P, scn)
    F = np.empty(scn.n)
    G = np.empty(scn.n)
    for i in range(scn.n):
        for axis, out in ((0, F), (1, G)):
            P_plus = P.copy()
            P_minus = P.copy()
            P_plus[i, axis] += h
            P_minus[i, axis] -= h
            out[i] = (lyap_value(P_plus, scn)[0] - lyap_value(P_minus, scn)[0]) / (2 * h)
    return F, G
