import numpy as np
import pytest

from interfaces.interfaces import Target
from lyap.lyap import in_domain, lyap_gradient, lyap_gradient_fd, lyap_value
from scenarios.scenario_utils import make_scenario


def _scn(n=4, obs=None, seed=1):
    kw = {"n": n, "seed": seed}
    if obs is not None:
        kw["obs"] = obs
    scn = make_scenario(**kw)
    scn.target = Target(c=np.array([30.0, 40.0]), r=1.0)
    return scn


OBS = np.array([[10.0, 12.0, 3.0], [-8.0, 5.0, 2.0]])


@pytest.mark.parametrize("obs", [None, OBS])
def test_gradient_matches_fd_uniform_gains(obs):
    scn = _scn(obs=obs)
    F, G = lyap_gradient(scn.P0, scn)
    Ff, Gf = lyap_gradient_fd(scn.P0, scn)
    np.testing.assert_allclose(F, Ff, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(G, Gf, rtol=1e-5, atol=1e-6)


def test_gradient_vs_fd_nonuniform_gamma_report():
    """Documents whether the printed f_i is exact for non-uniform gamma."""
    scn = _scn()
    scn.gains.gamma = np.array([1.0, 2.0, 0.5, 3.0])
    F, G = lyap_gradient(scn.P0, scn)
    Ff, Gf = lyap_gradient_fd(scn.P0, scn)
    print("max |F - F_fd| =", np.abs(F - Ff).max())  # report finding


def test_L_positive_away_and_zero_at_target():
    scn = _scn()
    L, _ = lyap_value(scn.P0, scn)
    assert L > 0
    P = scn.P0 + (scn.target.c - scn.P0.mean(axis=0))
    L_at, parts = lyap_value(P, scn)
    assert parts["T"] == pytest.approx(0.0, abs=1e-12)
    assert L_at == pytest.approx(0.0, abs=1e-9)


def test_permutation_invariance():
    scn = _scn()
    perm = np.array([2, 0, 3, 1])
    assert lyap_value(scn.P0, scn)[0] == pytest.approx(lyap_value(scn.P0[perm], scn)[0])


def test_repulsion_points_away_and_grows():
    scn = _scn(n=2)
    scn.target = Target(c=np.zeros(2), r=1.0)
    scn.gains.alpha = 0.0
    scn.gains.gamma = np.zeros(2)
    prev = 0.0
    for gap in (6.0, 4.0, 3.0):
        P = np.array([[-gap / 2, 0.0], [gap / 2, 0.0]]) + 1.0  # centroid off target
        # Offset the target: T = 0 at the target would zero the whole gradient.
        scn.target = Target(c=P.mean(axis=0) + np.array([5.0, 0.0]), r=1.0)
        F, _ = lyap_gradient(P, scn)
        # descent direction is -F: agent 0 (left) should be pushed left (-F<0 -> F>0)
        assert F[0] > F[1]
        assert abs(F[0] - F[1]) > prev
        prev = abs(F[0] - F[1])


def test_in_domain():
    scn = _scn(obs=OBS)
    assert in_domain(scn.P0, scn)
    P = scn.P0.copy()
    P[1] = P[0]
    assert not in_domain(P, scn)
    P = scn.P0.copy()
    P[0] = OBS[0, :2]
    assert not in_domain(P, scn)
