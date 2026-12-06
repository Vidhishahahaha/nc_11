import numpy as np
import pytest

from lyap.lyap import lyap_gradient, lyap_gradient_fd
from models.models import point_controller, swarm_rhs
from scenarios.scenario_utils import make_scenario, pack_state

OBS = np.array([[10.0, 12.0, 3.0]])


def _scn(obs=None):
    kw = {"n": 4, "seed": 3}
    if obs is not None:
        kw["obs"] = obs
    scn = make_scenario(**kw)
    scn.target.c = np.array([30.0, 40.0])
    return scn


@pytest.mark.parametrize("obs", [None, OBS])
def test_point_dLdt_identity(obs):
    scn = _scn(obs)
    U = point_controller(scn.P0, scn)
    F, G = lyap_gradient_fd(scn.P0, scn)
    dL = np.sum(F * U[:, 0] + G * U[:, 1])
    expected = -np.sum(U[:, 0] ** 2 / scn.gains.mu + U[:, 1] ** 2 / scn.gains.phi)
    assert dL == pytest.approx(expected, rel=1e-4)


def test_rhs_matches_controller_and_layout():
    scn = _scn()
    dz = swarm_rhs(0.0, pack_state(scn.P0, None, scn), scn)
    U = point_controller(scn.P0, scn)
    np.testing.assert_allclose(dz[0::2], U[:, 0])
    np.testing.assert_allclose(dz[1::2], U[:, 1])


def test_zero_gradient_gives_zero_command():
    scn = _scn()
    scn.target.c = scn.P0.mean(axis=0)
    scn.gains.beta[:] = 0.0  # no repulsion; centroid on target => F = G = 0
    scn.gains.gamma[:] = 0.0
    F, G = lyap_gradient(scn.P0, scn)
    assert np.allclose(F, 0) and np.allclose(G, 0)
    assert np.allclose(point_controller(scn.P0, scn), 0)


# ---------------------------------------------------------------- car model
from interfaces.interfaces import Car, Model  # noqa: E402
from models.models import car_controller, car_kinematics  # noqa: E402
from scenarios.scenario_utils import unpack_state  # noqa: E402


def _car_scn(obs=None, seed=5):
    kw = {"n": 5, "seed": seed, "model": Model.CAR,
          "car": Car(l=1, eta=2, eps1=0.1, eps2=0.1, rv=1.25, vmax=1.8, chi=1), "ra": 1.25}
    if obs is not None:
        kw["obs"] = obs
    scn = make_scenario(**kw)
    scn.target.c = np.array([30.0, 40.0])
    return scn


@pytest.mark.parametrize("obs", [None, OBS])
def test_car_position_follows_gradient_any_heading(obs):
    """Eq. (21): positions move along -kappa*(f, g) whatever the heading."""
    scn = _car_scn(obs)
    rng = np.random.default_rng(0)
    for th in (scn.th0, rng.uniform(-np.pi, np.pi, scn.n)):
        v, w, kappa = car_controller(scn.P0, th, scn)
        F, G = lyap_gradient(scn.P0, scn)
        dP, _ = unpack_state(car_kinematics(scn.P0, th, v, w, scn), scn)
        np.testing.assert_allclose(dP[:, 0], -kappa * F, atol=1e-10)
        np.testing.assert_allclose(dP[:, 1], -kappa * G, atol=1e-10)


def test_car_dLdt_nonpositive_and_matches_identity():
    scn = _car_scn(OBS)
    F, G = lyap_gradient_fd(scn.P0, scn)
    v, w, kappa = car_controller(scn.P0, scn.th0, scn)
    dz = swarm_rhs(0.0, pack_state(scn.P0, scn.th0, scn), scn)
    dP, _ = unpack_state(dz, scn)
    dL = np.sum(F * dP[:, 0] + G * dP[:, 1])
    assert dL <= 0
    assert dL == pytest.approx(-np.sum(kappa * (F**2 + G**2)), rel=1e-4)


def test_car_speed_and_turn_rate_bounds():
    """|v| <= vmax (eqs. 22-23) and |w| <= 2 vmax / eta (eqs. 22, 25)."""
    scn = _car_scn(OBS)
    rng = np.random.default_rng(1)
    for _ in range(50):
        th = rng.uniform(-np.pi, np.pi, scn.n)
        v, w, _ = car_controller(scn.P0, th, scn)
        assert np.all(np.abs(v) <= scn.car.vmax)
        assert np.all(np.abs(w) <= 2 * scn.car.vmax / scn.car.eta)


def test_car_zero_gradient_zero_commands():
    scn = _car_scn()
    scn.target.c = scn.P0.mean(axis=0)  # T = 0 => F = G = 0 at this centroid
    scn.gains.alpha = 0.0
    scn.gains.beta[:] = 0.0
    scn.gains.gamma[:] = 0.0
    v, w, _ = car_controller(scn.P0, scn.th0, scn)
    assert np.allclose(v, 0) and np.allclose(w, 0)


def test_car_straight_when_w_zero():
    scn = _car_scn()
    v = np.full(scn.n, 1.5)
    dz = car_kinematics(scn.P0, scn.th0, v, np.zeros(scn.n), scn)
    dP, _ = unpack_state(dz, scn)
    np.testing.assert_allclose(dP[:, 0], v * np.cos(scn.th0))
    np.testing.assert_allclose(dP[:, 1], v * np.sin(scn.th0))
    np.testing.assert_allclose(dz[2::3], 0)
