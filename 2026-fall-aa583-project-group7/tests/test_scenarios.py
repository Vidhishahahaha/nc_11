import numpy as np

from interfaces.interfaces import Model
from lyap.lyap import in_domain
from scenarios.scenario_utils import scn_ex5_3, scn_ex7_1, validate_scenario


def test_ex5_3_matches_fig4():
    s = scn_ex5_3(seed=0)
    assert validate_scenario(s)[0] and in_domain(s.P0, s)
    np.testing.assert_allclose(s.target.c, [47, 120])
    assert s.m == 4 and s.P0[:, 1].max() < 70  # swarm starts below obstacles


def test_ex7_1_car_scenario():
    s = scn_ex7_1(seed=0)
    assert s.model == Model.CAR and s.n == 10 and s.m == 8
    assert s.car.vmax == 1.8 and s.ra == 1.25
    assert validate_scenario(s)[0] and in_domain(s.P0, s)
    assert np.array_equal(s.P0, scn_ex7_1(seed=0).P0)
    assert not np.array_equal(s.P0, scn_ex7_1(seed=1).P0)


def test_ex5_1_and_5_2_match_figs():
    from scenarios.scenario_utils import scn_ex5_1, scn_ex5_2
    for scn, tgt in ((scn_ex5_1(0), [72, 120]), (scn_ex5_2(0), [79, 120])):
        np.testing.assert_allclose(scn.target.c, tgt)
        assert validate_scenario(scn)[0]


# ------------------------------------------------------------ state layout / validation
import pytest  # noqa: E402

from interfaces.interfaces import Car  # noqa: E402
from scenarios.scenario_utils import (  # noqa: E402
    make_scenario, pack_state, unpack_state,
)

CAR = Car(l=1, eta=2, eps1=0.1, eps2=0.1, rv=1.25, vmax=1.8, chi=1)


def test_pack_unpack_roundtrip_point():
    s = make_scenario(n=5, seed=1)
    z = pack_state(s.P0, None, s)
    assert z.shape == (10,)
    P, th = unpack_state(z, s)
    np.testing.assert_array_equal(P, s.P0)
    assert th is None
    np.testing.assert_array_equal(z[:4], [s.P0[0, 0], s.P0[0, 1], s.P0[1, 0], s.P0[1, 1]])


def test_pack_unpack_roundtrip_car():
    s = make_scenario(n=5, seed=1, model=Model.CAR, car=CAR, ra=1.25)
    z = pack_state(s.P0, s.th0, s)
    assert z.shape == (15,)
    P, th = unpack_state(z, s)
    np.testing.assert_array_equal(P, s.P0)
    np.testing.assert_array_equal(th, s.th0)
    np.testing.assert_array_equal(z[:3], [s.P0[0, 0], s.P0[0, 1], s.th0[0]])


def test_pack_state_rejects_bad_shapes():
    s = make_scenario(n=3, seed=0)
    with pytest.raises(ValueError):
        pack_state(np.zeros((4, 2)), None, s)
    with pytest.raises(ValueError):
        unpack_state(np.zeros(5), s)
    c = make_scenario(n=3, seed=0, model=Model.CAR, car=CAR)
    with pytest.raises(ValueError):
        pack_state(c.P0, None, c)


def test_overlapping_agents_fail_validation():
    s = make_scenario(n=3, seed=0)
    s.P0[1] = s.P0[0] + np.array([0.5 * s.ra, 0.0])
    ok, msg = validate_scenario(s)
    assert not ok and msg


def test_agent_inside_obstacle_fails_validation():
    s = make_scenario(n=3, seed=0, obs=np.array([[500.0, 500.0, 5.0]]))
    s.P0[0] = [500.0, 500.0]
    assert not validate_scenario(s)[0]


def test_same_seed_same_start_different_seed_differs():
    a, b, c = (make_scenario(n=6, seed=s).P0 for s in (3, 3, 4))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_field_sizes_match_contract():
    s = make_scenario(n=6, seed=0, obs=np.array([[300.0, 0.0, 5.0], [0.0, 300.0, 4.0]]))
    assert s.m == 2
    assert s.gains.beta.shape == (6, 6)
    assert s.gains.lambda_.shape == (6, 2)
    assert s.gains.gamma.shape == s.gains.mu.shape == s.gains.phi.shape == (6,)
    assert s.P0.shape == (6, 2) and s.th0.shape == (6,) and s.obs.shape == (2, 3)


def test_car_needs_car_params_and_unknown_field_rejected():
    with pytest.raises(ValueError):
        make_scenario(n=3, seed=0, model=Model.CAR)  # car=None
    with pytest.raises(ValueError):
        make_scenario(n=3, bogus=1)
