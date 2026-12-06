import numpy as np
import pytest

from interfaces.interfaces import EventReason, Events, Results, SimOpts
from scenarios.scenario_utils import make_scenario, scn_ex5_1, scn_ex7_1
from sim.sim import compute_metrics, run_sim, run_sweep


def _two(p0, target=(0.0, 100.0)):
    scn = make_scenario(n=2, P0=np.array(p0, dtype=float))
    scn.target.c = np.array(target)
    return scn


def test_stub_rhs_sizes_and_time_increasing():
    scn = _two([[-20, 0], [20, 0]])
    res = run_sim(scn, SimOpts(t_final=1.0, output_dt=0.1), rhs=lambda t, z, s: -z)
    K = res.t.size
    assert res.P.shape == (2, 2, K) and res.U.shape == (2, 2, K)
    assert res.L.shape == res.dL.shape == (K,) and res.th is None
    assert np.all(np.diff(res.t) > 0)
    assert res.events.reason == EventReason.TIME_LIMIT
    np.testing.assert_allclose(res.P[:, :, -1], scn.P0 * np.exp(-1.0), rtol=1e-5)


def test_L_nonincreasing_two_agents():
    scn = _two([[-3, 0], [3, 0]])
    res = run_sim(scn, SimOpts(t_final=20.0))
    assert np.all(np.diff(res.L) <= 1e-6 * res.L[0])
    assert np.all(res.dL <= 1e-9)


def test_collision_event_fires():
    scn = _two([[-3, 0], [3, 0]])  # gap 4 between disk surfaces
    def drive(t, z, s):  # head-on
        return np.array([1.0, 0.0, -1.0, 0.0])

    res = run_sim(scn, SimOpts(t_final=10.0), rhs=drive)
    assert res.events.reason == EventReason.COLLISION
    assert res.events.t_stop == pytest.approx(2.0, abs=1e-4)
    assert res.events.agents == [0, 1]


def test_arrival_and_stall_events():
    scn = _two([[-3, 0], [3, 0]], target=(0.0, 50.0))
    scn.target.r = 10.0  # window must be wider than one solver step (10 per step here)
    res = run_sim(scn, SimOpts(t_final=10.0), rhs=lambda t, z, s: np.array([0, 10.0, 0, 10.0]))
    assert res.events.reason == EventReason.ARRIVAL  # centroid reaches r=10 of target
    assert res.events.t_stop == pytest.approx(4.0, abs=1e-4)
    def decay(t, z, s):  # speed -> 0
        return np.array([0, 10.0, 0, 10.0]) * np.exp(-t)

    res = run_sim(scn, SimOpts(t_final=30.0, stall_speed=1e-3), rhs=decay)
    assert res.events.reason == EventReason.STALL
    assert res.events.t_stop == pytest.approx(np.log(1e4), abs=1e-3)


def test_deterministic():
    a = run_sim(scn_ex5_1(seed=2), SimOpts(t_final=2.0))
    b = run_sim(scn_ex5_1(seed=2), SimOpts(t_final=2.0))
    np.testing.assert_array_equal(a.P, b.P)
    np.testing.assert_array_equal(a.L, b.L)


def test_car_run_shapes():
    scn = scn_ex7_1(seed=0)
    res = run_sim(scn, SimOpts(t_final=3.0))
    K = res.t.size
    assert res.th.shape == (scn.n, K) and res.P.shape == (scn.n, 2, K)
    assert np.all(np.abs(res.U[:, 0, :]) <= scn.car.vmax)
    assert np.all(np.diff(res.L) <= 1e-6 * res.L[0])


def test_metrics_on_straight_line_fixture():
    scn = _two([[0, 0], [10, 0]], target=(5.0, 20.0))
    scn.obs, scn.m = np.array([[5.0, 10.0, 2.0]]), 1
    t = np.linspace(0, 4, 5)
    P = np.zeros((2, 2, 5))
    P[0, 0], P[1, 0] = 0.0, 10.0
    P[:, 1, :] = 5.0 * t  # both agents move up at speed 5
    U = np.zeros((2, 2, 5))
    U[:, 1, :] = 5.0
    res = Results(t=t, P=P, th=None, U=U, L=20 - t, dL=-np.ones(5),
                  events=Events(EventReason.ARRIVAL, 4.0, []), scn=scn)
    m = compute_metrics(res)
    assert m["min_agent_dist"] == pytest.approx(10.0)
    # centers at x = 0 / 10, obstacle at x = 5: distance sqrt(25 + dy^2), min 5 at dy = 0 (y = 10, t = 2)
    assert m["min_obstacle_clearance"] == pytest.approx(5.0 - (2.0 + 1.0))
    assert m["final_centroid_error"] == pytest.approx(0.0)  # centroid (5, 20)
    assert m["arrival_time"] == 4.0
    assert m["max_speed"] == pytest.approx(5.0)
    assert m["L_nonincreasing"]


def test_run_sweep_rows():
    base = scn_ex5_1(seed=1)
    rows = run_sweep(base, {"beta": [20.0, 50.0]}, SimOpts(t_final=1.0))
    assert [r["beta"] for r in rows] == [20.0, 50.0]
    assert base.gains.beta[0, 1] == 50.0  # base untouched
    rows = run_sweep(base, {"seed": [0, 1]}, SimOpts(t_final=1.0), builder=scn_ex5_1)
    assert len(rows) == 2


def test_stop_on_arrival_false_runs_through_target():
    scn = _two([[-3, 0], [3, 0]], target=(0.0, 50.0))
    scn.target.r = 10.0
    def drive(t, z, s):
        return np.array([0, 10.0, 0, 10.0])

    res = run_sim(scn, SimOpts(t_final=8.0, stop_on_arrival=False), rhs=drive)
    assert res.events.reason == EventReason.TIME_LIMIT
    assert res.P[:, 1, -1].mean() == pytest.approx(80.0, rel=1e-6)
