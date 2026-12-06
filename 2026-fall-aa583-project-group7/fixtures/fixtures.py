"""Hand-made ``Results`` fixtures for Module 5 and the MATLAB port.

``res_lines``: four point agents on straight lines toward the target.
``res_cars``: four cars driving circles at constant speed and turn rate.
Neither comes from the simulator, so plots can be tested without Modules 2-4.
Run ``python -m fixtures.fixtures`` to write ``fixtures/res_lines.mat`` and
``fixtures/res_cars.mat`` for the MATLAB tests.
"""
import numpy as np

from interfaces.interfaces import Car, EventReason, Events, Model, Results
from scenarios.scenario_utils import make_scenario

K = 21
T_END = 10.0


def _obstacle_scn(**kw):
    obs = np.array([[40.0, 30.0, 4.0]])
    scn = make_scenario(n=4, obs=obs, seed=0, **kw)
    scn.target.c = np.array([80.0, 60.0])
    scn.target.r = 5.0
    return scn


def res_lines() -> Results:
    """Four point agents moving at constant velocity toward the target."""
    scn = _obstacle_scn(P0=np.array([[0.0, 0.0], [0.0, 6.0], [0.0, 12.0], [0.0, 18.0]]))
    t = np.linspace(0.0, T_END, K)
    vel = (scn.target.c - scn.P0) / T_END  # (n, 2)
    P = scn.P0[:, :, None] + vel[:, :, None] * t[None, None, :]
    U = np.repeat(vel[:, :, None], K, axis=2)
    L = 100.0 * (1.0 - t / T_END) ** 2
    dL = -20.0 * (1.0 - t / T_END)
    return Results(t=t, P=P, th=None, U=U, L=L, dL=dL,
                   events=Events(EventReason.TIME_LIMIT, T_END, []), scn=scn)


def res_cars() -> Results:
    """Four cars on circles of radius v / w, each starting at a different heading."""
    car = Car(l=1.0, eta=2.0, eps1=0.1, eps2=0.1, rv=1.25, vmax=1.8, chi=1.0)
    scn = _obstacle_scn(model=Model.CAR, car=car, ra=1.25,
                        P0=np.array([[10.0, 10.0], [10.0, 25.0], [25.0, 10.0], [25.0, 25.0]]),
                        th0=np.array([0.0, np.pi / 2, np.pi, -np.pi / 2]))
    t = np.linspace(0.0, T_END, K)
    v, w = 1.5, 0.3
    th = scn.th0[:, None] + w * t[None, :]  # (n, K)
    x = scn.P0[:, 0, None] + (v / w) * (np.sin(th) - np.sin(scn.th0)[:, None])
    y = scn.P0[:, 1, None] - (v / w) * (np.cos(th) - np.cos(scn.th0)[:, None])
    P = np.stack((x, y), axis=1)  # (n, 2, K)
    U = np.empty((4, 2, K))
    U[:, 0, :], U[:, 1, :] = v, w
    L = 100.0 * np.exp(-0.2 * t)
    return Results(t=t, P=P, th=th, U=U, L=L, dL=-0.2 * L,
                   events=Events(EventReason.TIME_LIMIT, T_END, []), scn=scn)


def _to_mat(res: Results) -> dict:
    """Flatten a ``Results`` to MATLAB-friendly arrays (``scn`` fields prefixed)."""
    s = res.scn
    out = {"t": res.t, "P": res.P, "U": res.U, "L": res.L, "dL": res.dL,
           "th": np.empty((0, 0)) if res.th is None else res.th,
           "reason": res.events.reason.value, "t_stop": res.events.t_stop,
           "scn_name": s.name, "scn_model": s.model.value, "scn_n": s.n, "scn_m": s.m,
           "scn_ra": s.ra, "scn_target_c": s.target.c, "scn_target_r": s.target.r,
           "scn_obs": s.obs, "scn_P0": s.P0, "scn_th0": s.th0}
    return out


if __name__ == "__main__":
    from pathlib import Path
    from scipy.io import savemat

    here = Path(__file__).parent
    for name, build in (("res_lines", res_lines), ("res_cars", res_cars)):
        savemat(here / f"{name}.mat", _to_mat(build()))
        print("wrote", here / f"{name}.mat")
