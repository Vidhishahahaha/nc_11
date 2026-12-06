import sys; sys.path.insert(0, ".")
import numpy as np, scipy.io as sio
from scenarios.scenario_utils import scn_ex5_1, scn_ex5_2, scn_ex5_3, scn_ex7_1
from lyap.lyap import lyap_value, lyap_gradient
from sim.sim import run_sim, compute_metrics
from interfaces.interfaces import SimOpts
out = {}
for key, f in [("ex5_1", scn_ex5_1), ("ex5_2", scn_ex5_2), ("ex5_3", scn_ex5_3), ("ex7_1", scn_ex7_1)]:
    scn = f(seed=1)
    L, _ = lyap_value(scn.P0, scn); F, G = lyap_gradient(scn.P0, scn)
    res = run_sim(scn, SimOpts())
    m = compute_metrics(res)
    out[key] = dict(P0=scn.P0, th0=scn.th0, mu=scn.gains.mu, L0=L, F0=F, G0=G,
                    arrival_time=m["arrival_time"], max_speed=m["max_speed"])
    print(key, L, m["arrival_time"])
sio.savemat("matlab/data/golden.mat", out)
