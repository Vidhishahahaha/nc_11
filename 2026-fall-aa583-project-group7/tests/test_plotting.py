import matplotlib

matplotlib.use("Agg")  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from fixtures.fixtures import K, res_cars, res_lines  # noqa: E402
from plotting.plotting import (  # noqa: E402
    animate_swarm, plot_lyapunov, plot_scene, plot_snapshots, plot_speeds,
    plot_trajectories,
)

FIXTURES = [res_lines, res_cars]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("build", FIXTURES)
def test_every_plot_runs(build, tmp_path):
    res = build()
    plot_scene(res.scn)
    plot_trajectories(res, save_path=str(tmp_path / "traj"))
    plot_lyapunov(res)
    plot_speeds(res)
    plot_snapshots(res, [0.0, 5.0, 10.0])
    assert (tmp_path / "traj.png").stat().st_size > 0
    assert (tmp_path / "traj.pdf").stat().st_size > 0


@pytest.mark.parametrize("build", FIXTURES)
def test_trajectories_one_line_per_agent_plus_centroid(build):
    res = build()
    ax = plot_trajectories(res)
    paths = [ln for ln in ax.lines if len(ln.get_xdata()) == K]
    assert len(paths) == res.scn.n + 1
    centroid = [ln for ln in paths if ln.get_label() == "centroid"]
    assert len(centroid) == 1
    np.testing.assert_allclose(centroid[0].get_xdata(), res.P[:, 0, :].mean(axis=0))


def test_car_arrows_point_along_heading():
    res = res_cars()
    k = 7
    from plotting.plotting import _agent_colors, _draw_agents
    fig, ax = plt.subplots()
    artists = _draw_agents(ax, res.P[:, :, k], res.scn, _agent_colors(res.scn.n), res.th[:, k])
    quiver = artists[-1]
    np.testing.assert_allclose(np.arctan2(quiver.V, quiver.U), np.angle(np.exp(1j * res.th[:, k])), atol=1e-12)


def test_point_model_has_no_arrows():
    ax = plot_scene(res_lines().scn)
    assert not any(type(c).__name__ == "Quiver" for c in ax.collections)


@pytest.mark.parametrize("build", FIXTURES)
def test_animation_file_and_frame_count(build, tmp_path):
    res = build()
    out = tmp_path / "swarm.gif"
    frames = animate_swarm(res, str(out), fps=10, max_frames=10)
    assert frames == 10
    assert out.stat().st_size > 0
    with Image.open(out) as im:
        assert im.n_frames == frames
