"""Module 5: plots and animation for swarm simulation results.

Every function reads only a ``Results`` (``res``) and its scenario
(``res.scn``), so all of them can be developed against fixtures before the
simulator exists. Kept deliberately basic; styling can be added later.

Expected ``res`` layout (see the ``Results`` docstring):
    t (K,), P (n, 2, K), th (n, K) or None, U (n, 2, K), L (K,), dL (K,), scn.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from matplotlib.patches import Circle

from interfaces.interfaces import Model


# --------------------------------------------------------------------------- helpers

def _agent_colors(n: int) -> np.ndarray:
    """One fixed color per agent, shared by every plot."""
    return plt.cm.tab20(np.linspace(0, 1, n, endpoint=False))


def _centroid(res) -> np.ndarray:
    """Centroid path, shape (2, K)."""
    return res.P.mean(axis=0)


def _draw_environment(ax, scn) -> None:
    """Draw obstacles (gray disks) and the target disk (dashed green)."""
    for ox, oy, r in scn.obs:
        ax.add_patch(Circle((ox, oy), r, color="0.6", zorder=1))
    c, r = scn.target.c, scn.target.r
    ax.add_patch(Circle(c, r, fill=False, ls="--", color="green", lw=1.5, zorder=2))
    ax.plot(*c, "g+", ms=8, zorder=2)


def _draw_agents(ax, P: np.ndarray, scn, colors, th: np.ndarray | None = None,
                 filled: bool = True) -> list:
    """Draw agents at one instant: disks, plus heading arrows for cars.

    Args:
        P: Positions, shape (n, 2).
        th: Headings, shape (n,), or None.
        filled: Filled disks (end/current state) or open disks (start state).

    Returns:
        list: The artists drawn, so an animation can update them.
    """
    artists = []
    for i in range(scn.n):
        disk = Circle(P[i], scn.ra, fill=filled, facecolor=colors[i] if filled else "none",
                      edgecolor=colors[i], lw=1, zorder=3)
        ax.add_patch(disk)
        artists.append(disk)
    if th is not None:
        L = 3 * scn.ra
        q = ax.quiver(P[:, 0], P[:, 1], L * np.cos(th), L * np.sin(th),
                      color=colors, angles="xy", scale_units="xy", scale=1,
                      width=0.006, zorder=4)
        artists.append(q)
    return artists


def _set_limits(ax, res=None, pad: float = 5.0, scn=None, points: np.ndarray | None = None) -> None:
    """Fit axes to agent positions, obstacles and the target, equal aspect.

    Pass ``res`` to fit the whole run, or ``scn`` (plus optional ``points``,
    shape (n, 2)) to fit a single scene.
    """
    if res is not None:
        scn = res.scn
        px, py = res.P[:, 0, :].ravel(), res.P[:, 1, :].ravel()
    else:
        pts = scn.P0 if points is None else points
        px, py = pts[:, 0], pts[:, 1]
    xs = [px, [scn.target.c[0] - scn.target.r, scn.target.c[0] + scn.target.r]]
    ys = [py, [scn.target.c[1] - scn.target.r, scn.target.c[1] + scn.target.r]]
    if scn.m:
        xs += [scn.obs[:, 0] - scn.obs[:, 2], scn.obs[:, 0] + scn.obs[:, 2]]
        ys += [scn.obs[:, 1] - scn.obs[:, 2], scn.obs[:, 1] + scn.obs[:, 2]]
    x, y = np.concatenate(xs), np.concatenate(ys)
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_ylim(y.min() - pad, y.max() + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def _headings_at(res, k: int) -> np.ndarray | None:
    """Headings at output step k, or None for the point model."""
    if res.scn.model == Model.CAR and res.th is not None:
        return res.th[:, k]
    return None


def _save(fig, save_path: str | None) -> None:
    """Save ``fig`` as ``<save_path>.png`` and ``<save_path>.pdf`` if a path is given."""
    if save_path:
        fig.savefig(f"{save_path}.png", dpi=200, bbox_inches="tight")
        fig.savefig(f"{save_path}.pdf", bbox_inches="tight")


# --------------------------------------------------------------------------- plots

def plot_scene(scn, P: np.ndarray | None = None, th: np.ndarray | None = None,
               ax=None, save_path: str | None = None, show_centroid: bool = True):
    """Plot a scenario at one instant: agents, obstacles and the target.

    Needs only a ``Scenario``, so it works before any simulation has run.
    By default it shows the initial state (``scn.P0``, ``scn.th0``); pass
    ``P`` and ``th`` to show any other configuration.

    Args:
        scn: Scenario to draw.
        P: Agent positions, shape (n, 2); defaults to ``scn.P0``.
        th: Agent headings, shape (n,); defaults to ``scn.th0`` for the car
            model and is ignored for the point model.
        ax: Axes to draw on; a new figure is created if ``None``.
        save_path: If given, saves ``<save_path>.png`` and ``.pdf``.
        show_centroid: Mark the swarm centroid with a black x.

    Returns:
        matplotlib.axes.Axes: The axes drawn on.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    P = scn.P0 if P is None else np.asarray(P)
    if scn.model == Model.CAR:
        th = scn.th0 if th is None else np.asarray(th)
    else:
        th = None
    colors = _agent_colors(scn.n)

    _draw_environment(ax, scn)
    _draw_agents(ax, P, scn, colors, th, filled=True)
    if show_centroid:
        c = P.mean(axis=0)
        ax.plot(c[0], c[1], "kx", ms=8, zorder=4, label="centroid")
        ax.legend(loc="best")

    _set_limits(ax, scn=scn, points=P)
    ax.set_title(f"{scn.name}: scene ({scn.n} agents, {scn.m} obstacles)")
    _save(ax.figure, save_path)
    return ax


def plot_trajectories(res, ax=None, save_path: str | None = None):
    """Plot full agent paths in the style of the paper's trajectory figures.

    Draws thin colored agent paths, the centroid path (dashed black), open
    disks at the start, filled disks at the end, obstacles and the target.

    Args:
        res: Simulation result.
        ax: Axes to draw on; a new figure is created if ``None``.
        save_path: If given, saves ``<save_path>.png`` and ``.pdf``.

    Returns:
        matplotlib.axes.Axes: The axes drawn on.
    """
    scn = res.scn
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    colors = _agent_colors(scn.n)

    _draw_environment(ax, scn)
    for i in range(scn.n):
        ax.plot(res.P[i, 0, :], res.P[i, 1, :], color=colors[i], lw=0.8, zorder=2)
    cx, cy = _centroid(res)
    ax.plot(cx, cy, "k--", lw=1.2, label="centroid", zorder=2)

    _draw_agents(ax, res.P[:, :, 0], scn, colors, _headings_at(res, 0), filled=False)
    _draw_agents(ax, res.P[:, :, -1], scn, colors, _headings_at(res, -1), filled=True)

    _set_limits(ax, res)
    ax.set_title(f"{scn.name}: trajectories (t = 0 to {res.t[-1]:.1f})")
    ax.legend(loc="best")
    _save(ax.figure, save_path)
    return ax


def plot_lyapunov(res, save_path: str | None = None):
    """Plot L(t) and dL/dt(t) on two stacked axes.

    Args:
        res: Simulation result.
        save_path: If given, saves ``<save_path>.png`` and ``.pdf``.

    Returns:
        tuple: ``(fig, (ax_L, ax_dL))``.
    """
    fig, (ax_L, ax_dL) = plt.subplots(2, 1, sharex=True, figsize=(7, 5))
    ax_L.plot(res.t, res.L, "b")
    ax_L.set_ylabel("L")
    ax_L.grid(True, alpha=0.3)
    ax_dL.plot(res.t, res.dL, "r")
    ax_dL.axhline(0, color="k", lw=0.8)
    ax_dL.set_ylabel("dL/dt")
    ax_dL.set_xlabel("t")
    ax_dL.grid(True, alpha=0.3)
    ax_L.set_title(f"{res.scn.name}: Lyapunov function")
    fig.tight_layout()
    _save(fig, save_path)
    return fig, (ax_L, ax_dL)


def plot_speeds(res, save_path: str | None = None):
    """Plot each agent's commanded speed ||U_i|| over time.

    For the point model this is sqrt(v_i^2 + w_i^2); for the car model,
    the forward speed |v_i| (the first input).

    Args:
        res: Simulation result.
        save_path: If given, saves ``<save_path>.png`` and ``.pdf``.

    Returns:
        matplotlib.axes.Axes: The axes drawn on.
    """
    scn = res.scn
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = _agent_colors(scn.n)
    if scn.model == Model.CAR:
        speed = np.abs(res.U[:, 0, :])
    else:
        speed = np.linalg.norm(res.U, axis=1)  # (n, K)
    for i in range(scn.n):
        ax.plot(res.t, speed[i], color=colors[i], lw=0.8)
    ax.set_xlabel("t")
    ax.set_ylabel("speed")
    ax.set_title(f"{scn.name}: agent speeds")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, save_path)
    return ax


def plot_snapshots(res, times, save_path: str | None = None):
    """Plot the swarm at several times in a row of panels.

    Each panel shows agents at the output step nearest the requested time,
    with paths traced up to that time.

    Args:
        res: Simulation result.
        times: Sequence of times to show.
        save_path: If given, saves ``<save_path>.png`` and ``.pdf``.

    Returns:
        tuple: ``(fig, axes)``.
    """
    scn = res.scn
    times = list(times)
    fig, axes = plt.subplots(1, len(times), figsize=(4 * len(times), 4), squeeze=False)
    axes = axes[0]
    colors = _agent_colors(scn.n)
    for ax, t_req in zip(axes, times):
        k = int(np.argmin(np.abs(res.t - t_req)))
        _draw_environment(ax, scn)
        for i in range(scn.n):
            ax.plot(res.P[i, 0, :k + 1], res.P[i, 1, :k + 1], color=colors[i], lw=0.6)
        _draw_agents(ax, res.P[:, :, k], scn, colors, _headings_at(res, k))
        _set_limits(ax, res)
        ax.set_title(f"t = {res.t[k]:.1f}")
    fig.suptitle(scn.name)
    fig.tight_layout()
    _save(fig, save_path)
    return fig, axes


# --------------------------------------------------------------------------- animation

def animate_swarm(res, file: str, fps: int = 20, max_frames: int = 300,
                  trail: bool = True) -> int:
    """Write an animation of the swarm to ``file`` (.gif or .mp4).

    Axes are fixed to the whole run. Output steps are subsampled to at most
    ``max_frames`` frames. MP4 needs ffmpeg installed; GIF works anywhere.

    Args:
        res: Simulation result.
        file: Output path ending in ``.gif`` or ``.mp4``.
        fps: Frames per second.
        max_frames: Maximum number of frames written.
        trail: Draw each agent's path up to the current frame.

    Returns:
        int: Number of frames written.
    """
    scn = res.scn
    K = res.t.size
    frames = np.unique(np.linspace(0, K - 1, min(K, max_frames)).astype(int))
    colors = _agent_colors(scn.n)
    is_car = scn.model == Model.CAR and res.th is not None

    fig, ax = plt.subplots(figsize=(7, 6))
    _draw_environment(ax, scn)
    _set_limits(ax, res)

    disks = [Circle(res.P[i, :, 0], scn.ra, color=colors[i], zorder=3) for i in range(scn.n)]
    for d in disks:
        ax.add_patch(d)
    trails = [ax.plot([], [], color=colors[i], lw=0.6)[0] for i in range(scn.n)] if trail else []
    (cent,) = ax.plot([], [], "kx", ms=8, zorder=4)
    arrows = None
    if is_car:
        L = 3 * scn.ra
        P, th = res.P[:, :, 0], res.th[:, 0]
        arrows = ax.quiver(P[:, 0], P[:, 1], L * np.cos(th), L * np.sin(th), color=colors,
                           angles="xy", scale_units="xy", scale=1, width=0.004, zorder=4)
    title = ax.set_title("")

    def update(k):
        P = res.P[:, :, k]
        for i, d in enumerate(disks):
            d.center = P[i]
        for i, ln in enumerate(trails):
            ln.set_data(res.P[i, 0, :k + 1], res.P[i, 1, :k + 1])
        c = P.mean(axis=0)
        cent.set_data([c[0]], [c[1]])
        if arrows is not None:
            L = 3 * scn.ra
            arrows.set_offsets(P)
            arrows.set_UVC(L * np.cos(res.th[:, k]), L * np.sin(res.th[:, k]))
        title.set_text(f"{scn.name}   t = {res.t[k]:.1f}")
        return [*disks, *trails, cent, title] + ([arrows] if arrows is not None else [])

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    writer = FFMpegWriter(fps=fps) if file.lower().endswith(".mp4") else PillowWriter(fps=fps)
    anim.save(file, writer=writer)
    plt.close(fig)
    return len(frames)
