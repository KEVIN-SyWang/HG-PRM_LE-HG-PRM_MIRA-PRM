from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.colors import Colormap, ListedColormap
from matplotlib.patches import Rectangle

from .style import PALETTE


_MAP_CMAP = ListedColormap([PALETTE["obstacle"], PALETTE["free"]])


def _frame_map_axis(ax, shape: tuple[int, int]) -> None:
    height, width = shape
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.add_patch(
        Rectangle(
            (-0.5, -0.5),
            width,
            height,
            fill=False,
            edgecolor=PALETTE["border"],
            linewidth=0.62,
            zorder=20,
            clip_on=False,
        )
    )


def _draw_mission_markers(ax, env, mission, *, show_labels: bool) -> None:
    start = mission.start if mission is not None else env.start
    ax.scatter(
        start[1],
        start[0],
        s=42,
        facecolors=PALETTE["start"],
        edgecolors=PALETTE["free"],
        marker="o",
        linewidths=0.75,
        zorder=12,
    )
    if mission is None:
        return
    x_values = [point[1] for point in mission.targets]
    y_values = [point[0] for point in mission.targets]
    ax.scatter(
        x_values,
        y_values,
        s=34,
        facecolors=PALETTE["target"],
        edgecolors=PALETTE["free"],
        marker="D",
        linewidths=0.70,
        zorder=12,
    )
    if show_labels:
        for index, point in enumerate(mission.targets, 1):
            ax.text(
                point[1] + 2.0,
                point[0] - 2.0,
                rf"$I_{{{index}}}$",
                fontsize=6.6,
                color=PALETTE["ink"],
                zorder=13,
                bbox={
                    "boxstyle": "square,pad=0.08",
                    "facecolor": PALETTE["free"],
                    "edgecolor": "none",
                },
            )


def _draw_closure_outline(ax, closure_mask: np.ndarray, label: str | None) -> None:
    changed = np.argwhere(np.asarray(closure_mask, dtype=bool))
    if changed.size == 0:
        return
    row_min, col_min = changed.min(axis=0)
    row_max, col_max = changed.max(axis=0)
    ax.add_patch(
        Rectangle(
            (col_min - 0.5, row_min - 0.5),
            col_max - col_min + 1,
            row_max - row_min + 1,
            fill=False,
            edgecolor=PALETTE["repair"],
            linewidth=1.15,
            linestyle=(0, (3.0, 1.6)),
            zorder=21,
        )
    )
    if label:
        ax.annotate(
            label,
            xy=((col_min + col_max) / 2, row_min - 0.5),
            xytext=(8, -12),
            textcoords="offset points",
            ha="left",
            va="top",
            color=PALETTE["ink"],
            fontsize=8.0,
            fontweight="bold",
            zorder=22,
            bbox={
                "boxstyle": "square,pad=0.12",
                "facecolor": PALETTE["free"],
                "edgecolor": "none",
            },
        )


def draw_environment(
    ax,
    env,
    mission=None,
    title: str | None = None,
    show_labels: bool = True,
    *,
    grid: np.ndarray | None = None,
    show_route: bool = True,
    closure_mask: np.ndarray | None = None,
    closure_label: str | None = None,
):
    """Draw a BESS occupancy map with consistent map and mission semantics.

    The dashed connector is the prescribed inspection order, not a planned or
    collision-checked path. Pass ``show_route=False`` for path comparisons.
    """

    occupancy = env.grid if grid is None else np.asarray(grid)
    image = ax.imshow(
        occupancy,
        cmap=_MAP_CMAP,
        vmin=0,
        vmax=1,
        origin="upper",
        interpolation="nearest",
        zorder=0,
    )
    if mission is not None and show_route:
        route = mission.route_points
        ax.plot(
            [point[1] for point in route],
            [point[0] for point in route],
            linestyle=(0, (3.5, 2.2)),
            linewidth=0.72,
            color=PALETTE["mission"],
            zorder=6,
        )
    _draw_mission_markers(ax, env, mission, show_labels=show_labels)
    if closure_mask is not None:
        _draw_closure_outline(ax, closure_mask, closure_label)
    if title:
        ax.set_title(title, pad=5.0)
    _frame_map_axis(ax, occupancy.shape)
    return image


def draw_scalar_field(
    ax,
    env,
    values: np.ndarray,
    cmap: Colormap,
    *,
    title: str | None = None,
    marker_points: Sequence[tuple[int, int]] | None = None,
    start_point: tuple[int, int] | None = None,
):
    """Draw a free-space scalar field above the black/white occupancy map.

    Values are max-normalized only for rendering; the algorithm's underlying
    array is not changed. Obstacles always remain exactly ``#111111``.
    """

    field = np.asarray(values, dtype=float)
    if field.shape != env.grid.shape:
        raise ValueError("Scalar field and environment must have equal shapes")
    display = np.zeros_like(field, dtype=float)
    free = env.grid > 0
    finite = free & np.isfinite(field)
    maximum = float(np.max(field[finite])) if np.any(finite) else 0.0
    if maximum > 0:
        display[finite] = np.clip(field[finite] / maximum, 0.0, 1.0)

    ax.imshow(
        env.grid,
        cmap=_MAP_CMAP,
        vmin=0,
        vmax=1,
        origin="upper",
        interpolation="nearest",
        zorder=0,
    )
    image = ax.imshow(
        np.ma.masked_where(~free, display),
        cmap=cmap,
        vmin=0,
        vmax=1,
        origin="upper",
        interpolation="nearest",
        zorder=2,
    )
    start = env.start if start_point is None else start_point
    ax.scatter(
        start[1],
        start[0],
        s=34,
        facecolors=PALETTE["start"],
        # A dark outline keeps the start visible when the blue geometry field
        # reaches its maximum at the same location.
        edgecolors=PALETTE["ink"],
        marker="o",
        linewidths=0.85,
        zorder=12,
    )
    if marker_points:
        ax.scatter(
            [point[1] for point in marker_points],
            [point[0] for point in marker_points],
            s=28,
            facecolors=PALETTE["target"],
            edgecolors=PALETTE["free"],
            marker="D",
            linewidths=0.60,
            zorder=12,
        )
    if title:
        ax.set_title(title, pad=5.0)
    _frame_map_axis(ax, env.grid.shape)
    return image


def draw_path(
    ax,
    env,
    path,
    label: str,
    color: str | None = None,
    lw: float = 1.75,
):
    """Draw one planned path without transparency or decorative halo.

    Paths are collision-free and therefore lie in white free space.  A halo
    is redundant in the manuscript figures and creates a shadow-like layer
    whose apparent weight changes with export backend.
    """

    del env  # kept in the signature for call-site compatibility
    if not path:
        return None
    return ax.plot(
        [point[1] for point in path],
        [point[0] for point in path],
        label=label,
        color=color or PALETTE.get(label, PALETTE["ink"]),
        linewidth=lw,
        zorder=10,
    )[0]
