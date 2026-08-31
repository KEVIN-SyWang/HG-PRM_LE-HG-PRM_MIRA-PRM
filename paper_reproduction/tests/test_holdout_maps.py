from __future__ import annotations

import copy

import numpy as np
import pytest

from mira_prm.algorithms.astar_grid import astar_grid
from mira_prm.environments.bess_maps import BESSMap, get_bess_map
from mira_prm.environments.holdout_maps import (
    DEVELOPMENT_MAP_NAMES,
    HOLDOUT_FAMILIES,
    HOLDOUT_GENERATOR_VERSION,
    HOLDOUT_SPLIT_NAME,
    build_holdout_manifest,
    generate_holdout_map,
    holdout_map_hash,
    manifest_hash,
)


@pytest.mark.parametrize("family", HOLDOUT_FAMILIES)
def test_holdout_family_is_closed_connected_and_astar_reachable(family: str) -> None:
    env = generate_holdout_map(family, map_seed=104, height=72, width=96, service_point_count=10)

    assert isinstance(env, BESSMap)
    assert env.name.startswith(f"holdout-{family}-")
    assert env.grid.shape == (72, 96)
    assert env.grid.dtype == np.uint8
    assert set(np.unique(env.grid)) <= {0, 1}
    assert np.all(env.grid[:3, :] == 0)
    assert np.all(env.grid[-3:, :] == 0)
    assert np.all(env.grid[:, :3] == 0)
    assert np.all(env.grid[:, -3:] == 0)
    assert env.grid[env.start] == 1
    assert len(env.service_points) == 10
    assert len(env.service_zones) == 10

    # Exercise the same no-corner-cutting grid oracle used by the experiments,
    # not merely the generator's internal component audit.
    for point in env.service_points.values():
        assert env.grid[point] == 1
        query = astar_grid(env.grid, env.start, point)
        assert query.success
        assert query.path is not None
        assert query.path[0] == env.start
        assert query.path[-1] == point


@pytest.mark.parametrize("family", HOLDOUT_FAMILIES)
def test_seeded_generation_is_bitwise_deterministic_and_isolated(family: str) -> None:
    first = generate_holdout_map(family, map_seed=77, height=80, width=112)
    # Global RNG activity must not affect a frozen holdout unit.
    np.random.seed(999)
    _ = np.random.random(500)
    second = generate_holdout_map(family, map_seed=77, height=80, width=112)
    different = generate_holdout_map(family, map_seed=78, height=80, width=112)

    assert first is not second
    assert first.grid is not second.grid
    assert first.grid.tobytes() == second.grid.tobytes()
    assert dict(first.service_points) == dict(second.service_points)
    assert dict(first.service_zones) == dict(second.service_zones)
    assert holdout_map_hash(first) == holdout_map_hash(second)
    assert first.grid.tobytes() != different.grid.tobytes()
    assert holdout_map_hash(first) != holdout_map_hash(different)


def test_holdout_map_fields_are_immutable() -> None:
    env = generate_holdout_map("maze", map_seed=3, height=64, width=80)

    assert not env.grid.flags.writeable
    with pytest.raises(ValueError):
        env.grid[env.start] = 0
    with pytest.raises(TypeError):
        env.service_points["EXTRA"] = env.start  # type: ignore[index]
    with pytest.raises(TypeError):
        env.service_zones["H01"] = "development"  # type: ignore[index]
    with pytest.raises(TypeError):
        env.closures["closure"] = (slice(0, 1), slice(0, 1))  # type: ignore[index]
    with pytest.raises(AttributeError):
        env.name = "regular"


def test_manifest_is_canonical_self_hashing_and_freezes_the_split() -> None:
    first = build_holdout_manifest(
        map_seeds=[9, 2, 9],
        families=["random_obstacle", "maze", "random_obstacle"],
        height=64,
        width=80,
        service_point_count=8,
    )
    second = build_holdout_manifest(
        map_seeds=[2, 9],
        families=["random_obstacle", "maze"],
        height=64,
        width=80,
        service_point_count=8,
    )

    assert first == second
    assert first["generator_version"] == HOLDOUT_GENERATOR_VERSION
    assert first["split"] == HOLDOUT_SPLIT_NAME
    assert first["development_maps_reused"] is False
    assert first["map_seeds"] == [2, 9]
    assert len(first["maps"]) == 4
    assert first["manifest_sha256"] == manifest_hash(first)

    tampered = copy.deepcopy(first)
    tampered["maps"][0]["map_seed"] = 999  # type: ignore[index]
    assert manifest_hash(tampered) != first["manifest_sha256"]


def test_holdout_split_never_reuses_a_development_map() -> None:
    holdouts = [
        generate_holdout_map(family, map_seed=41, height=160, width=220)
        for family in HOLDOUT_FAMILIES
    ]
    development = [get_bess_map(name) for name in sorted(DEVELOPMENT_MAP_NAMES)]

    assert DEVELOPMENT_MAP_NAMES.isdisjoint(env.name for env in holdouts)
    for holdout in holdouts:
        assert all(not np.array_equal(holdout.grid, dev.grid) for dev in development)
        assert set(holdout.service_points).isdisjoint(
            name for dev in development for name in dev.service_points
        )


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"family": "not-a-family", "map_seed": 0}, KeyError),
        ({"family": "maze", "map_seed": 0, "height": 47}, ValueError),
        ({"family": "rooms", "map_seed": 0, "width": 63}, ValueError),
        ({"family": "random_obstacle", "map_seed": 0, "service_point_count": 7}, ValueError),
    ],
)
def test_invalid_holdout_specification_is_rejected(kwargs: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        generate_holdout_map(**kwargs)  # type: ignore[arg-type]
