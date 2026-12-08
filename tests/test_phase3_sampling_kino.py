"""Phase 3 tests: RRT, RRT-Connect, RRT*, Informed RRT*, BIT*, PRM*, Dubins-PRM, Trochoid, Lattice, B-Spline, Clothoid."""

from __future__ import annotations

import math

import numpy as np
import pytest

from uavguide.config import Config, SimParams, TargetParams
from uavguide.kinodynamic import bspline_smooth, clothoid_fillet_smooth, dubins_prm, state_lattice, trochoid_planner
from uavguide.planners import PLANNERS, planners_by_family
from uavguide.pursuit import PursuitPolicy, PursuitScenario, pursue
from uavguide.sampling_planners import bit_star, informed_rrt_star, prm_star, rrt, rrt_connect, rrt_star
from uavguide.target import MovingTarget
from uavguide.vehicle import VehicleState
from uavguide.world import Obstacle, World

BOUNDS = (0.0, 0.0, 600.0, 600.0)


def test_sampling_planners_find_safe_deterministic_paths():
    world = World(BOUNDS, [Obstacle(300.0, 300.0, 45.0)])
    for fn in (rrt, rrt_connect, rrt_star, informed_rrt_star, bit_star, prm_star):
        r1 = fn(world, (80.0, 300.0), (520.0, 300.0), margin=10.0, seed=123)
        r2 = fn(world, (80.0, 300.0), (520.0, 300.0), margin=10.0, seed=123)
        assert r1 is not None and r2 is not None
        assert np.array_equal(r1.path, r2.path)
        assert world.path_clearance(r1.path) >= 9.5


def test_prm_star_reuses_cached_roadmap():
    world = World(BOUNDS, [Obstacle(300.0, 300.0, 45.0)])
    cache: dict = {}
    r1 = prm_star(world, (80.0, 300.0), (520.0, 300.0), margin=10.0, cache=cache)
    assert r1 is not None and "prm_star" in cache
    rm_id = id(cache["prm_star"])
    r2 = prm_star(world, (100.0, 280.0), (500.0, 320.0), margin=10.0, cache=cache)
    assert r2 is not None and id(cache["prm_star"]) == rm_id


def test_kinodynamic_planners_and_smoothers():
    world = World(BOUNDS, [Obstacle(300.0, 300.0, 40.0)])
    # Trochoid adapts to wind
    r_calm = trochoid_planner(world, (100.0, 300.0), math.radians(90.0), (500.0, 300.0),
                              airspeed=20.0, wind=(0.0, 0.0), turn_radius_air=55.0, margin=10.0)
    r_wind = trochoid_planner(world, (100.0, 300.0), math.radians(90.0), (500.0, 300.0),
                              airspeed=20.0, wind=(0.0, 5.0), turn_radius_air=55.0, margin=10.0)
    assert r_calm is not None and r_wind is not None
    assert world.path_clearance(r_wind.path) >= 4.0
    assert not np.array_equal(r_calm.path, r_wind.path)

    # Dubins-PRM and State Lattice
    r_dprm = dubins_prm(world, (100.0, 300.0), math.radians(90.0), (500.0, 300.0),
                        turn_radius=55.0, margin=10.0, seed=7)
    r_lat = state_lattice(world, (100.0, 300.0), math.radians(90.0), (500.0, 300.0),
                          turn_radius=55.0, margin=10.0)
    assert r_dprm is not None and r_lat is not None
    assert world.path_clearance(r_dprm.path) >= 4.0
    assert world.path_clearance(r_lat.path) >= 4.0

    # B-Spline and Clothoid smoothers preserve clearance on sharp corners
    poly = np.array([[80.0, 300.0], [300.0, 420.0], [520.0, 300.0]])
    s_bs = bspline_smooth(poly, world, margin=10.0)
    s_cl = clothoid_fillet_smooth(poly, world, turn_radius=55.0, margin=10.0)
    assert len(s_bs) > len(poly) and world.path_clearance(s_bs) >= 8.5
    assert len(s_cl) > len(poly) and world.path_clearance(s_cl) >= 8.5


@pytest.mark.parametrize("name", [
    "RRT",
    "RRT-Connect",
    "RRT*",
    "Informed RRT*",
    "BIT*",
    "PRM*",
    "Dubins-PRM",
    "Trochoid (Wind)",
    "State Lattice",
    "Theta* + B-Spline",
    "Theta* + Clothoid",
])
def test_phase3_planners_registered_and_fly_closed_loop(name):
    assert name in PLANNERS
    assert set(planners_by_family("sampling")) >= {"RRT", "RRT-Connect", "RRT*", "Informed RRT*", "BIT*", "PRM*"}
    world = World(BOUNDS, [Obstacle(200.0, 200.0, 30.0), Obstacle(350.0, 300.0, 25.0)])
    tgt = MovingTarget(TargetParams(mode="fixed"), BOUNDS, start=(500.0, 480.0))
    sc = PursuitScenario(world, tgt, VehicleState(40.0, 40.0, math.radians(45.0), 20.0), wind=(3.0, -1.0))
    cfg = Config(sim=SimParams(t_max=120.0))
    log = pursue(sc, name, PursuitPolicy(2.0, guard=True), cfg)
    assert log.captured
    assert log.clearance.min() > 0.0
