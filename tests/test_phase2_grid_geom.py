"""Phase 2 tests: Dijkstra, Weighted A*, JPS, Lazy Theta*, D* Lite, FMM, Visibility Graph, Voronoi (GVD)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from uavguide.config import Config, SimParams, TargetParams
from uavguide.geom_planners import visibility_graph, voronoi_roadmap
from uavguide.grid_planners import dijkstra, dstar_lite, edt_2d, fast_marching, jps, lazy_theta_star, weighted_astar
from uavguide.planner import GridMap, astar
from uavguide.planners import PLANNERS, planners_by_family
from uavguide.pursuit import PursuitPolicy, PursuitScenario, pursue
from uavguide.target import MovingTarget
from uavguide.vehicle import VehicleState
from uavguide.world import Obstacle, World, default_world, random_world


def test_jps_and_dijkstra_match_astar_optimal_length():
    w = default_world()
    g = GridMap(w, resolution=5.0, margin=10.0)
    r_a = astar(g, (30.0, 30.0), (570.0, 570.0))
    r_d = dijkstra(g, (30.0, 30.0), (570.0, 570.0))
    r_j = jps(g, (30.0, 30.0), (570.0, 570.0))
    r_w = weighted_astar(g, (30.0, 30.0), (570.0, 570.0), weight=1.5)
    assert r_d.length == pytest.approx(r_a.length, abs=1e-6)
    assert r_j.length == pytest.approx(r_a.length, abs=1e-6)
    assert r_j.expanded < r_a.expanded
    assert r_w.expanded <= r_a.expanded
    assert r_w.length <= 1.5 * r_a.length + 1e-6


def test_jps_optimal_across_random_worlds():
    for seed in (1, 3, 7):
        w = random_world(seed, n=10)
        g = GridMap(w, resolution=5.0, margin=10.0)
        ra = astar(g, (30.0, 30.0), (570.0, 570.0))
        rj = jps(g, (30.0, 30.0), (570.0, 570.0))
        assert rj.length == pytest.approx(ra.length, abs=1e-5)
        assert w.path_clearance(rj.path) >= 8.0


def test_lazy_theta_star_short_and_collision_free():
    w = default_world()
    g = GridMap(w, resolution=5.0, margin=10.0)
    ra = astar(g, (30.0, 30.0), (570.0, 570.0))
    rl = lazy_theta_star(g, (30.0, 30.0), (570.0, 570.0))
    assert rl.length <= ra.length + 1e-6
    assert w.path_clearance(rl.path) >= 7.0


def test_dstar_lite_reuses_cache_when_start_moves():
    w = default_world()
    g = GridMap(w, resolution=5.0, margin=10.0)
    cache: dict = {}
    r1 = dstar_lite(g, (30.0, 30.0), (570.0, 570.0), cache=cache)
    r2 = dstar_lite(g, (60.0, 60.0), (570.0, 570.0), cache=cache)
    assert r1.length == pytest.approx(astar(g, (30.0, 30.0), (570.0, 570.0)).length, abs=1e-5)
    assert r2.expanded < r1.expanded
    assert w.path_clearance(r2.path) >= 8.0


def test_edt_fast_marching_and_voronoi_maximize_clearance():
    occ = np.zeros((21, 21), dtype=bool)
    occ[10, 10] = True
    d = edt_2d(occ)
    assert d[10, 10] == pytest.approx(0.0)
    assert d[10, 15] == pytest.approx(5.0)
    assert d[13, 14] == pytest.approx(5.0)

    w = default_world()
    g = GridMap(w, resolution=5.0, margin=10.0)
    ra = astar(g, (30.0, 30.0), (570.0, 570.0))
    rf = fast_marching(g, w, (30.0, 30.0), (570.0, 570.0), margin=10.0)
    rv = voronoi_roadmap(g, w, (30.0, 30.0), (570.0, 570.0), margin=10.0)
    assert w.path_clearance(rf.path) >= w.path_clearance(ra.path) - 1.0
    assert w.path_clearance(rv.path) >= w.path_clearance(ra.path) - 1.0


def test_visibility_graph_beats_grid_astar_length():
    w = default_world()
    g = GridMap(w, resolution=5.0, margin=10.0)
    ra = astar(g, (30.0, 30.0), (570.0, 570.0))
    rv = visibility_graph(w, (30.0, 30.0), (570.0, 570.0), margin=10.0)
    assert rv.length < ra.length
    assert w.path_clearance(rv.path) >= 9.9


@pytest.mark.parametrize("name", [
    "Dijkstra",
    "Weighted A*",
    "JPS",
    "Lazy Theta*",
    "D* Lite",
    "Fast Marching",
    "Visibility Graph",
    "Voronoi (GVD)",
])
def test_phase2_planners_registered_and_fly_closed_loop(name):
    assert name in PLANNERS
    assert set(planners_by_family("geometric")) >= {"Visibility Graph", "Voronoi (GVD)"}
    bounds = (0.0, 0.0, 600.0, 600.0)
    world = World(bounds, [Obstacle(200.0, 200.0, 30.0), Obstacle(350.0, 300.0, 25.0)])
    tgt = MovingTarget(TargetParams(mode="fixed"), bounds, start=(500.0, 480.0))
    sc = PursuitScenario(world, tgt, VehicleState(40.0, 40.0, math.radians(45.0), 20.0))
    cfg = Config(sim=SimParams(t_max=120.0))
    log = pursue(sc, name, PursuitPolicy(2.0, guard=True), cfg)
    assert log.captured
    assert log.clearance.min() > 0.0
