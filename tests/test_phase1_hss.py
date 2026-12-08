"""Phase 1 tests: Celebi-UAV/HSS (`hss_new`) planners, hysteresis guard, competition harness, ctypes bridge."""

from __future__ import annotations

import math

import numpy as np
import pytest

from uavguide.competition import (
    HssCppBridge,
    make_competition_scenario,
    simulate_guided,
    summarize_competition,
)
from uavguide.config import Config, SimParams, TargetParams
from uavguide.dubins import (
    dubins_cs,
    dubins_csc,
    dubins_csc_length,
    dubins_rrt_star,
    hybrid_astar,
    old_solver_georota,
)
from uavguide.navigator import NavParams, Navigator, yarisma_ayari
from uavguide.planners import PLANNERS, PlanContext, run_planner
from uavguide.planner import GridMap
from uavguide.pursuit import PursuitPolicy, PursuitScenario, pursue
from uavguide.target import MovingTarget
from uavguide.vehicle import VehicleState
from uavguide.world import Obstacle, World


BOUNDS = (0.0, 0.0, 600.0, 600.0)


def test_dubins_cs_and_csc_geometry():
    pts_cs, length_cs = dubins_cs((100.0, 100.0), 0.0, (300.0, 300.0), R=58.0, side=1)
    assert pts_cs is not None and length_cs > math.hypot(200.0, 200.0)
    assert pts_cs[-1] == pytest.approx((300.0, 300.0))

    length_est = dubins_csc_length((100.0, 100.0), 0.0, (350.0, 350.0), math.radians(90.0), R=58.0)
    pts_csc, length_act = dubins_csc((100.0, 100.0), 0.0, (350.0, 350.0), math.radians(90.0), R=58.0)
    assert pts_csc is not None
    assert length_act == pytest.approx(length_est, rel=1e-3)


def test_hybrid_astar_and_dubins_rrt_avoid_obstacle():
    world = World(BOUNDS, [Obstacle(300.0, 300.0, 45.0)])
    hyb = hybrid_astar(world, (100.0, 300.0), math.radians(90.0), (500.0, 300.0),
                       turn_radius=55.0, margin=12.0, hard_margin=5.0)
    assert hyb is not None and len(hyb.path) >= 2
    assert world.path_clearance(hyb.path) >= 4.0

    rrt = dubins_rrt_star(world, (100.0, 300.0), math.radians(90.0), (500.0, 300.0),
                          turn_radius=55.0, margin=12.0, hard_margin=5.0, n_samples=180, seed=42)
    assert rrt is not None and len(rrt.path) >= 2
    assert world.path_clearance(rrt.path) >= 4.0

    # Deterministic repeat
    rrt2 = dubins_rrt_star(world, (100.0, 300.0), math.radians(90.0), (500.0, 300.0),
                           turn_radius=55.0, margin=12.0, hard_margin=5.0, n_samples=180, seed=42)
    assert np.array_equal(rrt.path, rrt2.path)


def test_georota_old_solver_avoids_single_obstacle():
    world = World(BOUNDS, [Obstacle(300.0, 300.0, 35.0)])
    res = old_solver_georota(world, (80.0, 300.0), (520.0, 300.0), heading_rad=math.radians(90.0), margin=12.0)
    assert len(res.path) >= 3
    assert world.path_clearance(res.path) > 0.0


@pytest.mark.parametrize("name", [
    "Hybrid A* + Dubins",
    "Hybrid A* + CSC",
    "A* + Hybrid Fallback",
    "Dubins-RRT*",
    "GeoRota (Old)",
])
def test_hss_planners_registered_and_fly_closed_loop(name):
    assert name in PLANNERS
    world = World(BOUNDS, [Obstacle(200.0, 200.0, 30.0), Obstacle(350.0, 300.0, 25.0)])
    tgt = MovingTarget(TargetParams(mode="fixed"), BOUNDS, start=(500.0, 480.0))
    sc = PursuitScenario(world, tgt, VehicleState(40.0, 40.0, math.radians(45.0), 20.0))
    cfg = Config(sim=SimParams(t_max=120.0))
    log = pursue(sc, name, PursuitPolicy(2.0, guard=True), cfg)
    assert log.captured
    assert log.clearance.min() > 0.0


def test_navigator_hss_new_hysteresis_area_return_and_modes():
    poly = np.array([[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0], [0.0, 1000.0]])
    p = yarisma_ayari()
    assert p.roll_max_deg == 27.0 and p.guard_hyst == 10.0 and p.area_return is True

    nav = Navigator(poly, p)
    nav.set_zones(np.array([[500.0, 500.0, 60.0]]))
    # Outside polygon -> area_return escape
    cmd_out = nav.update(0.0, (-30.0, 500.0), 270.0, 20.0, (700.0, 500.0))
    assert cmd_out.status == "escape" and cmd_out.reason == "outside the area"
    assert cmd_out.point[0] > 0.0

    # plan_mode 1, 2, 3, 4 and planner_name dispatch
    for mode in (1, 2, 3, 4):
        n2 = Navigator(poly, yarisma_ayari(plan_mode=mode, rrt_n=80, yakin_takip=150.0))
        n2.set_zones(np.array([[500.0, 500.0, 60.0]]))
        c = n2.update(0.0, (200.0, 500.0), 90.0, 20.0, (800.0, 500.0), target_vel=(17.0, 0.0))
        assert c.status in ("route", "guard") and len(c.route) >= 2

    n_reg = Navigator(poly, yarisma_ayari(planner_name="Theta* + DP"))
    n_reg.set_zones(np.array([[500.0, 500.0, 60.0]]))
    c_reg = n_reg.update(0.0, (200.0, 500.0), 90.0, 20.0, (800.0, 500.0))
    assert c_reg.planner_used == "Theta* + DP"


def test_competition_guided_simulation_and_summary():
    sc = make_competition_scenario(1, t_max=30.0)
    m_astar = simulate_guided(sc, yarisma_ayari(plan_mode=0), method_name="A*+new_hyst")
    m_hyb = simulate_guided(sc, yarisma_ayari(plan_mode=1, yakin_takip=200.0), method_name="Hybrid+new_hyst")
    assert m_astar.plan_ms_mean >= 0.0 and m_hyb.plan_ms_mean >= 0.0
    summ = summarize_competition({"A*": [m_astar], "Hybrid": [m_hyb]})
    assert set(summ) == {"A*", "Hybrid"}
    assert 0.0 <= summ["A*"]["hss_clean_pct"] <= 100.0


def test_cpp_bridge_missing_library_fails_gracefully():
    assert HssCppBridge.try_load(["/nonexistent/libhss_capi.so"]) is None
    with pytest.raises(FileNotFoundError):
        HssCppBridge("/nonexistent/libhss_capi.so")
