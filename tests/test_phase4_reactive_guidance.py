"""Phase 4 tests: reactive controllers (VFH+, DWA, VFG, MPPI), guard modes (hyst, cbf), guidance & intercept laws."""

from __future__ import annotations

import math

import numpy as np
import pytest

from uavguide.config import Config, SimParams, TargetParams
from uavguide.guidance_laws import GUIDANCE_LAWS, INTERCEPT_LAWS, make_guidance
from uavguide.navcore import METHODS, Navigator, NavState, NavTarget, NavZones
from uavguide.pursuit import PursuitPolicy, PursuitScenario, pursue
from uavguide.reactive import GUARD_MODES, REACTIVE_METHODS, CbfGuard
from uavguide.target import MovingTarget
from uavguide.vehicle import VehicleState
from uavguide.world import Obstacle, World

BOUNDS = (0.0, 0.0, 600.0, 600.0)


@pytest.mark.parametrize("method", list(REACTIVE_METHODS))
def test_reactive_controllers_fly_around_obstacle_and_capture(method):
    assert method in METHODS
    world = World(BOUNDS, [Obstacle(240.0, 240.0, 30.0)])
    tgt = MovingTarget(TargetParams(mode="fixed"), BOUNDS, start=(480.0, 480.0))
    sc = PursuitScenario(world, tgt, VehicleState(50.0, 50.0, math.radians(45.0), 20.0))
    cfg = Config(sim=SimParams(t_max=100.0))
    log = pursue(sc, method, PursuitPolicy(2.0, guard=True), cfg)
    assert log.captured
    assert log.clearance.min() > 0.0
    assert np.abs(log.phi).max() <= cfg.vehicle.roll_max + 1e-9


def test_mppi_is_deterministic():
    world = World(BOUNDS, [Obstacle(250.0, 250.0, 30.0)])
    tgt = MovingTarget(TargetParams(mode="fixed"), BOUNDS, start=(480.0, 480.0))
    sc = PursuitScenario(world, tgt, VehicleState(50.0, 50.0, math.radians(45.0), 20.0))
    cfg = Config(sim=SimParams(t_max=20.0))
    a = pursue(sc, "MPPI", PursuitPolicy(2.0, guard=False), cfg)
    b = pursue(sc, "MPPI", PursuitPolicy(2.0, guard=False), cfg)
    assert np.array_equal(a.pos, b.pos)


@pytest.mark.parametrize("law", list(GUIDANCE_LAWS))
def test_guidance_laws_reduce_cross_track_error(law):
    cfg = Config()
    g = make_guidance(law, cfg.guidance, cfg.vehicle)
    # 15 m right of north-bound track (0,0)->(0,500), flying north -> must roll LEFT (negative)
    out = g.update_waypoint(np.array([15.0, 50.0]), np.array([0.0, 20.0]),
                            np.array([0.0, 0.0]), np.array([0.0, 500.0]), 0.02)
    assert out.roll_cmd < 0.0
    assert abs(out.roll_cmd) <= cfg.vehicle.roll_max + 1e-12
    assert out.xtrack_right == pytest.approx(15.0, abs=1e-6)


@pytest.mark.parametrize("law", list(GUIDANCE_LAWS))
def test_guidance_laws_complete_pursuit(law):
    world = World(BOUNDS, [Obstacle(250.0, 250.0, 25.0)])
    tgt = MovingTarget(TargetParams(mode="fixed"), BOUNDS, start=(480.0, 480.0))
    sc = PursuitScenario(world, tgt, VehicleState(50.0, 50.0, math.radians(45.0), 20.0))
    cfg = Config(sim=SimParams(t_max=90.0))
    log = pursue(sc, "Theta* + DP", PursuitPolicy(2.0, guard=True, guidance_law=law), cfg)
    assert log.captured and log.clearance.min() > 0.0


@pytest.mark.parametrize("intercept", INTERCEPT_LAWS)
def test_intercept_laws_catch_moving_target(intercept):
    world = World(BOUNDS, [])
    tgt = MovingTarget(TargetParams(mode="line", speed=16.0), BOUNDS, start=(350.0, 250.0), heading_deg=45.0)
    sc = PursuitScenario(world, tgt, VehicleState(60.0, 60.0, math.radians(60.0), 20.0))
    cfg = Config(sim=SimParams(t_max=100.0))
    log = pursue(sc, "Theta*", PursuitPolicy(1.0, guard=True, intercept_law=intercept), cfg)
    assert log.captured


@pytest.mark.parametrize("gmode", GUARD_MODES)
def test_guard_modes_steer_away_from_head_on_obstacle(gmode):
    cfg = Config()
    zone = NavZones(np.array([[100.0, 165.0]]), np.array([25.0]), BOUNDS)
    nav = Navigator("A*", cfg, guard=True, guard_mode=gmode)
    st = NavState(0.0, 100.0, 100.0, 0.0, 0.0, 20.0, np.array([0.0, 20.0]))
    cmd = nav.update(st, NavTarget(np.array([100.0, 500.0]), np.zeros(2)), zone, 0.02)
    assert cmd.guard_active and abs(cmd.roll) > 0.05


def test_cbf_guard_is_inactive_in_open_sky():
    cfg = Config()
    cbf = CbfGuard(cfg.vehicle, bounds=BOUNDS, margin=8.0)
    st = NavState(0.0, 300.0, 300.0, 0.0, 0.0, 20.0, np.array([0.0, 20.0]))
    roll, active = cbf(st, (0.0, 0.0), 0.1, np.empty((0, 2)), np.empty(0))
    assert not active and roll == pytest.approx(0.1)
