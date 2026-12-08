"""Phase 5 tests: Metaheuristics (PSO, ACO, GA), full registry coverage, and i18n parity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from i18n import TEXT
from uavguide.config import Config, SimParams, TargetParams
from uavguide.metaheuristics import aco_planner, ga_planner, pso_planner
from uavguide.navcore import METHODS
from uavguide.planners import PLANNERS, PLANNER_META, planners_by_family
from uavguide.pursuit import PursuitPolicy, PursuitScenario, pursue
from uavguide.target import MovingTarget
from uavguide.vehicle import VehicleState
from uavguide.world import Obstacle, World

BOUNDS = (0.0, 0.0, 600.0, 600.0)


@pytest.mark.parametrize("fn", [pso_planner, aco_planner, ga_planner])
def test_metaheuristics_deterministic_and_collision_free(fn):
    world = World(BOUNDS, [Obstacle(300.0, 300.0, 40.0)])
    r1 = fn(world, (80.0, 300.0), (520.0, 300.0), margin=10.0, seed=99)
    r2 = fn(world, (80.0, 300.0), (520.0, 300.0), margin=10.0, seed=99)
    assert r1 is not None and r2 is not None
    assert np.array_equal(r1.path, r2.path)
    assert world.path_clearance(r1.path) >= 9.5


@pytest.mark.parametrize("name", ["PSO", "ACO", "GA"])
def test_metaheuristics_registered_and_fly_closed_loop(name):
    assert name in PLANNERS
    assert set(planners_by_family("metaheuristic")) == {"PSO", "ACO", "GA"}
    world = World(BOUNDS, [Obstacle(200.0, 200.0, 30.0), Obstacle(350.0, 300.0, 25.0)])
    tgt = MovingTarget(TargetParams(mode="fixed"), BOUNDS, start=(500.0, 480.0))
    sc = PursuitScenario(world, tgt, VehicleState(40.0, 40.0, math.radians(45.0), 20.0))
    cfg = Config(sim=SimParams(t_max=120.0))
    log = pursue(sc, name, PursuitPolicy(2.0, guard=True), cfg)
    assert log.captured
    assert log.clearance.min() > 0.0


def test_all_algorithm_families_present_and_i18n_balanced():
    assert set(TEXT["tr"]) == set(TEXT["en"])
    families = {info.family for info in PLANNER_META.values()}
    assert families == {"grid", "geometric", "sampling", "kinodynamic", "metaheuristic", "baseline"}
    assert len(PLANNERS) >= 30
    assert len(METHODS) >= 36
