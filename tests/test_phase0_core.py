"""Phase 0 tests: PlanContext, measured latency, Holm-Bonferroni, Pareto front, extended metrics."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from uavguide.compare import holm_bonferroni, pairwise_table, pareto_front, summarize
from uavguide.config import Config, SimParams
from uavguide.metrics import Metrics, compute_metrics
from uavguide.navcore import Navigator, NavState, NavTarget, NavZones
from uavguide.planners import (
    PLANNERS,
    PLANNER_META,
    PlanContext,
    PlanOutcome,
    planners_by_family,
    register_planner,
    run_planner,
)
from uavguide.planner import GridMap
from uavguide.pursuit import PursuitPolicy, pursue
from uavguide.scenarios import make_scenario
from uavguide.world import default_world


def test_plan_context_passed_and_legacy_compatible():
    cfg = Config()
    w = default_world()
    g = GridMap(w, cfg.planner.grid_res, cfg.planner.safety_margin)
    ctx = PlanContext(heading=math.radians(45.0), speed=20.0, turn_radius=58.0)
    out = run_planner("A*", g, w, (30.0, 30.0), (570.0, 570.0), cfg.planner, ctx)
    assert len(out.route) >= 2 and out.expanded > 0
    assert "A*" in PLANNER_META and "A*" in planners_by_family("grid")


def test_measured_plan_latency_is_accepted_and_delays_switch():
    cfg = Config()
    nav = Navigator("Theta*", cfg, replan_interval=0.5, plan_latency="measured")
    bounds = (0.0, 0.0, 600.0, 600.0)
    zones = NavZones(np.array([[300.0, 300.0]]), np.array([30.0]), bounds)
    tgt = NavTarget(np.array([500.0, 500.0]), np.zeros(2))
    gv = np.array([14.0, 14.0])
    cmd0 = nav.update(NavState(0.0, 100.0, 100.0, math.radians(45), 0.0, 20.0, gv), tgt, zones, 0.02)
    assert cmd0.event is not None and cmd0.event.reason == "initial"
    cmd1 = nav.update(NavState(0.5, 110.0, 110.0, math.radians(45), 0.0, 20.0, gv), tgt, zones, 0.02)
    assert cmd1.event is not None and cmd1.event.reason == "periodic"
    with pytest.raises(ValueError):
        Navigator("Theta*", cfg, plan_latency="invalid")


def test_control_effort_and_guard_switches_recorded():
    cfg = replace(Config(), sim=SimParams(t_max=30.0))
    sc = make_scenario(3, cfg)
    log = pursue(sc, "A* + DP", PursuitPolicy(2.0, guard=True), cfg)
    m = compute_metrics(log, sc, cfg)
    assert m.control_effort >= 0.0
    assert isinstance(m.guard_switches, int) and m.guard_switches >= 0


def test_holm_bonferroni_monotonic_and_bounded():
    raw = {"a": 0.005, "b": 0.02, "c": 0.04, "d": 0.30}
    adj = holm_bonferroni(raw)
    assert set(adj) == set(raw)
    assert adj["a"] == pytest.approx(0.02)
    assert adj["b"] == pytest.approx(0.06)
    assert adj["c"] == pytest.approx(0.08)
    assert adj["d"] == pytest.approx(0.30)
    assert all(raw[k] <= adj[k] <= 1.0 for k in raw)


def test_pairwise_table_and_pareto_front():
    def mk(name, ok, ms):
        return Metrics(name, ok, not ok, False, ok, 50.0 if ok else math.nan, 1000.0, 10.0, 10.0,
                       5, ms, ms, 100, 5.0, 20.0, 5.0, 5.0 if ok else math.nan)

    rows = {
        "fast_good": [mk("fast_good", True, 2.0)] * 9 + [mk("fast_good", False, 2.0)],
        "slow_best": [mk("slow_best", True, 20.0)] * 10,
        "slow_bad": [mk("slow_bad", True, 15.0)] * 3 + [mk("slow_bad", False, 15.0)] * 7,
    }
    summ = summarize(rows)
    assert "plan_ms_p95" in summ["fast_good"] and "not_caught_rate" in summ["fast_good"]
    front = pareto_front(summ)
    assert set(front) == {"fast_good", "slow_best"}
    table = pairwise_table(rows, baseline="slow_best", n_boot=200, seed=0)
    assert len(table) == 2 and all("p_adj" in r for r in table)
