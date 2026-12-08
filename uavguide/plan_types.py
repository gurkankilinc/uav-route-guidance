"""Shared planner types and global registry (leaf module — no planner imports)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import PlannerParams
from .planner import GridMap
from .world import World


@dataclass
class PlanOutcome:
    route: np.ndarray       # (N, 2), start..goal
    expanded: int           # search nodes expanded
    plan_ms: float          # wall-clock time of search + simplification


@dataclass(frozen=True)
class PlanContext:
    """Optional dynamic context passed to planners that use heading, turn radius, wind, or incremental state."""

    heading: float | None = None              # aircraft heading / ground course [rad, CW from north]
    goal_heading: float | None = None         # desired arrival heading [rad, CW from north]
    speed: float = 20.0                       # m/s
    turn_radius: float = 58.0                 # m, minimum turn radius R(V)
    wind: tuple[float, float] = (0.0, 0.0)    # (east, north) m/s
    hard_margin: float = 5.0                  # m, relaxed clearance near start
    seed: int = 20261120                      # deterministic seed for stochastic planners
    cache: dict | None = None                 # mutable per-navigator cache (D* Lite, PRM, etc.)


@dataclass(frozen=True)
class PlannerInfo:
    family: str                               # "grid" | "geometric" | "sampling" | "kinodynamic" | "metaheuristic" | "baseline"
    kinodynamic: bool = False
    description: str = ""


PlanFn = Callable[..., PlanOutcome]

PLANNERS: dict[str, PlanFn] = {}
PLANNER_META: dict[str, PlannerInfo] = {}


def register_planner(name: str, fn: PlanFn, family: str = "grid", kinodynamic: bool = False,
                     description: str = "") -> None:
    """Register a planner in the global registry with family metadata."""
    PLANNERS[name] = fn
    PLANNER_META[name] = PlannerInfo(family=family, kinodynamic=kinodynamic, description=description)


def run_planner(name: str, grid: GridMap, world: World, start, goal, params: PlannerParams,
                ctx: PlanContext | None = None) -> PlanOutcome:
    """Call a registered planner, passing PlanContext if accepted."""
    fn = PLANNERS[name]
    try:
        return fn(grid, world, start, goal, params, ctx)
    except TypeError:
        return fn(grid, world, start, goal, params)


def planners_by_family(family: str) -> list[str]:
    return [name for name, info in PLANNER_META.items() if info.family == family]
