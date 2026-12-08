"""Geometric path planners: Visibility Graph and Generalized Voronoi Diagram (GVD).

Both operate with continuous clearance semantics rather than pure 8-connected grid steps:
- Visibility Graph constructs circumscribed polygon vertices around inflated circular
  obstacles (plus inward-offset polygon corners) and runs lazy A* over visible pairs,
  finding the near-exact 2D Euclidean shortest path.
- Voronoi (GVD) uses the exact Euclidean distance transform to bias search along the
  medial-axis clearance ridges between obstacles, maximizing safety margin in wind.
"""

from __future__ import annotations

import heapq
import math
import time

import numpy as np

from .config import PlannerParams
from .dubins import _FastClearance
from .grid_planners import _coarse_grid, edt_2d
from .plan_types import PlanContext, PlanOutcome, register_planner
from .planner import GridMap, PlanningError, PlanResult, _NEIGHBORS, _octile
from .simplify import douglas_peucker
from .world import World


def visibility_graph(
    world: World,
    start: tuple[float, float],
    goal: tuple[float, float],
    margin: float,
    n_poly: int = 12,
    fallback_grid: GridMap | None = None,
) -> PlanResult:
    """Lazy A* over a visibility graph around circular obstacles + polygon boundary."""
    fc = _FastClearance(world)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])

    def seg_ok(a: tuple[float, float], b: tuple[float, float]) -> bool:
        return fc.seg_ok(a[0], a[1], b[0], b[1], margin)

    if seg_ok((sx, sy), (gx, gy)):
        arr = np.array([(sx, sy), (gx, gy)], dtype=float)
        return PlanResult(path=arr, length=math.hypot(gx - sx, gy - sy), expanded=1)

    # Circumscribed vertices around every circular obstacle so tangent chords keep >= margin
    nodes: list[tuple[float, float]] = [(sx, sy), (gx, gy)]
    cos_half = math.cos(math.pi / n_poly)
    angles = [2.0 * math.pi * k / n_poly for k in range(n_poly)]
    for o in world.obstacles:
        rad = (o.r + margin + 0.75) / cos_half
        for a in angles:
            vx = o.x + rad * math.cos(a)
            vy = o.y + rad * math.sin(a)
            if world.contains(vx, vy) and world.border_clearance((vx, vy)) >= margin and world.clearance((vx, vy)) >= margin:
                nodes.append((vx, vy))

    # For non-convex polygons, include slightly inward-pushed polygon vertices
    if world.polygon is not None:
        centroid = world.polygon.mean(axis=0)
        for v in world.polygon:
            d = centroid - v
            dn = float(np.hypot(*d))
            if dn > 1e-6:
                q = v + d / dn * (margin + 1.0)
                if world.contains(q[0], q[1]) and world.border_clearance(q) >= margin and world.clearance(q) >= margin:
                    nodes.append((float(q[0]), float(q[1])))

    n = len(nodes)
    cost = [math.inf] * n
    parent = [-1] * n
    closed = [False] * n
    cost[0] = 0.0
    heap = [(math.hypot(gx - sx, gy - sy), 0.0, 0)]
    expanded = 0

    while heap:
        _, c, u = heapq.heappop(heap)
        if closed[u]:
            continue
        closed[u] = True
        expanded += 1
        if u == 1:
            break
        ux, uy = nodes[u]
        # Lazy visibility checks: only test neighbors that could actually improve cost
        for v in range(n):
            if closed[v]:
                continue
            vx, vy = nodes[v]
            d = math.hypot(vx - ux, vy - uy)
            nc = c + d
            if nc >= cost[v]:
                continue
            if not seg_ok((ux, uy), (vx, vy)):
                continue
            cost[v] = nc
            parent[v] = u
            heapq.heappush(heap, (nc + math.hypot(gx - vx, gy - vy), nc, v))
    else:
        raise PlanningError("no collision-free visibility path exists between start and goal")

    chain = []
    cur = 1
    while cur >= 0:
        chain.append(nodes[cur])
        cur = parent[cur]
    chain.reverse()
    arr = np.array(chain, dtype=float)
    length = float(np.sum(np.hypot(*np.diff(arr, axis=0).T))) if len(arr) > 1 else 0.0
    return PlanResult(path=arr, length=length, expanded=expanded)


def voronoi_roadmap(
    grid: GridMap,
    world: World,
    start: tuple[float, float],
    goal: tuple[float, float],
    margin: float,
    ridge_weight: float = 4.0,
    cache: dict | None = None,
) -> PlanResult:
    """Generalized Voronoi / clearance-ridge planner maximizing distance to zones and borders.

    Computes the exact Euclidean distance transform on `grid.occ`, penalizes low-clearance
    cells strongly so search naturally locks onto the Voronoi medial axis between obstacles,
    and simplifies gently while preserving corridor clearance.
    """
    s = grid.to_cell(*start)
    g = grid.to_cell(*goal)
    if not grid.is_free(*s):
        raise PlanningError(f"start {start} is inside an inflated obstacle or out of bounds")
    if not grid.is_free(*g):
        raise PlanningError(f"goal {goal} is inside an inflated obstacle or out of bounds")

    occ = grid.occ
    nx, ny = grid.nx, grid.ny

    edt = None
    if cache is not None and "edt" in cache and cache["edt"][0] == occ.shape and np.array_equal(cache["edt"][1], occ):
        edt = cache["edt"][2]
    if edt is None:
        edt = edt_2d(occ) * grid.res
        if cache is not None:
            cache["edt"] = (occ.shape, occ.copy(), edt)

    # Voronoi ridge potential: high penalty close to inflated boundary, ~1.0 along medial axis
    scale = max(2.5 * margin, 25.0)
    cell_mult = 1.0 + ridge_weight / (1.0 + (edt / scale) ** 2)

    cost = np.full((nx, ny), np.inf)
    parent = np.full((nx, ny, 2), -1, dtype=np.int32)
    closed = np.zeros((nx, ny), dtype=bool)
    cost[s] = 0.0
    heap = [(_octile(*s, *g), 0.0, s)]
    expanded = 0

    while heap:
        _, c, (i, j) = heapq.heappop(heap)
        if closed[i, j]:
            continue
        closed[i, j] = True
        expanded += 1
        if (i, j) == g:
            break
        for di, dj, step in _NEIGHBORS:
            ni, nj = i + di, j + dj
            if not (0 <= ni < nx and 0 <= nj < ny) or occ[ni, nj] or closed[ni, nj]:
                continue
            if di and dj and (occ[i + di, j] or occ[i, j + dj]):
                continue
            nc = c + step * float(cell_mult[ni, nj])
            if nc < cost[ni, nj]:
                cost[ni, nj] = nc
                parent[ni, nj] = (i, j)
                heapq.heappush(heap, (nc + _octile(ni, nj, *g), nc, (ni, nj)))
    else:
        raise PlanningError("no collision-free Voronoi route exists between start and goal")

    cells = [g]
    while cells[-1] != s:
        pi, pj = parent[cells[-1]]
        cells.append((int(pi), int(pj)))
    cells.reverse()

    path = np.array([grid.to_world(i, j) for i, j in cells], dtype=float)
    path[0] = start
    path[-1] = goal
    length = float(np.sum(np.hypot(*np.diff(path, axis=0).T))) if len(path) > 1 else 0.0
    return PlanResult(path=path, length=length, expanded=expanded)


def _run_visibility(grid: GridMap, world: World, start, goal, params: PlannerParams,
                    ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    res = visibility_graph(world, start, goal, params.safety_margin)
    return PlanOutcome(res.path, res.expanded, (time.perf_counter() - t0) * 1e3)


def _run_voronoi(grid: GridMap, world: World, start, goal, params: PlannerParams,
                 ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    cache = ctx.cache if ctx is not None else None
    g_use = _coarse_grid(grid, world, start, goal, params.safety_margin, cache)
    res = voronoi_roadmap(g_use, world, start, goal, params.safety_margin, cache=cache)
    m = params.safety_margin
    route, _ = douglas_peucker(
        res.path, params.dp_epsilon,
        segment_ok=lambda a, b: world.segment_clear(a, b, m) and world.segment_inside(a, b, m))
    return PlanOutcome(np.asarray(route, dtype=float), res.expanded, (time.perf_counter() - t0) * 1e3)


def register_geom_planners() -> None:
    register_planner("Visibility Graph", _run_visibility, family="geometric",
                     description="Lazy tangent visibility graph around inflated obstacles (2D Euclidean optimum)")
    register_planner("Voronoi (GVD)", _run_voronoi, family="geometric",
                     description="Generalized Voronoi clearance-ridge roadmap maximizing obstacle margin")
