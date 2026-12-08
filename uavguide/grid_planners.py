"""Grid and any-angle path planners on the inflated occupancy grid.

Implements:
- Dijkstra (uniform-cost optimal 8-connected baseline)
- Weighted A* (bounded-suboptimal fast search)
- JPS — Jump Point Search (Harabor & Grastien, strict no-corner-cutting optimal 8-connected)
- Lazy Theta* (Nash et al., 2010 — deferred line-of-sight any-angle search)
- D* Lite (Koenig & Likhachev, 2002 — backward incremental search with per-navigator cache)
- Fast Marching Method (Eikonal |grad T| = 1/F clearance-weighted wave propagation)
"""

from __future__ import annotations

import heapq
import math
import time

import numpy as np

from .config import PlannerParams
from .plan_types import PlanContext, PlanOutcome, register_planner
from .planner import GridMap, PlanningError, PlanResult, SQRT2, _NEIGHBORS, _octile
from .shortcut import los_shortcut
from .simplify import douglas_peucker
from .theta_star import line_of_sight
from .world import World


def _check_endpoints(grid: GridMap, start, goal) -> tuple[tuple[int, int], tuple[int, int]]:
    s = grid.to_cell(*start)
    g = grid.to_cell(*goal)
    if not grid.is_free(*s):
        raise PlanningError(f"start {start} is inside an inflated obstacle or out of bounds")
    if not grid.is_free(*g):
        raise PlanningError(f"goal {goal} is inside an inflated obstacle or out of bounds")
    return s, g


def _cells_to_result(grid: GridMap, cells: list[tuple[int, int]], start, goal, expanded: int) -> PlanResult:
    path = np.array([grid.to_world(i, j) for i, j in cells], dtype=float)
    path[0] = start
    path[-1] = goal
    length = float(np.sum(np.hypot(*np.diff(path, axis=0).T))) if len(path) > 1 else 0.0
    return PlanResult(path=path, length=length, expanded=expanded)


def dijkstra(grid: GridMap, start, goal) -> PlanResult:
    """Uniform-cost 8-connected grid search (zero heuristic)."""
    s, g = _check_endpoints(grid, start, goal)
    occ = grid.occ
    cost = np.full((grid.nx, grid.ny), np.inf)
    parent = np.full((grid.nx, grid.ny, 2), -1, dtype=np.int32)
    closed = np.zeros((grid.nx, grid.ny), dtype=bool)
    cost[s] = 0.0
    heap = [(0.0, s)]
    expanded = 0
    while heap:
        c, (i, j) = heapq.heappop(heap)
        if closed[i, j]:
            continue
        closed[i, j] = True
        expanded += 1
        if (i, j) == g:
            break
        for di, dj, step in _NEIGHBORS:
            ni, nj = i + di, j + dj
            if not (0 <= ni < grid.nx and 0 <= nj < grid.ny) or occ[ni, nj] or closed[ni, nj]:
                continue
            if di and dj and (occ[i + di, j] or occ[i, j + dj]):
                continue
            nc = c + step
            if nc < cost[ni, nj]:
                cost[ni, nj] = nc
                parent[ni, nj] = (i, j)
                heapq.heappush(heap, (nc, (ni, nj)))
    else:
        raise PlanningError("no collision-free route exists between start and goal")

    cells = [g]
    while cells[-1] != s:
        pi, pj = parent[cells[-1]]
        cells.append((int(pi), int(pj)))
    cells.reverse()
    return _cells_to_result(grid, cells, start, goal, expanded)


def weighted_astar(grid: GridMap, start, goal, weight: float = 1.5) -> PlanResult:
    """Weighted A* with inflated octile heuristic (bounded suboptimal by `weight`)."""
    s, g = _check_endpoints(grid, start, goal)
    occ = grid.occ
    cost = np.full((grid.nx, grid.ny), np.inf)
    parent = np.full((grid.nx, grid.ny, 2), -1, dtype=np.int32)
    closed = np.zeros((grid.nx, grid.ny), dtype=bool)
    cost[s] = 0.0
    heap = [(weight * _octile(*s, *g), 0.0, s)]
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
            if not (0 <= ni < grid.nx and 0 <= nj < grid.ny) or occ[ni, nj] or closed[ni, nj]:
                continue
            if di and dj and (occ[i + di, j] or occ[i, j + dj]):
                continue
            nc = c + step
            if nc < cost[ni, nj]:
                cost[ni, nj] = nc
                parent[ni, nj] = (i, j)
                heapq.heappush(heap, (nc + weight * _octile(ni, nj, *g), nc, (ni, nj)))
    else:
        raise PlanningError("no collision-free route exists between start and goal")

    cells = [g]
    while cells[-1] != s:
        pi, pj = parent[cells[-1]]
        cells.append((int(pi), int(pj)))
    cells.reverse()
    return _cells_to_result(grid, cells, start, goal, expanded)


def jps(grid: GridMap, start, goal) -> PlanResult:
    """Jump Point Search (Harabor & Grastien) with strict no-corner-cutting."""
    s, g = _check_endpoints(grid, start, goal)
    occ = grid.occ
    nx, ny = grid.nx, grid.ny
    gi, gj = g

    def free(x: int, y: int) -> bool:
        return 0 <= x < nx and 0 <= y < ny and not occ[x, y]

    def can_step(x: int, y: int, dx: int, dy: int) -> bool:
        tx, ty = x + dx, y + dy
        if not free(tx, ty):
            return False
        if dx != 0 and dy != 0:
            return free(x + dx, y) and free(x, y + dy)
        return True

    def jump(x: int, y: int, dx: int, dy: int) -> tuple[int, int] | None:
        while True:
            if not can_step(x, y, dx, dy):
                return None
            x += dx
            y += dy
            if x == gi and y == gj:
                return (x, y)
            if dx != 0 and dy != 0:
                if jump(x, y, dx, 0) is not None or jump(x, y, 0, dy) is not None:
                    return (x, y)
            elif dx != 0:
                # No-corner-cutting forced neighbor: obstacle just behind & beside, free beside current cell
                if (not free(x - dx, y + 1) and free(x, y + 1)) or (not free(x - dx, y - 1) and free(x, y - 1)):
                    return (x, y)
            else:
                if (not free(x + 1, y - dy) and free(x + 1, y)) or (not free(x - 1, y - dy) and free(x - 1, y)):
                    return (x, y)

    def pruned_dirs(i: int, j: int, pi: int, pj: int) -> list[tuple[int, int]]:
        if pi < 0:
            return [(di, dj) for di, dj, _ in _NEIGHBORS]
        dx = 0 if i == pi else (1 if i > pi else -1)
        dy = 0 if j == pj else (1 if j > pj else -1)
        dirs: list[tuple[int, int]] = []
        if dx != 0 and dy != 0:
            if free(i + dx, j):
                dirs.append((dx, 0))
            if free(i, j + dy):
                dirs.append((0, dy))
            if free(i + dx, j) and free(i, j + dy):
                dirs.append((dx, dy))
        elif dx != 0:
            if free(i + dx, j):
                dirs.append((dx, 0))
            if free(i, j + 1):
                dirs.append((0, 1))
                if free(i + dx, j):
                    dirs.append((dx, 1))
            if free(i, j - 1):
                dirs.append((0, -1))
                if free(i + dx, j):
                    dirs.append((dx, -1))
        else:
            if free(i, j + dy):
                dirs.append((0, dy))
            if free(i + 1, j):
                dirs.append((1, 0))
                if free(i, j + dy):
                    dirs.append((1, dy))
            if free(i - 1, j):
                dirs.append((-1, 0))
                if free(i, j + dy):
                    dirs.append((-1, dy))
        return dirs

    cost = np.full((nx, ny), np.inf)
    parent = np.full((nx, ny, 2), -1, dtype=np.int32)
    closed = np.zeros((nx, ny), dtype=bool)
    cost[s] = 0.0
    heap = [(_octile(*s, gi, gj), 0.0, s)]
    expanded = 0

    while heap:
        _, c, (i, j) = heapq.heappop(heap)
        if closed[i, j]:
            continue
        closed[i, j] = True
        expanded += 1
        if (i, j) == g:
            break
        pi, pj = int(parent[i, j, 0]), int(parent[i, j, 1])
        for dx, dy in pruned_dirs(i, j, pi, pj):
            jp = jump(i, j, dx, dy)
            if jp is None or closed[jp]:
                continue
            ji, jj = jp
            nc = c + _octile(i, j, ji, jj)
            if nc < cost[ji, jj]:
                cost[ji, jj] = nc
                parent[ji, jj] = (i, j)
                heapq.heappush(heap, (nc + _octile(ji, jj, gi, gj), nc, jp))
    else:
        raise PlanningError("no collision-free route exists between start and goal")

    cells = [g]
    while cells[-1] != s:
        pi, pj = parent[cells[-1]]
        cells.append((int(pi), int(pj)))
    cells.reverse()
    return _cells_to_result(grid, cells, start, goal, expanded)


def lazy_theta_star(grid: GridMap, start, goal) -> PlanResult:
    """Lazy Theta* (Nash et al., 2010): defers line-of-sight checks until node expansion."""
    s, g = _check_endpoints(grid, start, goal)
    occ = grid.occ
    nx, ny = grid.nx, grid.ny
    gi, gj = g

    cost = np.full((nx, ny), np.inf)
    parent = np.full((nx, ny, 2), -1, dtype=np.int32)
    closed = np.zeros((nx, ny), dtype=bool)

    cost[s] = 0.0
    parent[s] = s
    heap = [(math.hypot(s[0] - gi, s[1] - gj), 0.0, s)]
    expanded = 0

    while heap:
        _, c, (i, j) = heapq.heappop(heap)
        if closed[i, j]:
            continue
        # Lazy LOS verification on pop
        pi, pj = int(parent[i, j, 0]), int(parent[i, j, 1])
        if (i, j) != s and not line_of_sight(occ, (pi, pj), (i, j)):
            best_c = math.inf
            best_p = (pi, pj)
            for di, dj, step in _NEIGHBORS:
                ni, nj = i + di, j + dj
                if not (0 <= ni < nx and 0 <= nj < ny) or not closed[ni, nj]:
                    continue
                if di and dj and (occ[i + di, j] or occ[i, j + dj]):
                    continue
                cand = cost[ni, nj] + step
                if cand < best_c:
                    best_c = cand
                    best_p = (ni, nj)
            cost[i, j] = best_c
            parent[i, j] = best_p
            pi, pj = best_p
            c = best_c

        closed[i, j] = True
        expanded += 1
        if (i, j) == g:
            break

        for di, dj, _ in _NEIGHBORS:
            ni, nj = i + di, j + dj
            if not (0 <= ni < nx and 0 <= nj < ny) or occ[ni, nj] or closed[ni, nj]:
                continue
            if di and dj and (occ[i + di, j] or occ[i, j + dj]):
                continue
            # Optimistic Path 2 via parent(i, j) without checking LOS yet
            nc = cost[pi, pj] + math.hypot(ni - pi, nj - pj)
            if nc < cost[ni, nj]:
                cost[ni, nj] = nc
                parent[ni, nj] = (pi, pj)
                heapq.heappush(heap, (nc + math.hypot(ni - gi, nj - gj), nc, (ni, nj)))
    else:
        raise PlanningError("no collision-free route exists between start and goal")

    cells = [g]
    while cells[-1] != s:
        qi, qj = parent[cells[-1]]
        cells.append((int(qi), int(qj)))
    cells.reverse()
    return _cells_to_result(grid, cells, start, goal, expanded)


def dstar_lite(grid: GridMap, start, goal, cache: dict | None = None) -> PlanResult:
    """D* Lite (Koenig & Likhachev, 2002): backward search from goal to start with state reuse.

    When `cache` is provided (e.g. from `Navigator._planner_cache`) and the goal cell and
    occupancy grid are unchanged, reuses the previously computed `g` values and only
    expands newly needed states — cutting replanning cost to near-zero.
    """
    s, g = _check_endpoints(grid, start, goal)
    occ = grid.occ
    nx, ny = grid.nx, grid.ny

    state = cache.get("dstar_lite") if cache is not None else None
    same_goal = state is not None and state["goal"] == g and state["shape"] == occ.shape and np.array_equal(state["occ"], occ)

    if same_goal:
        g_val = state["g"]
        rhs = state["rhs"]
        heap = state["heap"]
        km = state["km"] + _octile(*state["last_start"], *s)
    else:
        g_val = np.full((nx, ny), np.inf)
        rhs = np.full((nx, ny), np.inf)
        rhs[g] = 0.0
        km = 0.0
        heap = [((_octile(*s, *g), 0.0), g)]

    def calc_key(u: tuple[int, int]) -> tuple[float, float]:
        m = min(float(g_val[u]), float(rhs[u]))
        return (m + _octile(*s, *u) + km, m)

    def update_vertex(u: tuple[int, int]) -> None:
        ui, uj = u
        if u != g:
            best = math.inf
            for di, dj, step in _NEIGHBORS:
                ni, nj = ui + di, uj + dj
                if not (0 <= ni < nx and 0 <= nj < ny) or occ[ni, nj]:
                    continue
                if di and dj and (occ[ui + di, uj] or occ[ui, uj + dj]):
                    continue
                v = g_val[ni, nj] + step
                if v < best:
                    best = v
            rhs[u] = best
        if g_val[u] != rhs[u]:
            heapq.heappush(heap, (calc_key(u), u))

    expanded = 0
    while heap:
        top_k, u = heap[0]
        s_key = calc_key(s)
        if not (top_k < s_key or rhs[s] != g_val[s]):
            break
        heapq.heappop(heap)
        if g_val[u] == rhs[u]:
            continue
        k_new = calc_key(u)
        if top_k < k_new:
            heapq.heappush(heap, (k_new, u))
            continue
        expanded += 1
        ui, uj = u
        if g_val[u] > rhs[u]:
            g_val[u] = rhs[u]
            for di, dj, _ in _NEIGHBORS:
                ni, nj = ui + di, uj + dj
                if not (0 <= ni < nx and 0 <= nj < ny) or occ[ni, nj]:
                    continue
                if di and dj and (occ[ui + di, uj] or occ[ui, uj + dj]):
                    continue
                update_vertex((ni, nj))
        else:
            g_val[u] = math.inf
            update_vertex(u)
            for di, dj, _ in _NEIGHBORS:
                ni, nj = ui + di, uj + dj
                if not (0 <= ni < nx and 0 <= nj < ny) or occ[ni, nj]:
                    continue
                if di and dj and (occ[ui + di, uj] or occ[ui, uj + dj]):
                    continue
                update_vertex((ni, nj))

    if math.isinf(g_val[s]):
        raise PlanningError("no collision-free route exists between start and goal")

    if cache is not None:
        cache["dstar_lite"] = {
            "goal": g,
            "shape": occ.shape,
            "occ": occ.copy(),
            "g": g_val,
            "rhs": rhs,
            "heap": heap,
            "km": km,
            "last_start": s,
        }

    # Greedy descent from start to goal along g_val
    cells = [s]
    cur = s
    seen = {s}
    for _ in range(nx * ny):
        if cur == g:
            break
        ci, cj = cur
        best_n, best_v = None, math.inf
        for di, dj, step in _NEIGHBORS:
            ni, nj = ci + di, cj + dj
            if not (0 <= ni < nx and 0 <= nj < ny) or occ[ni, nj] or (ni, nj) in seen:
                continue
            if di and dj and (occ[ci + di, cj] or occ[ci, cj + dj]):
                continue
            v = step + g_val[ni, nj]
            if v < best_v:
                best_v = v
                best_n = (ni, nj)
        if best_n is None or math.isinf(best_v):
            raise PlanningError("D* Lite path extraction failed")
        seen.add(best_n)
        cells.append(best_n)
        cur = best_n
    return _cells_to_result(grid, cells, start, goal, expanded)


def edt_2d(occ: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance transform (in cells) from occupied cells, pure NumPy (O(N)).

    Uses the Felzenszwalb & Huttenlocher (2012) lower-envelope parabola algorithm.
    """
    nx, ny = occ.shape
    big = float(nx * nx + ny * ny + 1)
    f = np.where(occ, 0.0, big)

    def _dt_1d(arr: np.ndarray) -> np.ndarray:
        # Vectorized along axis 0 for all columns simultaneously is tricky with varying envelopes;
        # use clean 1D lower envelope per slice (fast for <= 300x300 grids).
        out = np.empty_like(arr)
        n = arr.shape[0]
        v = np.empty(n, dtype=np.int32)
        z = np.empty(n + 1, dtype=np.float64)
        for col in range(arr.shape[1]):
            fc = arr[:, col]
            k = 0
            v[0] = 0
            z[0] = -math.inf
            z[1] = math.inf
            for q in range(1, n):
                fq = fc[q]
                while True:
                    vk = v[k]
                    s = ((fq + q * q) - (fc[vk] + vk * vk)) / (2.0 * (q - vk))
                    if s <= z[k]:
                        k -= 1
                    else:
                        break
                k += 1
                v[k] = q
                z[k] = s
                z[k + 1] = math.inf
            k = 0
            for q in range(n):
                while z[k + 1] < q:
                    k += 1
                d = q - v[k]
                out[q, col] = d * d + fc[v[k]]
        return out

    d1 = _dt_1d(f)
    d2 = _dt_1d(d1.T).T
    return np.sqrt(np.maximum(d2, 0.0))


def fast_marching(grid: GridMap, world: World, start, goal, margin: float,
                  cache: dict | None = None) -> PlanResult:
    """Fast Marching Method (Eikonal solver) with clearance-weighted speed field F(x, y)."""
    s, g = _check_endpoints(grid, start, goal)
    occ = grid.occ
    nx, ny = grid.nx, grid.ny

    # Cache distance transform per occupancy map
    edt = None
    if cache is not None and "edt" in cache and cache["edt"][0] == occ.shape and np.array_equal(cache["edt"][1], occ):
        edt = cache["edt"][2]
    if edt is None:
        edt = edt_2d(occ) * grid.res
        if cache is not None:
            cache["edt"] = (occ.shape, occ.copy(), edt)

    # Smooth speed field: slower near obstacles, 1.0 in open space
    sat = max(3.0 * margin, 30.0)
    speed = np.clip(edt / sat, 0.12, 1.0)
    inv_speed = grid.res / speed

    T = np.full((nx, ny), np.inf)
    frozen = np.zeros((nx, ny), dtype=bool)
    T[g] = 0.0
    heap = [(0.0, g)]
    expanded = 0

    while heap:
        tv, (i, j) = heapq.heappop(heap)
        if frozen[i, j]:
            continue
        frozen[i, j] = True
        expanded += 1
        if (i, j) == s:
            break
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if not (0 <= ni < nx and 0 <= nj < ny) or occ[ni, nj] or frozen[ni, nj]:
                continue
            tx = min(T[ni - 1, nj] if ni > 0 else math.inf, T[ni + 1, nj] if ni + 1 < nx else math.inf)
            ty = min(T[ni, nj - 1] if nj > 0 else math.inf, T[ni, nj + 1] if nj + 1 < ny else math.inf)
            h_cost = float(inv_speed[ni, nj])
            # Upwind Eikonal quadratic update: (T - tx)^2 + (T - ty)^2 = h_cost^2
            if abs(tx - ty) >= h_cost:
                cand = min(tx, ty) + h_cost
            else:
                cand = 0.5 * (tx + ty + math.sqrt(max(2.0 * h_cost * h_cost - (tx - ty) ** 2, 0.0)))
            if cand < T[ni, nj]:
                T[ni, nj] = cand
                heapq.heappush(heap, (cand, (ni, nj)))

    if math.isinf(T[s]):
        raise PlanningError("no collision-free route exists between start and goal")

    # Follow steepest descent along T from start to goal
    cells = [s]
    cur = s
    seen = {s}
    for _ in range(nx * ny):
        if cur == g:
            break
        ci, cj = cur
        best_n, best_t = None, T[cur]
        for di, dj, _ in _NEIGHBORS:
            ni, nj = ci + di, cj + dj
            if not (0 <= ni < nx and 0 <= nj < ny) or occ[ni, nj] or (ni, nj) in seen:
                continue
            if di and dj and (occ[ci + di, cj] or occ[ci, cj + dj]):
                continue
            if T[ni, nj] < best_t:
                best_t = T[ni, nj]
                best_n = (ni, nj)
        if best_n is None:
            break
        seen.add(best_n)
        cells.append(best_n)
        cur = best_n
    if cells[-1] != g:
        cells.append(g)
    return _cells_to_result(grid, cells, start, goal, expanded)


def _wrap_grid(fn, simplify: bool | str = False):
    def run(grid: GridMap, world: World, start, goal, params: PlannerParams,
            ctx: PlanContext | None = None) -> PlanOutcome:
        t0 = time.perf_counter()
        res = fn(grid, start, goal)
        route = res.path
        if simplify == "los":
            m = params.safety_margin
            route, _ = los_shortcut(
                route, segment_ok=lambda a, b: world.segment_clear(a, b, m) and world.segment_inside(a, b, m))
        elif simplify:
            route, _ = douglas_peucker(
                route, params.dp_epsilon,
                segment_ok=lambda a, b: world.segment_clear(a, b, params.dp_clearance) and world.segment_inside(a, b))
        return PlanOutcome(np.asarray(route, dtype=float), res.expanded, (time.perf_counter() - t0) * 1e3)
    return run


def _coarse_grid(grid: GridMap, world: World, start, goal, margin: float,
                 cache: dict | None, target_res: float = 5.0) -> GridMap:
    """Use a cached 5 m grid on very fine (>=300x300) maps for O(N) wave/Dijkstra methods."""
    if grid.res >= target_res - 1e-6 or grid.nx * grid.ny <= 25_000:
        return grid
    key = (world.bounds, len(world.obstacles), round(margin, 2), target_res)
    cg = cache.get("coarse_grid") if cache is not None else None
    if cg is None or cg[0] != key:
        cg_map = GridMap(world, target_res, margin)
        if cache is not None:
            cache["coarse_grid"] = (key, cg_map)
    else:
        cg_map = cg[1]
    if cg_map.is_free(*cg_map.to_cell(*start)) and cg_map.is_free(*cg_map.to_cell(*goal)):
        return cg_map
    return grid


def _run_dijkstra(grid: GridMap, world: World, start, goal, params: PlannerParams,
                  ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    cache = ctx.cache if ctx is not None else None
    g_use = _coarse_grid(grid, world, start, goal, params.safety_margin, cache)
    res = dijkstra(g_use, start, goal)
    route, _ = douglas_peucker(
        res.path, params.dp_epsilon,
        segment_ok=lambda a, b: world.segment_clear(a, b, params.dp_clearance) and world.segment_inside(a, b))
    return PlanOutcome(np.asarray(route, dtype=float), res.expanded, (time.perf_counter() - t0) * 1e3)


def _run_dstar(grid: GridMap, world: World, start, goal, params: PlannerParams,
               ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    cache = ctx.cache if ctx is not None else None
    g_use = _coarse_grid(grid, world, start, goal, params.safety_margin, cache)
    res = dstar_lite(g_use, start, goal, cache=cache)
    m = params.safety_margin
    route, _ = los_shortcut(
        res.path, segment_ok=lambda a, b: world.segment_clear(a, b, m) and world.segment_inside(a, b, m))
    return PlanOutcome(np.asarray(route, dtype=float), res.expanded, (time.perf_counter() - t0) * 1e3)


def _run_fmm(grid: GridMap, world: World, start, goal, params: PlannerParams,
             ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    cache = ctx.cache if ctx is not None else None
    g_use = _coarse_grid(grid, world, start, goal, params.safety_margin, cache)
    res = fast_marching(g_use, world, start, goal, params.safety_margin, cache=cache)
    route, _ = douglas_peucker(
        res.path, params.dp_epsilon,
        segment_ok=lambda a, b: world.segment_clear(a, b, params.safety_margin) and world.segment_inside(a, b, params.safety_margin))
    return PlanOutcome(np.asarray(route, dtype=float), res.expanded, (time.perf_counter() - t0) * 1e3)


def _run_lazy_theta(grid: GridMap, world: World, start, goal, params: PlannerParams,
                    ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    cache = ctx.cache if ctx is not None else None
    g_use = _coarse_grid(grid, world, start, goal, params.safety_margin, cache, target_res=4.0)
    res = lazy_theta_star(g_use, start, goal)
    route, _ = douglas_peucker(
        res.path, params.dp_epsilon,
        segment_ok=lambda a, b: world.segment_clear(a, b, params.dp_clearance) and world.segment_inside(a, b))
    return PlanOutcome(np.asarray(route, dtype=float), res.expanded, (time.perf_counter() - t0) * 1e3)


def register_grid_planners() -> None:
    register_planner("Dijkstra", _run_dijkstra, family="grid",
                     description="Uniform-cost Dijkstra + collision-aware DP")
    register_planner("Weighted A*", _wrap_grid(lambda g, s, t: weighted_astar(g, s, t, 1.5), "los"), family="grid",
                     description="Weighted A* (w=1.5) + LOS string pulling")
    register_planner("JPS", _wrap_grid(jps, "los"), family="grid",
                     description="Jump Point Search (no-corner-cutting optimal) + LOS")
    register_planner("Lazy Theta*", _run_lazy_theta, family="grid",
                     description="Lazy Theta* any-angle search + collision-aware DP")
    register_planner("D* Lite", _run_dstar, family="grid",
                     description="Incremental backward D* Lite with map/goal cache + LOS")
    register_planner("Fast Marching", _run_fmm, family="grid",
                     description="Eikonal Fast Marching with clearance-weighted speed field")
