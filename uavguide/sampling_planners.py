"""Sampling-based path planners (all deterministic via seeded RNG).

Implements:
- RRT (rapidly-exploring random tree)
- RRT-Connect (bidirectional greedy tree connection)
- RRT* (asymptotically optimal tree with neighbor rewiring)
- Informed RRT* (ellipsoidal informed sampling after initial solution)
- BIT* (Batch Informed Trees — best-first batch graph search)
- PRM* (Probabilistic Roadmap cached per static map for sub-ms replanning)
"""

from __future__ import annotations

import heapq
import math
import time

import numpy as np

from .config import PlannerParams
from .dubins import _FastClearance, _astar_los_fallback
from .plan_types import PlanContext, PlanOutcome, register_planner
from .planner import GridMap, PlanResult
from .shortcut import los_shortcut
from .world import World


def _path_len(pts: list[tuple[float, float]]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


def _steer(ax: float, ay: float, bx: float, by: float, step: float) -> tuple[float, float]:
    dx, dy = bx - ax, by - ay
    d = math.hypot(dx, dy)
    if d <= step:
        return bx, by
    s = step / d
    return ax + dx * s, ay + dy * s


def _sample_ellipse(rng: np.random.Generator, sx: float, sy: float, gx: float, gy: float,
                    c_best: float) -> tuple[float, float]:
    c_min = math.hypot(gx - sx, gy - sy)
    a = 0.5 * c_best
    b = 0.5 * math.sqrt(max(c_best * c_best - c_min * c_min, 1.0))
    r = math.sqrt(float(rng.random()))
    th = 2.0 * math.pi * float(rng.random())
    ex, ey = a * r * math.cos(th), b * r * math.sin(th)
    ang = math.atan2(gy - sy, gx - sx)
    ca, sa = math.cos(ang), math.sin(ang)
    return 0.5 * (sx + gx) + ex * ca - ey * sa, 0.5 * (sy + gy) + ex * sa + ey * ca


def rrt(
    world: World,
    start: tuple[float, float],
    goal: tuple[float, float],
    margin: float,
    step: float = 40.0,
    n_samples: int = 400,
    goal_bias: float = 0.15,
    seed: int = 20261120,
) -> PlanResult | None:
    """Single-tree Rapidly-Exploring Random Tree."""
    fc = _FastClearance(world)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    if fc.seg_ok(sx, sy, gx, gy, margin):
        return PlanResult(np.array([(sx, sy), (gx, gy)], dtype=float), math.hypot(gx - sx, gy - sy), 1)

    x0, y0, x1, y1 = world.bounds
    rng = np.random.default_rng(seed)
    nodes: list[tuple[float, float]] = [(sx, sy)]
    parent: list[int] = [-1]

    for _ in range(n_samples):
        if float(rng.random()) < goal_bias:
            rx, ry = gx, gy
        else:
            rx = float(rng.uniform(x0 + margin, x1 - margin))
            ry = float(rng.uniform(y0 + margin, y1 - margin))
        near = min(range(len(nodes)), key=lambda i: (nodes[i][0] - rx) ** 2 + (nodes[i][1] - ry) ** 2)
        nx, ny = _steer(nodes[near][0], nodes[near][1], rx, ry, step)
        if not fc.seg_ok(nodes[near][0], nodes[near][1], nx, ny, margin):
            continue
        idx = len(nodes)
        nodes.append((nx, ny))
        parent.append(near)
        if math.hypot(gx - nx, gy - ny) <= step * 1.5 and fc.seg_ok(nx, ny, gx, gy, margin):
            chain = [(gx, gy)]
            cur = idx
            while cur >= 0:
                chain.append(nodes[cur])
                cur = parent[cur]
            chain.reverse()
            return PlanResult(np.array(chain, dtype=float), _path_len(chain), len(nodes))
    return None


def rrt_connect(
    world: World,
    start: tuple[float, float],
    goal: tuple[float, float],
    margin: float,
    step: float = 40.0,
    n_samples: int = 300,
    seed: int = 20261120,
) -> PlanResult | None:
    """Bidirectional RRT-Connect (Kuffner & LaValle, 2000)."""
    fc = _FastClearance(world)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    if fc.seg_ok(sx, sy, gx, gy, margin):
        return PlanResult(np.array([(sx, sy), (gx, gy)], dtype=float), math.hypot(gx - sx, gy - sy), 1)

    x0, y0, x1, y1 = world.bounds
    rng = np.random.default_rng(seed)
    ta_pts, ta_par = [(sx, sy)], [-1]
    tb_pts, tb_par = [(gx, gy)], [-1]
    swapped = False

    for _ in range(n_samples):
        rx = float(rng.uniform(x0 + margin, x1 - margin))
        ry = float(rng.uniform(y0 + margin, y1 - margin))
        near_a = min(range(len(ta_pts)), key=lambda i: (ta_pts[i][0] - rx) ** 2 + (ta_pts[i][1] - ry) ** 2)
        ax, ay = _steer(ta_pts[near_a][0], ta_pts[near_a][1], rx, ry, step)
        if fc.seg_ok(ta_pts[near_a][0], ta_pts[near_a][1], ax, ay, margin):
            ia = len(ta_pts)
            ta_pts.append((ax, ay))
            ta_par.append(near_a)
            # Greedy extend tree B toward (ax, ay)
            near_b = min(range(len(tb_pts)), key=lambda i: (tb_pts[i][0] - ax) ** 2 + (tb_pts[i][1] - ay) ** 2)
            cur_b = near_b
            while True:
                bx, by = tb_pts[cur_b]
                if math.hypot(ax - bx, ay - by) <= step and fc.seg_ok(bx, by, ax, ay, margin):
                    # Connected!
                    ca = []
                    j = ia
                    while j >= 0:
                        ca.append(ta_pts[j])
                        j = ta_par[j]
                    ca.reverse()
                    cb = []
                    j = cur_b
                    while j >= 0:
                        cb.append(tb_pts[j])
                        j = tb_par[j]
                    chain = (ca + cb) if not swapped else list(reversed(ca + cb))
                    return PlanResult(np.array(chain, dtype=float), _path_len(chain), len(ta_pts) + len(tb_pts))
                nx, ny = _steer(bx, by, ax, ay, step)
                if not fc.seg_ok(bx, by, nx, ny, margin):
                    break
                nb_idx = len(tb_pts)
                tb_pts.append((nx, ny))
                tb_par.append(cur_b)
                cur_b = nb_idx
        ta_pts, tb_pts = tb_pts, ta_pts
        ta_par, tb_par = tb_par, ta_par
        swapped = not swapped
    return None


def _rrt_star_core(
    world: World,
    start: tuple[float, float],
    goal: tuple[float, float],
    margin: float,
    informed: bool,
    step: float = 45.0,
    radius: float = 85.0,
    n_samples: int = 300,
    seed: int = 20261120,
) -> PlanResult | None:
    fc = _FastClearance(world)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    if fc.seg_ok(sx, sy, gx, gy, margin):
        return PlanResult(np.array([(sx, sy), (gx, gy)], dtype=float), math.hypot(gx - sx, gy - sy), 1)

    x0, y0, x1, y1 = world.bounds
    rng = np.random.default_rng(seed)
    nodes: list[tuple[float, float]] = [(sx, sy)]
    parent: list[int] = [-1]
    cost: list[float] = [0.0]
    kids: list[list[int]] = [[]]
    best_goal_par = -1
    best_cost = math.inf

    def prop(idx: int, delta: float) -> None:
        stack = [idx]
        while stack:
            u = stack.pop()
            cost[u] += delta
            stack.extend(kids[u])

    r2 = radius * radius
    for _ in range(n_samples):
        u = float(rng.random())
        if u < 0.12:
            rx, ry = gx, gy
        elif informed and best_cost < math.inf:
            rx, ry = _sample_ellipse(rng, sx, sy, gx, gy, best_cost)
            if not (x0 + margin <= rx <= x1 - margin and y0 + margin <= ry <= y1 - margin):
                continue
        else:
            rx = float(rng.uniform(x0 + margin, x1 - margin))
            ry = float(rng.uniform(y0 + margin, y1 - margin))

        near = min(range(len(nodes)), key=lambda i: (nodes[i][0] - rx) ** 2 + (nodes[i][1] - ry) ** 2)
        nx, ny = _steer(nodes[near][0], nodes[near][1], rx, ry, step)
        if fc.clearance(nx, ny) < margin:
            continue
        if not fc.seg_ok(nodes[near][0], nodes[near][1], nx, ny, margin):
            continue

        # Choose lowest-cost parent within radius
        best_p = near
        best_c = cost[near] + math.hypot(nx - nodes[near][0], ny - nodes[near][1])
        neighbors = []
        for i, (px, py) in enumerate(nodes):
            d2 = (px - nx) ** 2 + (py - ny) ** 2
            if d2 <= r2:
                d = math.sqrt(d2)
                neighbors.append((i, d))
                if cost[i] + d < best_c and fc.seg_ok(px, py, nx, ny, margin):
                    best_c = cost[i] + d
                    best_p = i

        idx = len(nodes)
        nodes.append((nx, ny))
        parent.append(best_p)
        cost.append(best_c)
        kids.append([])
        kids[best_p].append(idx)

        # Rewire neighbors
        for i, d in neighbors:
            if i == best_p or i == 0:
                continue
            if best_c + d < cost[i] - 1e-6 and fc.seg_ok(nx, ny, nodes[i][0], nodes[i][1], margin):
                old_p = parent[i]
                if i in kids[old_p]:
                    kids[old_p].remove(i)
                delta = (best_c + d) - cost[i]
                parent[i] = idx
                kids[idx].append(i)
                prop(i, delta)

        dg = math.hypot(gx - nx, gy - ny)
        if dg <= radius * 1.5 and best_c + dg < best_cost and fc.seg_ok(nx, ny, gx, gy, margin):
            best_cost = best_c + dg
            best_goal_par = idx

    if best_goal_par < 0:
        return None
    chain = [(gx, gy)]
    cur = best_goal_par
    while cur >= 0:
        chain.append(nodes[cur])
        cur = parent[cur]
    chain.reverse()
    return PlanResult(np.array(chain, dtype=float), _path_len(chain), len(nodes))


def rrt_star(world: World, start, goal, margin: float, n_samples: int = 300, seed: int = 20261120) -> PlanResult | None:
    return _rrt_star_core(world, start, goal, margin, informed=False, n_samples=n_samples, seed=seed)


def informed_rrt_star(world: World, start, goal, margin: float, n_samples: int = 300,
                      seed: int = 20261120) -> PlanResult | None:
    return _rrt_star_core(world, start, goal, margin, informed=True, n_samples=n_samples, seed=seed)


def bit_star(
    world: World,
    start: tuple[float, float],
    goal: tuple[float, float],
    margin: float,
    batch_size: int = 65,
    n_batches: int = 4,
    radius: float = 120.0,
    seed: int = 20261120,
) -> PlanResult | None:
    """Batch Informed Trees (BIT*, Gammell et al., 2015) — best-first informed batch search."""
    fc = _FastClearance(world)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    if fc.seg_ok(sx, sy, gx, gy, margin):
        return PlanResult(np.array([(sx, sy), (gx, gy)], dtype=float), math.hypot(gx - sx, gy - sy), 1)

    x0, y0, x1, y1 = world.bounds
    rng = np.random.default_rng(seed)

    # Vertices: 0 = start, 1 = goal, 2.. = sampled free states
    verts: list[tuple[float, float]] = [(sx, sy), (gx, gy)]
    g_val: list[float] = [0.0, math.inf]
    parent: list[int] = [-1, -1]
    expanded = 0

    for _ in range(n_batches):
        c_best = g_val[1]
        # Add an informed batch of collision-free states
        added = 0
        tries = 0
        while added < batch_size and tries < batch_size * 4:
            tries += 1
            if c_best < math.inf:
                rx, ry = _sample_ellipse(rng, sx, sy, gx, gy, c_best)
                if not (x0 + margin <= rx <= x1 - margin and y0 + margin <= ry <= y1 - margin):
                    continue
            else:
                rx = float(rng.uniform(x0 + margin, x1 - margin))
                ry = float(rng.uniform(y0 + margin, y1 - margin))
            if fc.clearance(rx, ry) < margin:
                continue
            verts.append((rx, ry))
            g_val.append(math.inf)
            parent.append(-1)
            added += 1

        # Best-first graph search over current vertex set pruned by c_best
        n = len(verts)
        closed = [False] * n
        heap = [(math.hypot(gx - sx, gy - sy), 0.0, 0)]
        r_batch = radius if c_best == math.inf else min(radius, 0.45 * c_best)
        r2 = r_batch * r_batch

        while heap:
            f, c, u = heapq.heappop(heap)
            if f >= g_val[1] - 1e-9:
                break
            if closed[u]:
                continue
            closed[u] = True
            expanded += 1
            ux, uy = verts[u]
            for v in range(1, n):
                if closed[v]:
                    continue
                vx, vy = verts[v]
                d2 = (vx - ux) ** 2 + (vy - uy) ** 2
                if v != 1 and d2 > r2:
                    continue
                d = math.sqrt(d2)
                h_v = math.hypot(gx - vx, gy - vy)
                nc = c + d
                if nc + h_v >= g_val[1] - 1e-9 or nc >= g_val[v] - 1e-9:
                    continue
                if not fc.seg_ok(ux, uy, vx, vy, margin):
                    continue
                g_val[v] = nc
                parent[v] = u
                heapq.heappush(heap, (nc + h_v, nc, v))

    if math.isinf(g_val[1]):
        return None
    chain = []
    cur = 1
    while cur >= 0:
        chain.append(verts[cur])
        cur = parent[cur]
    chain.reverse()
    return PlanResult(np.array(chain, dtype=float), _path_len(chain), expanded)


def prm_star(
    world: World,
    start: tuple[float, float],
    goal: tuple[float, float],
    margin: float,
    n_nodes: int = 120,
    k_near: int = 10,
    seed: int = 20261120,
    cache: dict | None = None,
) -> PlanResult | None:
    """Probabilistic Roadmap (PRM*) cached per static obstacle map for fast multi-query replanning."""
    fc = _FastClearance(world)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    if fc.seg_ok(sx, sy, gx, gy, margin):
        return PlanResult(np.array([(sx, sy), (gx, gy)], dtype=float), math.hypot(gx - sx, gy - sy), 1)

    map_key = (world.bounds, tuple((o.x, o.y, o.r) for o in world.obstacles), round(margin, 3), n_nodes, seed)
    rm = cache.get("prm_star") if cache is not None else None
    if rm is None or rm["key"] != map_key:
        x0, y0, x1, y1 = world.bounds
        rng = np.random.default_rng(seed)
        pts: list[tuple[float, float]] = []
        tries = 0
        while len(pts) < n_nodes and tries < n_nodes * 6:
            tries += 1
            rx = float(rng.uniform(x0 + margin, x1 - margin))
            ry = float(rng.uniform(y0 + margin, y1 - margin))
            if fc.clearance(rx, ry) >= margin:
                pts.append((rx, ry))
        adj: list[list[tuple[int, float]]] = [[] for _ in range(len(pts))]
        for i, (px, py) in enumerate(pts):
            dists = sorted(
                ((math.hypot(pts[j][0] - px, pts[j][1] - py), j) for j in range(len(pts)) if j != i),
                key=lambda x: x[0],
            )
            for d, j in dists[:k_near]:
                if j > i and fc.seg_ok(px, py, pts[j][0], pts[j][1], margin):
                    adj[i].append((j, d))
                    adj[j].append((i, d))
        rm = {"key": map_key, "pts": pts, "adj": adj}
        if cache is not None:
            cache["prm_star"] = rm

    pts = rm["pts"]
    adj = rm["adj"]
    n = len(pts)
    s_idx, g_idx = n, n + 1

    # Connect start and goal to nearest visible roadmap nodes
    def connect(qx: float, qy: float) -> list[tuple[int, float]]:
        dists = sorted(((math.hypot(pts[i][0] - qx, pts[i][1] - qy), i) for i in range(n)), key=lambda x: x[0])
        out = []
        for d, i in dists[: k_near + 4]:
            if fc.seg_ok(qx, qy, pts[i][0], pts[i][1], margin):
                out.append((i, d))
                if len(out) >= k_near:
                    break
        return out

    s_edges = connect(sx, sy)
    g_edges = connect(gx, gy)
    if not s_edges or not g_edges:
        return None
    g_map = {i: d for i, d in g_edges}

    cost = [math.inf] * (n + 2)
    parent = [-1] * (n + 2)
    closed = [False] * (n + 2)
    cost[s_idx] = 0.0
    heap = [(math.hypot(gx - sx, gy - sy), 0.0, s_idx)]
    expanded = 0

    while heap:
        _, c, u = heapq.heappop(heap)
        if closed[u]:
            continue
        closed[u] = True
        expanded += 1
        if u == g_idx:
            break
        if u == s_idx:
            nbrs = s_edges
        else:
            nbrs = adj[u]
            if u in g_map:
                nbrs = list(nbrs) + [(g_idx, g_map[u])]
        for v, d in nbrs:
            if closed[v]:
                continue
            nc = c + d
            if nc < cost[v]:
                cost[v] = nc
                parent[v] = u
                vx, vy = (gx, gy) if v == g_idx else pts[v]
                heapq.heappush(heap, (nc + math.hypot(gx - vx, gy - vy), nc, v))
    else:
        return None

    chain = []
    cur = g_idx
    while cur >= 0:
        if cur == g_idx:
            chain.append((gx, gy))
        elif cur == s_idx:
            chain.append((sx, sy))
        else:
            chain.append(pts[cur])
        cur = parent[cur]
    chain.reverse()
    return PlanResult(np.array(chain, dtype=float), _path_len(chain), expanded)


def _wrap_sampling(fn, use_cache: bool = False):
    def run(grid: GridMap, world: World, start, goal, params: PlannerParams,
            ctx: PlanContext | None = None) -> PlanOutcome:
        t0 = time.perf_counter()
        seed = ctx.seed if ctx is not None else 20261120
        m = params.safety_margin
        if use_cache:
            res = fn(world, start, goal, m, seed=seed, cache=ctx.cache if ctx is not None else None)
        else:
            res = fn(world, start, goal, m, seed=seed)
        if res is None:
            res = _astar_los_fallback(grid, world, start, goal, params)
            route = res.path
        else:
            route, _ = los_shortcut(
                res.path,
                segment_ok=lambda a, b: world.segment_clear(a, b, m) and world.segment_inside(a, b, m),
            )
        return PlanOutcome(np.asarray(route, dtype=float), res.expanded, (time.perf_counter() - t0) * 1e3)
    return run


def register_sampling_planners() -> None:
    register_planner("RRT", _wrap_sampling(rrt), family="sampling",
                     description="Seeded single-tree RRT + LOS shortcutting")
    register_planner("RRT-Connect", _wrap_sampling(rrt_connect), family="sampling",
                     description="Bidirectional RRT-Connect + LOS shortcutting")
    register_planner("RRT*", _wrap_sampling(rrt_star), family="sampling",
                     description="Asymptotically optimal RRT* with rewiring + LOS")
    register_planner("Informed RRT*", _wrap_sampling(informed_rrt_star), family="sampling",
                     description="Informed RRT* ellipsoidal sampling + LOS")
    register_planner("BIT*", _wrap_sampling(bit_star), family="sampling",
                     description="Batch Informed Trees (best-first batch search) + LOS")
    register_planner("PRM*", _wrap_sampling(prm_star, use_cache=True), family="sampling",
                     description="Cached Probabilistic Roadmap (PRM*) + LOS")
