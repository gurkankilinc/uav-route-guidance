"""Metaheuristic path planners (deterministic via seeded RNG, vectorized NumPy fitness).

Implements:
- PSO (Particle Swarm Optimization over perpendicular-offset spline waypoints)
- GA  (Genetic Algorithm with tournament selection, BLX-alpha crossover, elitism)
- ACO (Ant Colony Optimization on a compact collision-free waypoint roadmap)

Included for honest empirical comparison of compute cost vs solution quality against
deterministic grid, geometric, sampling-based, and kinodynamic planners.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .config import PlannerParams
from .dubins import _FastClearance, _astar_los_fallback
from .plan_types import PlanContext, PlanOutcome, register_planner
from .planner import GridMap, PlanResult
from .shortcut import los_shortcut
from .world import World


def _build_station_basis(start, goal):
    s = np.asarray(start, dtype=float)
    g = np.asarray(goal, dtype=float)
    diff = g - s
    L = max(float(np.hypot(*diff)), 1e-6)
    u = diff / L
    nrm = np.array([-u[1], u[0]])
    return s, g, L, u, nrm


def _eval_offset_population(
    offsets: np.ndarray,
    s: np.ndarray,
    g: np.ndarray,
    u: np.ndarray,
    nrm: np.ndarray,
    L: float,
    obs_c: np.ndarray,
    obs_r: np.ndarray,
    bounds: tuple[float, float, float, float],
    margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized fitness evaluation for (P, M) perpendicular waypoint offsets.

    Returns (fitness (P,), waypoints (P, M+2, 2)).
    """
    P, M = offsets.shape
    fracs = np.linspace(0.0, 1.0, M + 2)[1:-1]          # (M,)
    base = s[None, :] + (fracs[:, None] * L) * u[None, :]  # (M, 2)
    mid = base[None, :, :] + offsets[:, :, None] * nrm[None, None, :]  # (P, M, 2)
    pts = np.empty((P, M + 2, 2), dtype=float)
    pts[:, 0, :] = s
    pts[:, 1:-1, :] = mid
    pts[:, -1, :] = g

    seg = np.diff(pts, axis=1)                          # (P, M+1, 2)
    seg_len = np.hypot(seg[:, :, 0], seg[:, :, 1])      # (P, M+1)
    cost = seg_len.sum(axis=1)                          # (P,)

    # Mild turn-angle smoothness penalty
    if M >= 1:
        v1 = seg[:, :-1, :]
        v2 = seg[:, 1:, :]
        l1 = np.maximum(seg_len[:, :-1], 1e-6)
        l2 = np.maximum(seg_len[:, 1:], 1e-6)
        cos_t = np.clip((v1[:, :, 0] * v2[:, :, 0] + v1[:, :, 1] * v2[:, :, 1]) / (l1 * l2), -1.0, 1.0)
        cost = cost + 25.0 * (1.0 - cos_t).sum(axis=1)

    # Sample 12 points per segment so fitness matches analytic segment clearance tightly
    ts = np.linspace(0.0, 1.0, 13)[1:]
    samples = pts[:, :-1, None, :] + seg[:, :, None, :] * ts[None, None, :, None]
    samples = samples.reshape(P, -1, 2)

    if len(obs_r):
        dx = samples[:, :, None, 0] - obs_c[None, None, :, 0]
        dy = samples[:, :, None, 1] - obs_c[None, None, :, 1]
        clr = np.hypot(dx, dy) - (obs_r[None, None, :] + margin + 1.0)
        viol = np.maximum(0.0, -clr)
        cost = cost + 120.0 * viol.sum(axis=(1, 2)) + 2000.0 * (clr < 0.0).any(axis=(1, 2))

    x0, y0, x1, y1 = bounds
    bc = np.minimum(
        np.minimum(samples[:, :, 0] - (x0 + margin), (x1 - margin) - samples[:, :, 0]),
        np.minimum(samples[:, :, 1] - (y0 + margin), (y1 - margin) - samples[:, :, 1]),
    )
    viol_b = np.maximum(0.0, -bc)
    cost = cost + 120.0 * viol_b.sum(axis=1) + 2000.0 * (bc < 0.0).any(axis=1)
    return cost, pts


def pso_planner(
    world: World,
    start: tuple[float, float],
    goal: tuple[float, float],
    margin: float,
    n_particles: int = 28,
    n_iters: int = 35,
    n_waypoints: int = 4,
    seed: int = 20261120,
) -> PlanResult | None:
    """Particle Swarm Optimization over perpendicular waypoint offsets."""
    fc = _FastClearance(world)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    if fc.seg_ok(sx, sy, gx, gy, margin):
        return PlanResult(np.array([(sx, sy), (gx, gy)], dtype=float), math.hypot(gx - sx, gy - sy), 1)

    s, g, L, u, nrm = _build_station_basis(start, goal)
    obs_c = np.array([(o.x, o.y) for o in world.obstacles], dtype=float).reshape(-1, 2)
    obs_r = np.array([o.r for o in world.obstacles], dtype=float)
    span = max(0.55 * L, 150.0)
    rng = np.random.default_rng(seed)

    pos = rng.uniform(-span, span, size=(n_particles, n_waypoints))
    pos[0] = 0.0
    if n_particles >= 3:
        pos[1] = 0.4 * span
        pos[2] = -0.4 * span
    vel = rng.uniform(-0.2 * span, 0.2 * span, size=(n_particles, n_waypoints))

    fit, pts = _eval_offset_population(pos, s, g, u, nrm, L, obs_c, obs_r, world.bounds, margin)
    pbest_pos = pos.copy()
    pbest_fit = fit.copy()
    g_idx = int(np.argmin(fit))
    gbest_pos = pos[g_idx].copy()
    gbest_fit = float(fit[g_idx])
    gbest_pts = pts[g_idx].copy()

    for it in range(n_iters):
        w = 0.75 - 0.35 * (it / max(n_iters - 1, 1))
        r1 = rng.random(pos.shape)
        r2 = rng.random(pos.shape)
        vel = w * vel + 1.5 * r1 * (pbest_pos - pos) + 1.5 * r2 * (gbest_pos[None, :] - pos)
        vel = np.clip(vel, -0.35 * span, 0.35 * span)
        pos = np.clip(pos + vel, -span, span)
        fit, pts = _eval_offset_population(pos, s, g, u, nrm, L, obs_c, obs_r, world.bounds, margin)
        imp = fit < pbest_fit
        pbest_pos[imp] = pos[imp]
        pbest_fit[imp] = fit[imp]
        bi = int(np.argmin(fit))
        if fit[bi] < gbest_fit:
            gbest_fit = float(fit[bi])
            gbest_pos = pos[bi].copy()
            gbest_pts = pts[bi].copy()

    # Verify strict collision-free route
    if all(fc.seg_ok(a[0], a[1], b[0], b[1], margin) for a, b in zip(gbest_pts[:-1], gbest_pts[1:])):
        length = float(np.sum(np.hypot(*np.diff(gbest_pts, axis=0).T)))
        return PlanResult(gbest_pts, length, n_particles * n_iters)
    return None


def ga_planner(
    world: World,
    start: tuple[float, float],
    goal: tuple[float, float],
    margin: float,
    pop_size: int = 28,
    n_gens: int = 35,
    n_waypoints: int = 4,
    seed: int = 20261120,
) -> PlanResult | None:
    """Genetic Algorithm (elitism, tournament selection, BLX-alpha crossover, Gaussian mutation)."""
    fc = _FastClearance(world)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    if fc.seg_ok(sx, sy, gx, gy, margin):
        return PlanResult(np.array([(sx, sy), (gx, gy)], dtype=float), math.hypot(gx - sx, gy - sy), 1)

    s, g, L, u, nrm = _build_station_basis(start, goal)
    obs_c = np.array([(o.x, o.y) for o in world.obstacles], dtype=float).reshape(-1, 2)
    obs_r = np.array([o.r for o in world.obstacles], dtype=float)
    span = max(0.55 * L, 150.0)
    rng = np.random.default_rng(seed)

    pop = rng.uniform(-span, span, size=(pop_size, n_waypoints))
    pop[0] = 0.0
    if pop_size >= 3:
        pop[1] = 0.4 * span
        pop[2] = -0.4 * span
    elite_k = 4

    best_pts = None
    best_fit = math.inf
    for gen in range(n_gens):
        fit, pts = _eval_offset_population(pop, s, g, u, nrm, L, obs_c, obs_r, world.bounds, margin)
        order = np.argsort(fit)
        if fit[order[0]] < best_fit:
            best_fit = float(fit[order[0]])
            best_pts = pts[order[0]].copy()

        next_pop = np.empty_like(pop)
        next_pop[:elite_k] = pop[order[:elite_k]]

        # Tournament selection + BLX-alpha crossover + annealed Gaussian mutation
        sigma = 0.18 * span * (1.0 - 0.7 * gen / max(n_gens - 1, 1))
        for i in range(elite_k, pop_size):
            t1 = rng.integers(0, pop_size, size=3)
            t2 = rng.integers(0, pop_size, size=3)
            p1 = pop[t1[int(np.argmin(fit[t1]))]]
            p2 = pop[t2[int(np.argmin(fit[t2]))]]
            alpha = rng.uniform(-0.2, 1.2, size=n_waypoints)
            child = p1 + alpha * (p2 - p1)
            mut_mask = rng.random(n_waypoints) < 0.35
            child[mut_mask] += rng.normal(0.0, sigma, size=int(mut_mask.sum()))
            next_pop[i] = np.clip(child, -span, span)
        pop = next_pop

    if best_pts is not None and all(fc.seg_ok(a[0], a[1], b[0], b[1], margin) for a, b in zip(best_pts[:-1], best_pts[1:])):
        length = float(np.sum(np.hypot(*np.diff(best_pts, axis=0).T)))
        return PlanResult(best_pts, length, pop_size * n_gens)
    return None


def aco_planner(
    world: World,
    start: tuple[float, float],
    goal: tuple[float, float],
    margin: float,
    n_ants: int = 16,
    n_iters: int = 14,
    grid_n: int = 6,
    seed: int = 20261120,
) -> PlanResult | None:
    """Ant Colony Optimization over a compact visibility-filtered lattice graph."""
    fc = _FastClearance(world)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    if fc.seg_ok(sx, sy, gx, gy, margin):
        return PlanResult(np.array([(sx, sy), (gx, gy)], dtype=float), math.hypot(gx - sx, gy - sy), 1)

    x0, y0, x1, y1 = world.bounds
    nodes: list[tuple[float, float]] = [(sx, sy), (gx, gy)]
    xs = np.linspace(x0 + margin + 15.0, x1 - margin - 15.0, grid_n)
    ys = np.linspace(y0 + margin + 15.0, y1 - margin - 15.0, grid_n)
    for xv in xs:
        for yv in ys:
            if fc.clearance(float(xv), float(yv)) >= margin:
                nodes.append((float(xv), float(yv)))

    n = len(nodes)
    # Build sparse visible adjacency (k nearest visible neighbors + goal if visible)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        ix, iy = nodes[i]
        dists = sorted(((math.hypot(nodes[j][0] - ix, nodes[j][1] - iy), j) for j in range(n) if j != i),
                       key=lambda pair: pair[0])
        added = 0
        for d, j in dists[:14]:
            if fc.seg_ok(ix, iy, nodes[j][0], nodes[j][1], margin):
                adj[i].append((j, d))
                added += 1
                if added >= 8 and j != 1:
                    break
        # Always test direct connection to goal (index 1)
        if i != 1 and not any(j == 1 for j, _ in adj[i]):
            if fc.seg_ok(ix, iy, gx, gy, margin):
                adj[i].append((1, math.hypot(gx - ix, gy - iy)))

    if not adj[0]:
        return None

    rng = np.random.default_rng(seed)
    tau = {(i, j): 1.0 for i in range(n) for j, _ in adj[i]}
    eta = {(i, j): 1.0 / max(d + 0.6 * math.hypot(gx - nodes[j][0], gy - nodes[j][1]), 1.0)
           for i in range(n) for j, d in adj[i]}
    rho = 0.25
    best_path: list[int] | None = None
    best_len = math.inf
    steps_total = 0

    for _ in range(n_iters):
        ant_solutions: list[tuple[list[int], float]] = []
        for _ in range(n_ants):
            cur = 0
            visited = {0}
            path = [0]
            total_d = 0.0
            for _ in range(min(22, n)):
                steps_total += 1
                if cur == 1:
                    ant_solutions.append((path, total_d))
                    if total_d < best_len:
                        best_len = total_d
                        best_path = list(path)
                    break
                cands = [(j, d) for j, d in adj[cur] if j not in visited]
                if not cands:
                    break
                # Direct goal shortcut if visible
                goal_hit = next(((j, d) for j, d in cands if j == 1), None)
                if goal_hit is not None:
                    nxt, d_step = goal_hit
                else:
                    weights = np.array([tau[(cur, j)] * (eta[(cur, j)] ** 2.5) for j, _ in cands], dtype=float)
                    w_sum = float(weights.sum())
                    probs = weights / w_sum if w_sum > 1e-12 else np.full(len(cands), 1.0 / len(cands))
                    pick = int(rng.choice(len(cands), p=probs))
                    nxt, d_step = cands[pick]
                visited.add(nxt)
                path.append(nxt)
                total_d += d_step
                cur = nxt

        # Evaporate and deposit pheromone
        for e in tau:
            tau[e] = max(0.05, (1.0 - rho) * tau[e])
        for path, plen in ant_solutions:
            dep = 500.0 / max(plen, 1.0)
            for a, b in zip(path[:-1], path[1:]):
                if (a, b) in tau:
                    tau[(a, b)] += dep

    if best_path is None:
        return None
    arr = np.array([nodes[i] for i in best_path], dtype=float)
    return PlanResult(arr, best_len, steps_total)


def _wrap_meta(fn):
    def run(grid: GridMap, world: World, start, goal, params: PlannerParams,
            ctx: PlanContext | None = None) -> PlanOutcome:
        t0 = time.perf_counter()
        seed = ctx.seed if ctx is not None else 20261120
        m = params.safety_margin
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


def register_metaheuristic_planners() -> None:
    register_planner("PSO", _wrap_meta(pso_planner), family="metaheuristic",
                     description="Particle Swarm Optimization over perpendicular waypoint splines + LOS")
    register_planner("ACO", _wrap_meta(aco_planner), family="metaheuristic",
                     description="Ant Colony Optimization over visibility-filtered roadmap + LOS")
    register_planner("GA", _wrap_meta(ga_planner), family="metaheuristic",
                     description="Genetic Algorithm (elitism + BLX-alpha crossover) + LOS")
