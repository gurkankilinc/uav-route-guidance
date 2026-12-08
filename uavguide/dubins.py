"""Dubins geometry, Hybrid A* + Dubins, Dubins-RRT*, and GeoRota baseline.

Ported from Celebi-UAV/HSS (`hss_new` branch: `hybrid.cpp`, `rrt.cpp`, `old_solver.cpp`)
to the `uavguide` aviation frame (x = east, y = north, heading clockwise from north,
positive curvature = right turn).
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass

import numpy as np

from .config import PlannerParams
from .planner import GridMap, PlanningError, PlanResult, astar
from .plan_types import PlanContext, PlanOutcome, register_planner
from .shortcut import los_shortcut
from .world import World

TWO_PI = 2.0 * math.pi


def _wrap(a: float) -> float:
    return (a + math.pi) % TWO_PI - math.pi


def _mod2pi(a: float) -> float:
    return a % TWO_PI


def arc_step(x: float, y: float, h: float, k: float, s: float) -> tuple[float, float, float]:
    """Advance (x, y, h) by arc length `s` with signed curvature `k` (+ = right turn)."""
    if abs(k) < 1e-9:
        return x + s * math.sin(h), y + s * math.cos(h), h
    h2 = h + k * s
    return x + (math.cos(h) - math.cos(h2)) / k, y + (math.sin(h2) - math.sin(h)) / k, h2


class _FastClearance:
    """Lightweight scalar obstacle + polygon border clearance helper (zero NumPy allocs in inner loop)."""

    def __init__(self, world: World):
        self.world = world
        self.bounds = world.bounds
        self.poly = world.polygon
        self.obs_list = [(float(o.x), float(o.y), float(o.r)) for o in world.obstacles]
        if world.polygon is not None:
            p = world.polygon
            n = len(p)
            self.edges = [
                (float(p[i, 0]), float(p[i, 1]), float(p[(i + 1) % n, 0]), float(p[(i + 1) % n, 1]))
                for i in range(n)
            ]
        else:
            self.edges = None

    def _poly_clearance(self, x: float, y: float) -> float:
        inside = False
        best_d2 = math.inf
        for x1, y1, x2, y2 in self.edges:
            if (y1 > y) != (y2 > y):
                xi = (x2 - x1) * (y - y1) / (y2 - y1) + x1
                if x < xi:
                    inside = not inside
            dx, dy = x2 - x1, y2 - y1
            l2 = dx * dx + dy * dy
            t = 0.0 if l2 == 0.0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            ex = x - (x1 + t * dx)
            ey = y - (y1 + t * dy)
            d2 = ex * ex + ey * ey
            if d2 < best_d2:
                best_d2 = d2
        d = math.sqrt(best_d2)
        return d if inside else -d

    def clearance(self, x: float, y: float) -> float:
        if self.edges is not None:
            x0, y0, x1, y1 = self.bounds
            if x < x0 or x > x1 or y < y0 or y > y1:
                best = -min(abs(x - x0), abs(x - x1), abs(y - y0), abs(y - y1)) - 1.0
            else:
                best = self._poly_clearance(x, y)
        else:
            x0, y0, x1, y1 = self.bounds
            best = min(x - x0, x1 - x, y - y0, y1 - y)
        for ox, oy, orad in self.obs_list:
            d = math.hypot(x - ox, y - oy) - orad
            if d < best:
                best = d
        return best

    def seg_ok(self, ax: float, ay: float, bx: float, by: float, thr: float) -> bool:
        abx, aby = bx - ax, by - ay
        l2 = abx * abx + aby * aby
        for ox, oy, orad in self.obs_list:
            t = 0.0 if l2 == 0.0 else max(0.0, min(1.0, ((ox - ax) * abx + (oy - ay) * aby) / l2))
            if math.hypot(ax + t * abx - ox, ay + t * aby - oy) < orad + thr:
                return False
        if self.edges is None:
            x0, y0, x1, y1 = self.bounds
            m = max(thr, 0.0)
            return (x0 + m <= ax <= x1 - m and y0 + m <= ay <= y1 - m
                    and x0 + m <= bx <= x1 - m and y0 + m <= by <= y1 - m)
        return self.world.segment_inside((ax, ay), (bx, by), max(thr, 0.0))


def dubins_csc_length(p: tuple[float, float], h: float, g: tuple[float, float], hg: float, R: float) -> float:
    """Analytic shortest obstacle-free Dubins CSC length (RSR, LSL, RSL, LSR); inf if infeasible."""
    px, py = float(p[0]), float(p[1])
    gx, gy = float(g[0]), float(g[1])
    sh, ch = math.sin(h), math.cos(h)
    sg, cg = math.sin(hg), math.cos(hg)
    best = math.inf
    for s1 in (1, -1):
        c1x = px + ch * (s1 * R)
        c1y = py - sh * (s1 * R)
        for s2 in (1, -1):
            c2x = gx + cg * (s2 * R)
            c2y = gy - sg * (s2 * R)
            dx, dy = c2x - c1x, c2y - c1y
            D = math.hypot(dx, dy)
            if s1 == s2:
                cands = (math.atan2(dx, dy),)
            else:
                if D < 2.0 * R:
                    continue
                b = math.atan2(dx, dy)
                a = math.asin(min(1.0, 2.0 * R / D))
                cands = (b + a, b - a)
            for ps in cands:
                sps, cps = math.sin(ps), math.cos(ps)
                t1x = c1x - cps * (s1 * R)
                t1y = c1y + sps * (s1 * R)
                t2x = c2x - cps * (s2 * R)
                t2y = c2y + sps * (s2 * R)
                stx, sty = t2x - t1x, t2y - t1y
                L = stx * sps + sty * cps
                if L < -1e-6 or abs(stx * cps - sty * sps) > 1e-3 * max(1.0, L):
                    continue
                a1 = _mod2pi(s1 * (ps - h))
                a2 = _mod2pi(s2 * (hg - ps))
                length = R * (a1 + a2) + max(L, 0.0)
                if length < best:
                    best = length
    return best


def dubins_cs(
    p: tuple[float, float],
    h: float,
    g: tuple[float, float],
    R: float,
    side: int,
    fc: _FastClearance | None = None,
    thr0: float = 0.0,
    thr: float = 0.0,
    ds: float = 5.0,
) -> tuple[list[tuple[float, float]] | None, float]:
    """Turn-then-straight Dubins shooting from (p, h) to point g with turn direction `side` (+1 right, -1 left)."""
    x, y, hh, s = float(p[0]), float(p[1]), float(h), 0.0
    gx, gy = float(g[0]), float(g[1])
    k = side / R
    pts: list[tuple[float, float]] = []
    e0 = _wrap(math.atan2(gx - x, gy - y) - hh)
    right_side = (side * e0 > 1e-3) or (abs(e0) <= 1e-3)
    max_steps = int(TWO_PI * R / ds) + 2
    for _ in range(max_steps):
        e = _wrap(math.atan2(gx - x, gy - y) - hh)
        if not right_side:
            if side * e > 1e-3:
                right_side = True
        elif side * e <= 1e-3:
            break
        x, y, hh = arc_step(x, y, hh, k, ds)
        s += ds
        if fc is not None and fc.clearance(x, y) < (thr0 if s < 40.0 else thr):
            return None, -1.0
        pts.append((x, y))
        if s > TWO_PI * R:
            return None, -1.0
    if fc is not None and not fc.seg_ok(x, y, gx, gy, thr0 if s < 40.0 else thr):
        return None, -1.0
    pts.append((gx, gy))
    return pts, s + math.hypot(gx - x, gy - y)


def dubins_csc(
    p: tuple[float, float],
    h: float,
    g: tuple[float, float],
    hg: float,
    R: float,
    fc: _FastClearance | None = None,
    thr0: float = 0.0,
    thr: float = 0.0,
    ds: float = 5.0,
) -> tuple[list[tuple[float, float]] | None, float]:
    """Shortest collision-free Dubins CSC curve from (p, h) to (g, hg)."""
    px, py = float(p[0]), float(p[1])
    gx, gy = float(g[0]), float(g[1])
    sh, ch = math.sin(h), math.cos(h)
    sg, cg = math.sin(hg), math.cos(hg)
    best = math.inf
    best_pts: list[tuple[float, float]] | None = None
    for s1 in (1, -1):
        c1x = px + ch * (s1 * R)
        c1y = py - sh * (s1 * R)
        for s2 in (1, -1):
            c2x = gx + cg * (s2 * R)
            c2y = gy - sg * (s2 * R)
            dx, dy = c2x - c1x, c2y - c1y
            D = math.hypot(dx, dy)
            if s1 == s2:
                cands = (math.atan2(dx, dy),)
            else:
                if D < 2.0 * R:
                    continue
                b = math.atan2(dx, dy)
                a = math.asin(min(1.0, 2.0 * R / D))
                cands = (b + a, b - a)
            for ps in cands:
                sps, cps = math.sin(ps), math.cos(ps)
                t1x = c1x - cps * (s1 * R)
                t1y = c1y + sps * (s1 * R)
                t2x = c2x - cps * (s2 * R)
                t2y = c2y + sps * (s2 * R)
                stx, sty = t2x - t1x, t2y - t1y
                L = stx * sps + sty * cps
                if L < -1e-6 or abs(stx * cps - sty * sps) > 1e-3 * max(1.0, L):
                    continue
                a1 = _mod2pi(s1 * (ps - h))
                a2 = _mod2pi(s2 * (hg - ps))
                length = R * (a1 + a2) + max(L, 0.0)
                if length >= best:
                    continue
                pts: list[tuple[float, float]] = []
                x, y, hh, s = px, py, h, 0.0
                ok = True
                for curv, seg_len in ((s1 / R, R * a1), (0.0, max(L, 0.0)), (s2 / R, R * a2)):
                    q = 0.0
                    while q < seg_len - 1e-9 and ok:
                        step = min(ds, seg_len - q)
                        x, y, hh = arc_step(x, y, hh, curv, step)
                        s += step
                        q += step
                        if fc is not None and fc.clearance(x, y) < (thr0 if s < 40.0 else thr):
                            ok = False
                            break
                        pts.append((x, y))
                if ok:
                    best = length
                    best_pts = pts
    if best_pts is None:
        return None, -1.0
    return best_pts, best


def hybrid_astar(
    world: World,
    start: tuple[float, float],
    start_hdg: float,
    goal: tuple[float, float],
    turn_radius: float,
    margin: float,
    hard_margin: float = 5.0,
    goal_hdg: float | None = None,
    step_len: float = 20.0,
    sample_ds: float = 5.0,
    cell: float = 10.0,
    h_bins: int = 24,
    weight: float = 1.3,
    max_expand: int = 3500,
) -> PlanResult | None:
    """Hybrid A* in (x, y, heading) with curvature arcs and analytic Dubins shooting.

    Matches `Celebi-UAV/HSS` (`cpp/src/hybrid.cpp`): if `goal_hdg` is provided,
    attempts heading-constrained Dubins CSC first, then falls back to point Dubins CS.
    """
    fc = _FastClearance(world)
    R = max(float(turn_radius), 20.0)
    m = float(margin)
    m0 = min(float(hard_margin), m)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    directed = goal_hdg is not None

    # Close-in straight pursuit (`yakin_takip` from HSS hss_new): when goal is inside ~2.2*R
    # and line-of-sight is clear, avoid looping outside the capture circle with a full Dubins arc.
    d_direct = math.hypot(gx - sx, gy - sy)
    if d_direct <= 2.2 * R and fc.seg_ok(sx, sy, gx, gy, m0):
        return PlanResult(path=np.array([(sx, sy), (gx, gy)], dtype=float), length=d_direct, expanded=1)

    # Analytic Dubins shooting right from start
    if directed:
        pts, length = dubins_csc((sx, sy), start_hdg, (gx, gy), goal_hdg, R, fc, m0, m, sample_ds)
        if pts is not None:
            arr = np.array([(sx, sy), *pts], dtype=float)
            return PlanResult(path=arr, length=length, expanded=1)
    else:
        best_pts, best_len = None, math.inf
        for side in (-1, 1):
            pts, length = dubins_cs((sx, sy), start_hdg, (gx, gy), R, side, fc, m0, m, sample_ds)
            if pts is not None and length < best_len:
                best_len = length
                best_pts = pts
        if best_pts is not None:
            arr = np.array([(sx, sy), *best_pts], dtype=float)
            return PlanResult(path=arr, length=best_len, expanded=1)

    curvs = (-1.0 / R, -0.5 / R, 0.0, 0.5 / R, 1.0 / R)
    hcell = TWO_PI / h_bins

    def key_of(x: float, y: float, h: float) -> tuple[int, int, int]:
        ih = int(round(_wrap(h) / hcell)) % h_bins
        return (int(round(x / cell)), int(round(y / cell)), ih)

    # nodes: (x, y, h, g, parent_idx, step_count, curv)
    nodes: list[tuple[float, float, float, float, int, int, float]] = [(sx, sy, start_hdg, 0.0, -1, 0, 0.0)]
    best_g: dict[tuple[int, int, int], float] = {key_of(sx, sy, start_hdg): 0.0}
    open_heap: list[tuple[float, int]] = [(weight * math.hypot(gx - sx, gy - sy), 0)]

    def reconstruct(idx: int, tail: list[tuple[float, float]]) -> PlanResult:
        chain = []
        j = idx
        while j >= 0:
            chain.append(j)
            j = nodes[j][4]
        chain.reverse()
        out = [(sx, sy)]
        for z in range(1, len(chain)):
            ax, ay, ah = nodes[chain[z - 1]][:3]
            k = nodes[chain[z]][6]
            s = sample_ds
            while s <= step_len + 1e-9:
                ax, ay, ah = arc_step(ax, ay, ah, k, sample_ds)
                out.append((ax, ay))
                s += sample_ds
        out.extend(tail)
        arr = np.array(out, dtype=float)
        length = float(np.sum(np.hypot(*np.diff(arr, axis=0).T))) if len(arr) > 1 else 0.0
        return PlanResult(path=arr, length=length, expanded=expanded)

    expanded = 0
    while open_heap and expanded < max_expand:
        _, idx = heapq.heappop(open_heap)
        nx, ny, nh, ng, _, nstep, ncurv = nodes[idx]
        if ng > best_g.get(key_of(nx, ny, nh), math.inf) + 1e-9:
            continue
        expanded += 1
        d_goal = math.hypot(gx - nx, gy - ny)
        if d_goal < 15.0 and (not directed or abs(_wrap(nh - goal_hdg)) < math.radians(20.0)):
            return reconstruct(idx, [(gx, gy)])

        if d_goal < 300.0 or expanded % 5 == 0:
            if directed:
                tail, _ = dubins_csc((nx, ny), nh, (gx, gy), goal_hdg, R, fc, m, m, sample_ds)
                if tail is not None:
                    return reconstruct(idx, tail)
            else:
                for side in (-1, 1):
                    tail, _ = dubins_cs((nx, ny), nh, (gx, gy), R, side, fc, m, m, sample_ds)
                    if tail is not None:
                        return reconstruct(idx, tail)

        for k in curvs:
            x, y, h = nx, ny, nh
            ok = True
            s = sample_ds
            while s <= step_len + 1e-9:
                x, y, h = arc_step(x, y, h, k, sample_ds)
                thr = m0 if (nstep == 0 and s <= 40.0) else m
                if fc.clearance(x, y) < thr:
                    ok = False
                    break
                s += sample_ds
            if not ok:
                continue
            penalty = 1.0 + 0.05 * abs(k) * R + (0.05 if abs(k - ncurv) > 1e-9 else 0.0)
            g2 = ng + step_len * penalty
            ak = key_of(x, y, h)
            if g2 >= best_g.get(ak, math.inf):
                continue
            best_g[ak] = g2
            ni = len(nodes)
            nodes.append((x, y, h, g2, idx, nstep + 1, k))
            heapq.heappush(open_heap, (g2 + weight * math.hypot(gx - x, gy - y), ni))

    return None


def dubins_rrt_star(
    world: World,
    start: tuple[float, float],
    start_hdg: float,
    goal: tuple[float, float],
    turn_radius: float,
    margin: float,
    hard_margin: float = 5.0,
    n_samples: int = 180,
    k_near: int = 8,
    goal_connect_r: float = 450.0,
    seed: int = 20261120,
) -> PlanResult | None:
    """Deterministic Informed Dubins-RRT* with curvature-constrained Dubins shortcutting.

    Matches `Celebi-UAV/HSS` (`cpp/src/rrt.cpp`).
    """
    fc = _FastClearance(world)
    R = max(float(turn_radius), 20.0)
    m = float(margin)
    m0 = min(float(hard_margin), m)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])

    d_direct = math.hypot(gx - sx, gy - sy)
    if d_direct <= 2.2 * R and fc.seg_ok(sx, sy, gx, gy, m0):
        return PlanResult(path=np.array([(sx, sy), (gx, gy)], dtype=float), length=d_direct, expanded=1)

    best_pts, best_len = None, math.inf
    for side in (-1, 1):
        pts, length = dubins_cs((sx, sy), start_hdg, (gx, gy), R, side, fc, m0, m)
        if pts is not None and length < best_len:
            best_len = length
            best_pts = pts
    if best_pts is not None:
        return PlanResult(path=np.array([(sx, sy), *best_pts], dtype=float), length=best_len, expanded=1)

    x0, y0, x1, y1 = world.bounds
    rng = np.random.default_rng(seed)

    @dataclass
    class _RNode:
        p: tuple[float, float]
        h: float
        cost: float
        parent: int
        edge: list[tuple[float, float]]
        kids: list[int]

    tree: list[_RNode] = [_RNode((sx, sy), start_hdg, 0.0, -1, [], [])]
    best_cost = math.inf
    best_node = -1
    best_tail: list[tuple[float, float]] = []

    def try_goal(idx: int) -> None:
        nonlocal best_cost, best_node, best_tail
        np_ = tree[idx].p
        if math.hypot(gx - np_[0], gy - np_[1]) > goal_connect_r:
            return
        for side in (-1, 1):
            tail, length = dubins_cs(np_, tree[idx].h, (gx, gy), R, side, fc, m0 if idx == 0 else m, m)
            if tail is not None and tree[idx].cost + length < best_cost:
                best_cost = tree[idx].cost + length
                best_node = idx
                best_tail = tail

    def prop_cost(idx: int, delta: float) -> None:
        stack = [idx]
        while stack:
            u = stack.pop()
            tree[u].cost += delta
            stack.extend(tree[u].kids)

    cmin = math.hypot(gx - sx, gy - sy)
    ell_ang = math.atan2(gy - sy, gx - sx)
    cos_a, sin_a = math.cos(ell_ang), math.sin(ell_ang)
    midx, midy = 0.5 * (sx + gx), 0.5 * (sy + gy)

    for _ in range(n_samples):
        u = float(rng.random())
        if u < 0.15:
            qx = gx + (float(rng.random()) - 0.5) * 120.0
            qy = gy + (float(rng.random()) - 0.5) * 120.0
        elif best_cost < math.inf:
            a = 0.5 * best_cost
            b = 0.5 * math.sqrt(max(best_cost * best_cost - cmin * cmin, 1.0))
            rad = math.sqrt(float(rng.random()))
            th = TWO_PI * float(rng.random())
            ex, ey = a * rad * math.cos(th), b * rad * math.sin(th)
            qx = midx + ex * cos_a - ey * sin_a
            qy = midy + ex * sin_a + ey * cos_a
        else:
            qx = float(rng.uniform(x0, x1))
            qy = float(rng.uniform(y0, y1))

        if fc.clearance(qx, qy) < m:
            continue

        dists = [(math.hypot(nd.p[0] - qx, nd.p[1] - qy), i) for i, nd in enumerate(tree)]
        dists.sort(key=lambda pair: pair[0])
        near = [i for _, i in dists[: min(k_near, len(dists))]]
        nearest = tree[near[0]].p
        hq = math.atan2(qx - nearest[0], qy - nearest[1]) + (float(rng.random()) - 0.5) * math.radians(60.0)

        cands = []
        for i in near:
            l_est = dubins_csc_length(tree[i].p, tree[i].h, (qx, qy), hq, R)
            if l_est < math.inf:
                cands.append((tree[i].cost + l_est, i))
        cands.sort(key=lambda pair: pair[0])

        par, edge, cost = -1, [], math.inf
        for _, i in cands:
            e, l_act = dubins_csc(tree[i].p, tree[i].h, (qx, qy), hq, R, fc, m0 if i == 0 else m, m)
            if e is not None:
                par, edge, cost = i, e, tree[i].cost + l_act
                break
        if par < 0:
            continue

        ni = len(tree)
        tree.append(_RNode((qx, qy), hq, cost, par, edge, []))
        tree[par].kids.append(ni)

        for j in near:
            if j == 0 or j == par:
                continue
            l_est = dubins_csc_length((qx, qy), hq, tree[j].p, tree[j].h, R)
            if cost + l_est >= tree[j].cost - 1e-6:
                continue
            e, l_act = dubins_csc((qx, qy), hq, tree[j].p, tree[j].h, R, fc, m, m)
            if e is None:
                continue
            old_p = tree[j].parent
            if j in tree[old_p].kids:
                tree[old_p].kids.remove(j)
            delta = cost + l_act - tree[j].cost
            tree[j].parent = ni
            tree[j].edge = e
            tree[ni].kids.append(j)
            prop_cost(j, delta)

        try_goal(ni)

    if best_node < 0:
        return None

    chain = []
    j = best_node
    while j >= 0:
        chain.append(j)
        j = tree[j].parent
    chain.reverse()

    # Curvature-constrained shortcutting (Wang et al.)
    out: list[tuple[float, float]] = [(sx, sy)]
    a_idx = 0
    while a_idx + 1 < len(chain):
        b_idx = len(chain) - 1
        chosen_edge: list[tuple[float, float]] | None = None
        while b_idx > a_idx + 1:
            na, nb = tree[chain[a_idx]], tree[chain[b_idx]]
            e, _ = dubins_csc(na.p, na.h, nb.p, nb.h, R, fc, m0 if a_idx == 0 else m, m)
            if e is not None:
                chosen_edge = e
                break
            b_idx -= 1
        if chosen_edge is None:
            chosen_edge = tree[chain[a_idx + 1]].edge
            b_idx = a_idx + 1
        out.extend(chosen_edge)
        a_idx = b_idx
    out.extend(best_tail)
    arr = np.array(out, dtype=float)
    length = float(np.sum(np.hypot(*np.diff(arr, axis=0).T))) if len(arr) > 1 else 0.0
    return PlanResult(path=arr, length=length, expanded=len(tree))


def old_solver_georota(
    world: World,
    start: tuple[float, float],
    goal: tuple[float, float],
    heading_rad: float | None = None,
    margin: float = 15.0,
    max_depth: int = 8,
    heading_offset: float = 15.0,
    sapma: float = 0.28,
    timeout_s: float = 0.05,
) -> PlanResult:
    """Legacy GeoRota recursive normal-offset solver (`Celebi-UAV/HSS` `old_solver.cpp`).

    Included as an honest historical baseline showing why recursive midpoint detouring
    fails under dense no-fly zones and tight fixed-wing turn radii.
    """
    x0, y0, x1, y1 = world.bounds
    obs = [(o.x, o.y, o.r) for o in world.obstacles]
    t0 = time.perf_counter()
    calls = 0
    timed_out = False

    def force_in(px: float, py: float) -> tuple[float, float]:
        return (max(x0 + 10.0, min(x1 - 10.0, px)), max(y0 + 10.0, min(y1 - 10.0, py)))

    def inside(px: float, py: float, m: float):
        for ox, oy, orad in obs:
            if (ox - px) ** 2 + (oy - py) ** 2 < (orad + m) ** 2:
                return (ox, oy, orad)
        return None

    def push_out(px: float, py: float) -> tuple[float, float]:
        cx, cy = px, py
        for _ in range(15):
            z = inside(cx, cy, margin)
            if z is None:
                return (cx, cy)
            vx, vy = cx - z[0], cy - z[1]
            d = math.hypot(vx, vy)
            if d == 0.0:
                vx, vy, d = 1.0, 0.0, 1.0
            cx, cy = force_in(z[0] + vx / d * (z[2] + margin + 5.0), z[1] + vy / d * (z[2] + margin + 5.0))
        return (cx, cy)

    def intersects(p1: tuple[float, float], p2: tuple[float, float]) -> bool:
        if not obs:
            return False
        svx, svy = p2[0] - p1[0], p2[1] - p1[1]
        l2 = svx * svx + svy * svy
        if l2 == 0.0:
            return False
        for ox, oy, orad in obs:
            t = max(0.0, min(1.0, ((ox - p1[0]) * svx + (oy - p1[1]) * svy) / l2))
            rr = orad + margin * 0.95
            if (ox - (p1[0] + svx * t)) ** 2 + (oy - (p1[1] + svy * t)) ** 2 < rr * rr:
                return True
        return False

    def recurse(p1: tuple[float, float], p2: tuple[float, float], depth: int) -> list[tuple[float, float]] | None:
        nonlocal calls, timed_out
        calls += 1
        if (calls & 255) == 0 and (time.perf_counter() - t0) > timeout_s:
            timed_out = True
            return None
        if timed_out:
            return None
        if not intersects(p1, p2):
            return [p2]
        if depth > max_depth:
            return None
        vx, vy = p2[0] - p1[0], p2[1] - p1[1]
        dist = math.hypot(vx, vy)
        if dist < 5.0:
            return [p2]
        mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
        nx, ny = -vy / dist, vx / dist
        s = max(margin * 1.6, dist * sapma)
        a1 = push_out(*force_in(mx + nx * s, my + ny * s))
        a2 = push_out(*force_in(mx - nx * s, my - ny * s))

        best_path: list[tuple[float, float]] | None = None
        best_len = math.inf
        for mid in (a1, a2):
            if inside(mid[0], mid[1], margin) is not None:
                continue
            pa = recurse(p1, mid, depth + 1)
            if pa is None:
                continue
            pb = recurse(mid, p2, depth + 1)
            if pb is None:
                continue
            full = pa + pb
            tot = math.hypot(full[0][0] - p1[0], full[0][1] - p1[1])
            for u, v in zip(full[:-1], full[1:]):
                tot += math.hypot(v[0] - u[0], v[1] - u[1])
            if tot < best_len:
                best_len = tot
                best_path = full
        return best_path

    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    if heading_rad is not None:
        hp = force_in(sx + heading_offset * math.sin(heading_rad), sy + heading_offset * math.cos(heading_rad))
        p1 = push_out(sx, sy) if inside(hp[0], hp[1], margin) is not None else hp
    else:
        p1 = push_out(sx, sy)
    p2 = push_out(gx, gy)
    yol = recurse(p1, p2, 0)
    pts = [(sx, sy)] + (yol if (yol is not None and not timed_out) else [p2])
    arr = np.array(pts, dtype=float)
    length = float(np.sum(np.hypot(*np.diff(arr, axis=0).T))) if len(arr) > 1 else 0.0
    return PlanResult(path=arr, length=length, expanded=calls)


def _astar_los_fallback(grid: GridMap, world: World, start, goal, params: PlannerParams) -> PlanResult:
    res = astar(grid, start, goal)
    m = params.safety_margin
    route, _ = los_shortcut(
        res.path,
        segment_ok=lambda a, b: world.segment_clear(a, b, m) and world.segment_inside(a, b, m),
    )
    length = float(np.sum(np.hypot(*np.diff(route, axis=0).T))) if len(route) > 1 else 0.0
    return PlanResult(path=np.asarray(route, dtype=float), length=length, expanded=res.expanded)


def _default_heading(start, goal, ctx: PlanContext | None) -> float:
    if ctx is not None and ctx.heading is not None:
        return ctx.heading
    return math.atan2(goal[0] - start[0], goal[1] - start[1])


def _first_turn_clear(world: World, start, start_hdg: float, next_pt, R: float, hard_margin: float) -> bool:
    """Check if the initial turning arc towards `next_pt` clears obstacles (HSS `plan_mode=3` check)."""
    fc = _FastClearance(world)
    b = math.atan2(next_pt[0] - start[0], next_pt[1] - start[1])
    e = _wrap(b - start_hdg)
    if abs(e) < math.radians(15.0):
        return True
    side = 1.0 if e > 0.0 else -1.0
    x, y, h = float(start[0]), float(start[1]), float(start_hdg)
    k = side / max(R, 20.0)
    arc_len = abs(e) * max(R, 20.0)
    s = 5.0
    while s <= arc_len + 1e-9:
        x, y, h = arc_step(x, y, h, k, 5.0)
        if fc.clearance(x, y) < hard_margin:
            return False
        s += 5.0
    return True


def _run_hybrid(directed: bool):
    def run(grid: GridMap, world: World, start, goal, params: PlannerParams, ctx: PlanContext | None = None) -> PlanOutcome:
        t0 = time.perf_counter()
        hdg = _default_heading(start, goal, ctx)
        R = ctx.turn_radius if ctx is not None else 58.0
        hm = ctx.hard_margin if ctx is not None else min(5.0, params.safety_margin)
        ghdg = ctx.goal_heading if (directed and ctx is not None) else None
        res = None
        if directed and ghdg is not None:
            res = hybrid_astar(world, start, hdg, goal, R, params.safety_margin, hm, goal_hdg=ghdg, max_expand=1200)
        if res is None:
            res = hybrid_astar(world, start, hdg, goal, R, params.safety_margin, hm, goal_hdg=None, max_expand=2000)
        if res is None:
            res = _astar_los_fallback(grid, world, start, goal, params)
        return PlanOutcome(res.path, res.expanded, (time.perf_counter() - t0) * 1e3)
    return run


def _run_astar_hybrid_fallback(grid: GridMap, world: World, start, goal, params: PlannerParams,
                               ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    res = _astar_los_fallback(grid, world, start, goal, params)
    hdg = _default_heading(start, goal, ctx)
    R = ctx.turn_radius if ctx is not None else 58.0
    hm = ctx.hard_margin if ctx is not None else min(5.0, params.safety_margin)
    if len(res.path) >= 2 and not _first_turn_clear(world, start, hdg, res.path[1], R, hm):
        hyb = hybrid_astar(world, start, hdg, goal, R, params.safety_margin, hm, max_expand=1500)
        if hyb is not None:
            res = PlanResult(hyb.path, hyb.length, res.expanded + hyb.expanded)
    return PlanOutcome(res.path, res.expanded, (time.perf_counter() - t0) * 1e3)


def _run_dubins_rrt_star(grid: GridMap, world: World, start, goal, params: PlannerParams,
                         ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    hdg = _default_heading(start, goal, ctx)
    R = ctx.turn_radius if ctx is not None else 58.0
    hm = ctx.hard_margin if ctx is not None else min(5.0, params.safety_margin)
    seed = ctx.seed if ctx is not None else 20261120
    res = dubins_rrt_star(world, start, hdg, goal, R, params.safety_margin, hm, n_samples=150, seed=seed)
    if res is None:
        res = _astar_los_fallback(grid, world, start, goal, params)
    return PlanOutcome(res.path, res.expanded, (time.perf_counter() - t0) * 1e3)


def _run_georota(grid: GridMap, world: World, start, goal, params: PlannerParams,
                 ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    hdg = ctx.heading if ctx is not None else None
    res = old_solver_georota(world, start, goal, heading_rad=hdg, margin=params.safety_margin)
    return PlanOutcome(res.path, res.expanded, (time.perf_counter() - t0) * 1e3)


def register_hss_planners() -> None:
    register_planner("Hybrid A* + Dubins", _run_hybrid(False), family="kinodynamic", kinodynamic=True,
                     description="Hybrid A* in (x,y,psi) with Dubins CS shooting (HSS plan_mode=1)")
    register_planner("Hybrid A* + CSC", _run_hybrid(True), family="kinodynamic", kinodynamic=True,
                     description="Hybrid A* with heading-constrained Dubins CSC shooting (HSS plan_mode=2)")
    register_planner("A* + Hybrid Fallback", _run_astar_hybrid_fallback, family="kinodynamic", kinodynamic=True,
                     description="A* + LOS, falls back to Hybrid A* if initial turn arc hits a zone (HSS plan_mode=3)")
    register_planner("Dubins-RRT*", _run_dubins_rrt_star, family="kinodynamic", kinodynamic=True,
                     description="Informed Dubins-RRT* with curvature-constrained shortcutting (HSS plan_mode=4)")
    register_planner("GeoRota (Old)", _run_georota, family="baseline", kinodynamic=False,
                     description="Legacy recursive normal-offset midpoint solver (HSS OldSolver baseline)")
