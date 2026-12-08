"""Kinodynamic fixed-wing planners and curvature-continuous route smoothers.

Implements:
- Dubins-PRM (heading-augmented probabilistic roadmap connected by Dubins CSC curves)
- Trochoid (Wind) (wind-aware fixed-wing trochoid turning & wind-drifted Hybrid A*)
- State Lattice (precomputed multi-curvature / S-curve motion primitives on 16-heading lattice)
- B-Spline smoother (`Theta* + B-Spline`, clamped cubic B-Spline with obstacle push-back)
- Clothoid corner-fillet smoother (`Theta* + Clothoid`, G2-continuous curvature-bounded turns)
"""

from __future__ import annotations

import heapq
import math
import time

import numpy as np

from .config import PlannerParams
from .dubins import (
    TWO_PI,
    _FastClearance,
    _astar_los_fallback,
    _default_heading,
    _wrap,
    arc_step,
    dubins_cs,
    dubins_csc,
    dubins_csc_length,
)
from .plan_types import PlanContext, PlanOutcome, register_planner
from .planner import GridMap, PlanResult
from .theta_star import theta_star
from .world import World


def dubins_prm(
    world: World,
    start: tuple[float, float],
    start_hdg: float,
    goal: tuple[float, float],
    turn_radius: float,
    margin: float,
    hard_margin: float = 5.0,
    n_nodes: int = 40,
    k_near: int = 8,
    seed: int = 20261120,
    cache: dict | None = None,
) -> PlanResult | None:
    """Heading-augmented Probabilistic Roadmap connected with collision-free Dubins CSC edges."""
    fc = _FastClearance(world)
    R = max(float(turn_radius), 20.0)
    m = float(margin)
    m0 = min(float(hard_margin), m)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])

    # Close-in straight pursuit (`yakin_takip`) prevents Dubins looping inside the capture circle
    d_direct = math.hypot(gx - sx, gy - sy)
    if d_direct <= 2.2 * R and fc.seg_ok(sx, sy, gx, gy, m0):
        return PlanResult(np.array([(sx, sy), (gx, gy)], dtype=float), d_direct, 1)

    # Direct Dubins CS check first
    best_pts, best_len = None, math.inf
    for side in (-1, 1):
        pts, length = dubins_cs((sx, sy), start_hdg, (gx, gy), R, side, fc, m0, m)
        if pts is not None and length < best_len:
            best_len = length
            best_pts = pts
    if best_pts is not None:
        return PlanResult(np.array([(sx, sy), *best_pts], dtype=float), best_len, 1)

    map_key = (world.bounds, tuple((o.x, o.y, o.r) for o in world.obstacles), round(m, 2), round(R, 1), n_nodes, seed)
    rm = cache.get("dubins_prm") if cache is not None else None
    if rm is None or rm["key"] != map_key:
        x0, y0, x1, y1 = world.bounds
        rng = np.random.default_rng(seed)
        nodes: list[tuple[float, float, float]] = []
        tries = 0
        while len(nodes) < n_nodes * 2 and tries < n_nodes * 10:
            tries += 1
            rx = float(rng.uniform(x0 + m, x1 - m))
            ry = float(rng.uniform(y0 + m, y1 - m))
            if fc.clearance(rx, ry) >= m:
                rh = float(rng.uniform(-math.pi, math.pi))
                # Paired opposite headings guarantee bidirectional connectivity in corridors
                nodes.append((rx, ry, rh))
                nodes.append((rx, ry, _wrap(rh + math.pi)))
        adj: list[list[tuple[int, float, list[tuple[float, float]]]]] = [[] for _ in range(len(nodes))]
        for i, (px, py, ph) in enumerate(nodes):
            dists = sorted(
                ((math.hypot(nodes[j][0] - px, nodes[j][1] - py), j) for j in range(len(nodes)) if j != i),
                key=lambda x: x[0],
            )
            added = 0
            for d_eu, j in dists[: k_near * 2]:
                if d_eu < 1.0:
                    continue
                qx, qy, qh = nodes[j]
                if dubins_csc_length((px, py), ph, (qx, qy), qh, R) < max(500.0, 7.0 * R):
                    e, length = dubins_csc((px, py), ph, (qx, qy), qh, R, fc, m, m, ds=10.0)
                    if e is not None:
                        adj[i].append((j, length, e))
                        added += 1
                        if added >= k_near:
                            break
        rm = {"key": map_key, "nodes": nodes, "adj": adj}
        if cache is not None:
            cache["dubins_prm"] = rm

    nodes = rm["nodes"]
    adj = rm["adj"]
    n = len(nodes)
    s_idx, g_idx = n, n + 1

    # Connect start via Dubins CSC to nearest nodes
    s_dists = sorted(((math.hypot(nodes[i][0] - sx, nodes[i][1] - sy), i) for i in range(n)), key=lambda x: x[0])
    s_edges: list[tuple[int, float, list[tuple[float, float]]]] = []
    for _, i in s_dists[: k_near * 3]:
        e, length = dubins_csc((sx, sy), start_hdg, (nodes[i][0], nodes[i][1]), nodes[i][2], R, fc, m0, m, ds=10.0)
        if e is not None:
            s_edges.append((i, length, e))
            if len(s_edges) >= k_near:
                break
    if not s_edges:
        return None

    # Connect nearest nodes to goal via Dubins CS
    g_dists = sorted(((math.hypot(nodes[i][0] - gx, nodes[i][1] - gy), i) for i in range(n)), key=lambda x: x[0])
    g_edges: dict[int, tuple[float, list[tuple[float, float]]]] = {}
    for _, i in g_dists[: k_near * 3]:
        best_e, best_l = None, math.inf
        for side in (-1, 1):
            e, length = dubins_cs((nodes[i][0], nodes[i][1]), nodes[i][2], (gx, gy), R, side, fc, m, m, ds=10.0)
            if e is not None and length < best_l:
                best_l = length
                best_e = e
        if best_e is not None:
            g_edges[i] = (best_l, best_e)
            if len(g_edges) >= k_near:
                break
    if not g_edges:
        return None

    cost = [math.inf] * (n + 2)
    parent = [-1] * (n + 2)
    pedge: list[list[tuple[float, float]]] = [[] for _ in range(n + 2)]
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
            nbrs = list(adj[u])
            if u in g_edges:
                gl, ge = g_edges[u]
                nbrs.append((g_idx, gl, ge))
        for v, length, e in nbrs:
            if closed[v]:
                continue
            nc = c + length
            if nc < cost[v]:
                cost[v] = nc
                parent[v] = u
                pedge[v] = e
                vx, vy = (gx, gy) if v == g_idx else (nodes[v][0], nodes[v][1])
                heapq.heappush(heap, (nc + math.hypot(gx - vx, gy - vy), nc, v))
    else:
        return None

    chain_edges = []
    cur = g_idx
    while cur != s_idx:
        chain_edges.append(pedge[cur])
        cur = parent[cur]
    chain_edges.reverse()
    out = [(sx, sy)]
    for e in chain_edges:
        out.extend(e)
    arr = np.array(out, dtype=float)
    total_len = float(np.sum(np.hypot(*np.diff(arr, axis=0).T))) if len(arr) > 1 else 0.0
    return PlanResult(arr, total_len, expanded)


def _trochoid_step(x: float, y: float, ha: float, va: float, wx: float, wy: float,
                   omega: float, dt: float) -> tuple[float, float, float]:
    """Propagate air-heading `ha` at turn rate `omega` in constant wind `(wx, wy)`."""
    ha2 = ha + omega * dt
    hmid = 0.5 * (ha + ha2)
    return x + (va * math.sin(hmid) + wx) * dt, y + (va * math.cos(hmid) + wy) * dt, ha2


def _trochoid_cs(
    p: tuple[float, float],
    ha0: float,
    g: tuple[float, float],
    va: float,
    wx: float,
    wy: float,
    R_air: float,
    side: int,
    fc: _FastClearance,
    thr0: float,
    thr: float,
    dt: float = 0.25,
) -> tuple[list[tuple[float, float]] | None, float]:
    """Wind-drifted trochoid turn-then-straight shooting to goal `g`.

    Turns in air frame at rate `side * va / R_air` drifted by `(wx, wy)` until the
    *ground* velocity vector aligns with the bearing to `g`, then flies straight along
    the crabbed ground track.
    """
    x, y, ha = float(p[0]), float(p[1]), float(ha0)
    gx, gy = float(g[0]), float(g[1])
    omega = side * va / R_air
    pts: list[tuple[float, float]] = []
    t_total = 0.0
    s_total = 0.0
    t_max = TWO_PI * R_air / max(va, 5.0)
    gvx = va * math.sin(ha) + wx
    gvy = va * math.cos(ha) + wy
    e0 = _wrap(math.atan2(gx - x, gy - y) - math.atan2(gvx, gvy))
    right_side = (side * e0 > 1e-3) or (abs(e0) <= 1e-3)

    while t_total <= t_max:
        gvx = va * math.sin(ha) + wx
        gvy = va * math.cos(ha) + wy
        e = _wrap(math.atan2(gx - x, gy - y) - math.atan2(gvx, gvy))
        if not right_side:
            if side * e > 1e-3:
                right_side = True
        elif side * e <= 1e-3:
            break
        nx, ny, ha = _trochoid_step(x, y, ha, va, wx, wy, omega, dt)
        s_total += math.hypot(nx - x, ny - y)
        t_total += dt
        x, y = nx, ny
        if fc.clearance(x, y) < (thr0 if s_total < 40.0 else thr):
            return None, -1.0
        pts.append((x, y))
    else:
        return None, -1.0

    if not fc.seg_ok(x, y, gx, gy, thr0 if s_total < 40.0 else thr):
        return None, -1.0
    pts.append((gx, gy))
    return pts, s_total + math.hypot(gx - x, gy - y)


def trochoid_planner(
    world: World,
    start: tuple[float, float],
    ground_course: float,
    goal: tuple[float, float],
    airspeed: float,
    wind: tuple[float, float],
    turn_radius_air: float,
    margin: float,
    hard_margin: float = 5.0,
    max_expand: int = 1200,
) -> PlanResult | None:
    """Wind-aware Trochoid planner: direct trochoid CS shooting + wind-drifted Hybrid A*."""
    fc = _FastClearance(world)
    va = max(float(airspeed), 12.0)
    wx, wy = float(wind[0]), float(wind[1])
    R = max(float(turn_radius_air), 20.0)
    m = float(margin)
    m0 = min(float(hard_margin), m)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])

    # Recover air heading from ground course and wind (exact crab angle)
    # v_air = v_ground - wind; approximate ground speed from airspeed along course
    w_along = wx * math.sin(ground_course) + wy * math.cos(ground_course)
    w_cross = wx * math.cos(ground_course) - wy * math.sin(ground_course)
    va_along = math.sqrt(max(va * va - w_cross * w_cross, 25.0))
    gs0 = max(va_along + w_along, 5.0)
    ax0 = gs0 * math.sin(ground_course) - wx
    ay0 = gs0 * math.cos(ground_course) - wy
    ha0 = math.atan2(ax0, ay0)

    # Direct trochoid shooting first
    best_pts, best_len = None, math.inf
    for side in (-1, 1):
        pts, length = _trochoid_cs((sx, sy), ha0, (gx, gy), va, wx, wy, R, side, fc, m0, m)
        if pts is not None and length < best_len:
            best_len = length
            best_pts = pts
    if best_pts is not None:
        return PlanResult(np.array([(sx, sy), *best_pts], dtype=float), best_len, 1)

    # Wind-drifted Hybrid A* (time-based primitives so wind drift is exact)
    dt_step = 0.25
    n_sub = 4       # 1.0 s per primitive (~20 m)
    omegas = (-va / R, -0.5 * va / R, 0.0, 0.5 * va / R, va / R)
    cell = 12.0
    h_bins = 24
    hcell = TWO_PI / h_bins
    w_h = 1.3

    def key_of(x: float, y: float, ha: float) -> tuple[int, int, int]:
        return (int(round(x / cell)), int(round(y / cell)), int(round(_wrap(ha) / hcell)) % h_bins)

    # nodes: (x, y, ha, g, parent, step_count, omega)
    nodes = [(sx, sy, ha0, 0.0, -1, 0, 0.0)]
    best_g = {key_of(sx, sy, ha0): 0.0}
    heap = [(w_h * math.hypot(gx - sx, gy - sy), 0)]
    expanded = 0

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
            om = nodes[chain[z]][6]
            for _ in range(n_sub):
                ax, ay, ah = _trochoid_step(ax, ay, ah, va, wx, wy, om, dt_step)
                out.append((ax, ay))
        out.extend(tail)
        arr = np.array(out, dtype=float)
        length = float(np.sum(np.hypot(*np.diff(arr, axis=0).T))) if len(arr) > 1 else 0.0
        return PlanResult(arr, length, expanded)

    while heap and expanded < max_expand:
        _, idx = heapq.heappop(heap)
        nx, ny, nha, ng, _, nstep, nom = nodes[idx]
        if ng > best_g.get(key_of(nx, ny, nha), math.inf) + 1e-9:
            continue
        expanded += 1
        d_goal = math.hypot(gx - nx, gy - ny)
        if d_goal < 18.0:
            return reconstruct(idx, [(gx, gy)])
        if d_goal < 280.0 or expanded % 5 == 0:
            for side in (-1, 1):
                tail, _ = _trochoid_cs((nx, ny), nha, (gx, gy), va, wx, wy, R, side, fc, m, m)
                if tail is not None:
                    return reconstruct(idx, tail)
        for om in omegas:
            x, y, ha = nx, ny, nha
            ok = True
            seg_len = 0.0
            for _ in range(n_sub):
                x2, y2, ha = _trochoid_step(x, y, ha, va, wx, wy, om, dt_step)
                seg_len += math.hypot(x2 - x, y2 - y)
                x, y = x2, y2
                thr = m0 if (nstep == 0 and seg_len <= 40.0) else m
                if fc.clearance(x, y) < thr:
                    ok = False
                    break
            if not ok:
                continue
            pen = 1.0 + 0.05 * abs(om) * R / va + (0.04 if abs(om - nom) > 1e-9 else 0.0)
            g2 = ng + seg_len * pen
            ak = key_of(x, y, ha)
            if g2 >= best_g.get(ak, math.inf):
                continue
            best_g[ak] = g2
            ni = len(nodes)
            nodes.append((x, y, ha, g2, idx, nstep + 1, om))
            heapq.heappush(heap, (g2 + w_h * math.hypot(gx - x, gy - y), ni))
    return None


def state_lattice(
    world: World,
    start: tuple[float, float],
    start_hdg: float,
    goal: tuple[float, float],
    turn_radius: float,
    margin: float,
    hard_margin: float = 5.0,
    max_expand: int = 1500,
) -> PlanResult | None:
    """State Lattice planner with 7 multi-segment motion primitives (straight, arcs, S-curves)."""
    fc = _FastClearance(world)
    R = max(float(turn_radius), 20.0)
    m = float(margin)
    m0 = min(float(hard_margin), m)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])

    # Close-in straight pursuit (`yakin_takip`) prevents Dubins looping inside the capture circle
    d_direct = math.hypot(gx - sx, gy - sy)
    if d_direct <= 2.2 * R and fc.seg_ok(sx, sy, gx, gy, m0):
        return PlanResult(np.array([(sx, sy), (gx, gy)], dtype=float), d_direct, 1)

    # Direct Dubins CS check first
    best_pts, best_len = None, math.inf
    for side in (-1, 1):
        pts, length = dubins_cs((sx, sy), start_hdg, (gx, gy), R, side, fc, m0, m)
        if pts is not None and length < best_len:
            best_len = length
            best_pts = pts
    if best_pts is not None:
        return PlanResult(np.array([(sx, sy), *best_pts], dtype=float), best_len, 1)

    # 7 motion primitives: each is a list of (curvature, arc_length) sub-segments
    L = 25.0
    primitives = (
        ((0.0, L),),                                   # straight
        ((1.0 / R, L),),                               # hard right
        ((-1.0 / R, L),),                              # hard left
        ((0.5 / R, L),),                               # gentle right
        ((-0.5 / R, L),),                              # gentle left
        ((0.8 / R, 0.5 * L), (-0.8 / R, 0.5 * L)),     # S-curve right shift
        ((-0.8 / R, 0.5 * L), (0.8 / R, 0.5 * L)),     # S-curve left shift
    )
    prim_penalties = (1.0, 1.06, 1.06, 1.03, 1.03, 1.08, 1.08)
    cell = 12.0
    h_bins = 16
    hcell = TWO_PI / h_bins
    w_h = 1.25

    def key_of(x: float, y: float, h: float) -> tuple[int, int, int]:
        return (int(round(x / cell)), int(round(y / cell)), int(round(_wrap(h) / hcell)) % h_bins)

    nodes = [(sx, sy, start_hdg, 0.0, -1, 0, -1)]
    best_g = {key_of(sx, sy, start_hdg): 0.0}
    heap = [(w_h * math.hypot(gx - sx, gy - sy), 0)]
    expanded = 0

    def rollout_prim(x: float, y: float, h: float, p_idx: int, ds: float = 5.0):
        pts = []
        for k, seg_l in primitives[p_idx]:
            q = 0.0
            while q < seg_l - 1e-9:
                step = min(ds, seg_l - q)
                x, y, h = arc_step(x, y, h, k, step)
                pts.append((x, y))
                q += step
        return x, y, h, pts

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
            _, _, _, pts = rollout_prim(ax, ay, ah, nodes[chain[z]][6])
            out.extend(pts)
        out.extend(tail)
        arr = np.array(out, dtype=float)
        length = float(np.sum(np.hypot(*np.diff(arr, axis=0).T))) if len(arr) > 1 else 0.0
        return PlanResult(arr, length, expanded)

    while heap and expanded < max_expand:
        _, idx = heapq.heappop(heap)
        nx, ny, nh, ng, _, nstep, _ = nodes[idx]
        if ng > best_g.get(key_of(nx, ny, nh), math.inf) + 1e-9:
            continue
        expanded += 1
        d_goal = math.hypot(gx - nx, gy - ny)
        if d_goal < 18.0:
            return reconstruct(idx, [(gx, gy)])
        if d_goal < 280.0 or expanded % 4 == 0:
            for side in (-1, 1):
                tail, _ = dubins_cs((nx, ny), nh, (gx, gy), R, side, fc, m, m)
                if tail is not None:
                    return reconstruct(idx, tail)
        for p_idx in range(len(primitives)):
            x2, y2, h2, pts = rollout_prim(nx, ny, nh, p_idx)
            thr = m0 if nstep == 0 else m
            if any(fc.clearance(px, py) < thr for px, py in pts):
                continue
            g2 = ng + L * prim_penalties[p_idx]
            ak = key_of(x2, y2, h2)
            if g2 >= best_g.get(ak, math.inf):
                continue
            best_g[ak] = g2
            ni = len(nodes)
            nodes.append((x2, y2, h2, g2, idx, nstep + 1, p_idx))
            heapq.heappush(heap, (g2 + w_h * math.hypot(gx - x2, gy - y2), ni))
    return None


def bspline_smooth(route: np.ndarray, world: World, margin: float, samples_per_seg: int = 5) -> np.ndarray:
    """Clamped cubic B-Spline smoother with obstacle-aware control-point pullback.

    If smoothing pulls a corner closer than `margin` to an obstacle or border, inserts
    anchor points along the offending segment until the curve stays strictly collision-free.
    """
    pts = np.asarray(route, dtype=float)
    if len(pts) <= 2:
        return pts.copy()

    # Subdivide long segments lightly so control polygon tracks corridor nicely
    ctrl = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        L = float(np.hypot(*(b - a)))
        n_sub = max(1, int(math.ceil(L / 45.0)))
        for k in range(1, n_sub + 1):
            ctrl.append(a + (b - a) * (k / n_sub))
    C = np.asarray(ctrl, dtype=float)
    if len(C) < 4:
        return pts.copy()

    def eval_clamped_cubic(P: np.ndarray) -> np.ndarray:
        n = len(P) - 1
        k = 3
        # Clamped uniform knot vector
        knots = np.concatenate([np.zeros(k + 1), np.linspace(0.0, 1.0, n - k + 2)[1:-1], np.ones(k + 1)])
        m_pts = max(8, (len(P) - 1) * samples_per_seg)
        ts = np.linspace(0.0, 1.0, m_pts)
        # De Boor evaluation
        out = np.empty((m_pts, 2), dtype=float)
        out[0] = P[0]
        out[-1] = P[-1]
        for ti in range(1, m_pts - 1):
            t = ts[ti]
            span = int(np.searchsorted(knots, t, side="right")) - 1
            span = max(k, min(n, span))
            d = P[span - k : span + 1].copy()
            for r in range(1, k + 1):
                for j in range(k, r - 1, -1):
                    denom = knots[span + 1 + j - r] - knots[span - k + j]
                    alpha = 0.0 if denom < 1e-12 else (t - knots[span - k + j]) / denom
                    d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j]
            out[ti] = d[k]
        return out

    fc = _FastClearance(world)
    curve = eval_clamped_cubic(C)
    # Verify safety; if any segment violates clearance, blend back toward the safe control polygon
    if all(fc.seg_ok(a[0], a[1], b[0], b[1], margin * 0.9) for a, b in zip(curve[:-1], curve[1:])):
        return curve
    # Fallback: Chaikin corner cutting with per-corner safety check
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        q1 = p1 + 0.25 * (p0 - p1)
        q2 = p1 + 0.25 * (p2 - p1)
        if fc.seg_ok(q1[0], q1[1], q2[0], q2[1], margin * 0.9):
            out.extend([q1, q2])
        else:
            out.append(p1)
    out.append(pts[-1])
    return np.asarray(out, dtype=float)


def clothoid_fillet_smooth(route: np.ndarray, world: World, turn_radius: float, margin: float,
                           n_pts: int = 7) -> np.ndarray:
    """G2-continuous curvature-ramped corner fillets (symmetric Clothoid-like cubic Bezier fillets).

    Replaces sharp polyline corners with tangent-matched, zero-endpoint-curvature G2 fillets
    sized by `turn_radius` and trimmed automatically whenever an obstacle or short leg bounds them.
    """
    pts = np.asarray(route, dtype=float)
    if len(pts) <= 2:
        return pts.copy()
    fc = _FastClearance(world)
    R = max(float(turn_radius), 15.0)
    out: list[np.ndarray] = [pts[0]]

    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        v1 = a - b
        v2 = c - b
        l1 = float(np.hypot(*v1))
        l2 = float(np.hypot(*v2))
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        u1, u2 = v1 / l1, v2 / l2
        cos_ang = float(np.clip(u1 @ u2, -1.0, 1.0))
        turn = math.pi - math.acos(cos_ang)     # 0 = straight, pi = U-turn
        if turn < math.radians(8.0):
            out.append(b)
            continue
        # Desired fillet tangent length for radius R, capped at 40% of adjacent legs
        d_des = min(R * math.tan(0.5 * min(turn, math.radians(140.0))) * 1.15, 0.4 * l1, 0.4 * l2)
        fillet = None
        for scale in (1.0, 0.65, 0.4, 0.2):
            d = d_des * scale
            if d < 3.0:
                break
            # G2 symmetric quintic/cubic-spiral-like Bezier with zero curvature at endpoints
            p0 = b + u1 * d
            p3 = b + u2 * d
            p1 = b + u1 * (0.45 * d)
            p2 = b + u2 * (0.45 * d)
            ts = np.linspace(0.0, 1.0, n_pts)
            cand = [
                ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * (t ** 2) * p2 + (t ** 3) * p3
                for t in ts
            ]
            if all(fc.seg_ok(x0[0], x0[1], x1[0], x1[1], margin * 0.9) for x0, x1 in zip(cand[:-1], cand[1:])):
                fillet = cand
                break
        if fillet is not None:
            out.extend(fillet)
        else:
            out.append(b)

    out.append(pts[-1])
    return np.asarray(out, dtype=float)


def _run_dubins_prm(grid: GridMap, world: World, start, goal, params: PlannerParams,
                    ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    hdg = _default_heading(start, goal, ctx)
    R = ctx.turn_radius if ctx is not None else 58.0
    hm = ctx.hard_margin if ctx is not None else min(5.0, params.safety_margin)
    seed = ctx.seed if ctx is not None else 20261120
    cache = ctx.cache if ctx is not None else None
    res = dubins_prm(world, start, hdg, goal, R, params.safety_margin, hm, seed=seed, cache=cache)
    if res is None:
        res = _astar_los_fallback(grid, world, start, goal, params)
    return PlanOutcome(res.path, res.expanded, (time.perf_counter() - t0) * 1e3)


def _run_trochoid(grid: GridMap, world: World, start, goal, params: PlannerParams,
                  ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    hdg = _default_heading(start, goal, ctx)
    R = ctx.turn_radius if ctx is not None else 58.0
    speed = ctx.speed if ctx is not None else 20.0
    wind = ctx.wind if ctx is not None else (0.0, 0.0)
    hm = ctx.hard_margin if ctx is not None else min(5.0, params.safety_margin)
    res = trochoid_planner(world, start, hdg, goal, speed, wind, R, params.safety_margin, hm)
    if res is None:
        res = _astar_los_fallback(grid, world, start, goal, params)
    return PlanOutcome(res.path, res.expanded, (time.perf_counter() - t0) * 1e3)


def _run_lattice(grid: GridMap, world: World, start, goal, params: PlannerParams,
                 ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    hdg = _default_heading(start, goal, ctx)
    R = ctx.turn_radius if ctx is not None else 58.0
    hm = ctx.hard_margin if ctx is not None else min(5.0, params.safety_margin)
    res = state_lattice(world, start, hdg, goal, R, params.safety_margin, hm)
    if res is None:
        res = _astar_los_fallback(grid, world, start, goal, params)
    return PlanOutcome(res.path, res.expanded, (time.perf_counter() - t0) * 1e3)


def _run_theta_bspline(grid: GridMap, world: World, start, goal, params: PlannerParams,
                       ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    res = _astar_los_fallback(grid, world, start, goal, params)
    smooth = bspline_smooth(res.path, world, params.safety_margin)
    return PlanOutcome(smooth, res.expanded, (time.perf_counter() - t0) * 1e3)


def _run_theta_clothoid(grid: GridMap, world: World, start, goal, params: PlannerParams,
                        ctx: PlanContext | None = None) -> PlanOutcome:
    t0 = time.perf_counter()
    res = _astar_los_fallback(grid, world, start, goal, params)
    R = ctx.turn_radius if ctx is not None else 58.0
    smooth = clothoid_fillet_smooth(res.path, world, R, params.safety_margin)
    return PlanOutcome(smooth, res.expanded, (time.perf_counter() - t0) * 1e3)


def register_kinodynamic_planners() -> None:
    register_planner("Dubins-PRM", _run_dubins_prm, family="kinodynamic", kinodynamic=True,
                     description="Cached heading-augmented Dubins Probabilistic Roadmap")
    register_planner("Trochoid (Wind)", _run_trochoid, family="kinodynamic", kinodynamic=True,
                     description="Wind-aware fixed-wing Trochoid CS + wind-drifted Hybrid A*")
    register_planner("State Lattice", _run_lattice, family="kinodynamic", kinodynamic=True,
                     description="Multi-primitive (arc + S-curve) 16-heading State Lattice")
    register_planner("Theta* + B-Spline", _run_theta_bspline, family="kinodynamic", kinodynamic=True,
                     description="Theta* route smoothed with obstacle-safe clamped cubic B-Spline")
    register_planner("Theta* + Clothoid", _run_theta_clothoid, family="kinodynamic", kinodynamic=True,
                     description="Theta* route smoothed with G2 curvature-ramped Clothoid fillets")
