"""Competition (Savasan IHA v1.4) GUIDED-layer benchmark and optional C++ (`libhss_capi`) bridge.

Runs `navigator.Navigator` in closed loop with `guided.GuidedPlane` over polygon arenas
with circular HSS no-fly zones, wind, and moving opponents — matching the evaluation
structure of `Celebi-UAV/HSS` (`hss_new` branch).
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import ApproachParams, GuidanceParams, TargetParams, VehicleParams
from .guided import GuidedPlane
from .navigator import NavCommand, NavParams, Navigator, yarisma_ayari
from .target import MovingTarget, approach_speed
from .vehicle import VehicleState
from .world import Obstacle, World, points_in_polygon, points_polygon_distance


@dataclass(frozen=True)
class CompetitionScenario:
    """Polygon arena, HSS no-fly zones, opponent trajectory, start state, and wind."""

    polygon: np.ndarray                        # (M, 2)
    zones: np.ndarray                          # (K, 3) rows (x, y, r)
    start: VehicleState
    target: MovingTarget
    wind: tuple[float, float] = (0.0, 0.0)
    t_max: float = 180.0
    name: str = "competition"


@dataclass(frozen=True)
class CompetitionMetrics:
    """Savasan IHA v1.4 style flight metrics for GUIDED-layer comparisons."""

    method: str
    hss_time_s: float
    out_time_s: float
    max_out_streak_s: float
    hss_clean: bool
    border_clean: bool
    disqualified: bool
    clean: bool
    locks: int
    penalty: float
    score: float
    guard_per_min: float
    guard_share: float
    plan_ms_mean: float
    plan_ms_max: float
    fallback_rate: float
    min_clearance: float

    def as_dict(self) -> dict:
        return asdict(self)


def make_competition_scenario(
    seed: int,
    n_zones: int = 5,
    wind_speed: float = 5.0,
    target_speed: float = 17.0,
    t_max: float = 120.0,
) -> CompetitionScenario:
    """Reproducible polygon competition arena (~1200x1000 m) with 5 HSS zones and a moving opponent."""
    rng = np.random.default_rng(seed + 50_000)
    # Realistic 6-vertex competition polygon
    poly = np.array([
        [0.0, 120.0],
        [220.0, 0.0],
        [1080.0, 40.0],
        [1200.0, 620.0],
        [940.0, 980.0],
        [100.0, 900.0],
    ], dtype=float)
    x0, y0 = poly[:, 0].min(), poly[:, 1].min()
    x1, y1 = poly[:, 0].max(), poly[:, 1].max()

    start_xy = np.array([250.0, 220.0])
    zones: list[tuple[float, float, float]] = []
    tries = 0
    while len(zones) < n_zones and tries < 5000:
        tries += 1
        r = float(rng.uniform(40.0, 75.0))
        x = float(rng.uniform(x0 + r + 80.0, x1 - r - 80.0))
        y = float(rng.uniform(y0 + r + 80.0, y1 - r - 80.0))
        pt = np.array([[x, y]])
        if not points_in_polygon(pt, poly)[0]:
            continue
        if float(points_polygon_distance(pt, poly)[0]) < r + 40.0:
            continue
        if math.hypot(x - start_xy[0], y - start_xy[1]) < r + 130.0:
            continue
        if any(math.hypot(x - zx, y - zy) < r + zr + 60.0 for zx, zy, zr in zones):
            continue
        zones.append((x, y, r))

    zones_arr = np.array(zones, dtype=float).reshape(-1, 3)
    for _ in range(500):
        tx = float(rng.uniform(x0 + 200.0, x1 - 200.0))
        ty = float(rng.uniform(y0 + 200.0, y1 - 200.0))
        if math.hypot(tx - start_xy[0], ty - start_xy[1]) >= 350.0 and points_in_polygon(np.array([[tx, ty]]), poly)[0]:
            break
    hdg_deg = float(rng.uniform(0.0, 360.0))
    tp = TargetParams(speed=target_speed, mode="line", turn_radius=80.0, wall_margin=160.0)
    tgt = MovingTarget(tp, (x0, y0, x1, y1), start=(tx, ty), heading_deg=hdg_deg)
    wind_from = math.radians(float(rng.uniform(0.0, 360.0)))
    wind = (-wind_speed * math.sin(wind_from), -wind_speed * math.cos(wind_from))
    t0_pos, _ = tgt.state(0.0)
    psi0 = math.atan2(t0_pos[0] - start_xy[0], t0_pos[1] - start_xy[1])
    return CompetitionScenario(
        polygon=poly,
        zones=zones_arr,
        start=VehicleState(float(start_xy[0]), float(start_xy[1]), psi0, 20.0),
        target=tgt,
        wind=wind,
        t_max=t_max,
        name=f"yarisma-{seed}",
    )


def simulate_guided(
    scenario: CompetitionScenario,
    params: NavParams | None = None,
    method_name: str | None = None,
    veh: VehicleParams | None = None,
    gp: GuidanceParams | None = None,
    nav_rate_hz: float = 5.0,
    dt: float = 0.05,
    lock_dist: float = 60.0,
    lock_angle_deg: float = 30.0,
    lock_hold_s: float = 4.0,
) -> CompetitionMetrics:
    """Closed-loop 5 Hz GUIDED flight with `GuidedPlane` + `navigator.Navigator`."""
    p = params or yarisma_ayari()
    veh = veh or VehicleParams(roll_max_deg=p.roll_max_deg)
    gp = gp or GuidanceParams(l1_period=p.l1_period, l1_damping=p.l1_damping)
    app = ApproachParams(d_follow=p.d_follow)
    name = method_name or (p.planner_name or f"plan_mode={p.plan_mode}")

    nav = Navigator(scenario.polygon, p)
    nav.set_zones(scenario.zones)
    plane = GuidedPlane(veh, gp, loiter_radius=p.loiter_radius)

    s = scenario.start
    wind = np.asarray(scenario.wind, dtype=float)
    nav_every = max(1, int(round(1.0 / (nav_rate_hz * dt))))
    n_steps = int(round(scenario.t_max / dt))

    hss_time = 0.0
    out_time = 0.0
    cur_out_streak = 0.0
    max_out_streak = 0.0
    min_clr = math.inf

    locks = 0
    lock_streak = 0.0
    guard_entries = 0
    guard_ticks = 0
    prev_guard = False
    plan_ms: list[float] = []
    replans_total = 0
    fallbacks = 0
    v_cmd = veh.v_cruise

    for k in range(n_steps):
        t = k * dt
        tp, tv = scenario.target.state(t)
        gv = s.ground_velocity(wind)
        gs = max(float(np.hypot(*gv)), 1.0)
        course = math.atan2(gv[0], gv[1])

        if k % nav_every == 0:
            cmd: NavCommand = nav.update(t, s.pos, math.degrees(course), gs, tp, tv, wind=wind)
            plane.command(cmd.point)
            plan_ms.append(cmd.plan_ms)
            if cmd.replanned:
                replans_total += 1
                if "fallback" in cmd.planner_used:
                    fallbacks += 1
            is_guard = cmd.status == "guard"
            if is_guard and not prev_guard:
                guard_entries += 1
            prev_guard = is_guard
            # Speed command
            d_vec = tp - s.pos
            d = float(np.hypot(*d_vec))
            v_des = approach_speed(d, float(np.hypot(*tv)), veh, app)
            v_cmd = float(np.clip(v_des - float(wind @ (d_vec / max(d, 1e-6))), veh.v_stall, veh.v_max))
            if cmd.speed_limit is not None:
                v_cmd = min(v_cmd, cmd.speed_limit)

        if prev_guard:
            guard_ticks += 1

        # Physical zone and border checks
        z_clr = float(nav.zone_clearance(s.pos)[0])
        b_clr = float(nav.border_clearance(s.pos)[0])
        min_clr = min(min_clr, z_clr, b_clr)
        if z_clr < 0.0:
            hss_time += dt
        if b_clr < 0.0:
            out_time += dt
            cur_out_streak += dt
            max_out_streak = max(max_out_streak, cur_out_streak)
        else:
            cur_out_streak = 0.0

        # Proxy lock criterion: within 60 m and target within +-30 deg of nose for 4 s
        d_vec = tp - s.pos
        d = float(np.hypot(*d_vec))
        brg_err = abs((math.atan2(d_vec[0], d_vec[1]) - s.psi + math.pi) % (2.0 * math.pi) - math.pi)
        if d <= lock_dist and brg_err <= math.radians(lock_angle_deg) and z_clr >= 0.0 and b_clr >= 0.0:
            lock_streak += dt
            if lock_streak >= lock_hold_s:
                locks += 1
                lock_streak = 0.0
        else:
            lock_streak = 0.0

        s = plane.step(s, v_cmd, wind, dt)

    disqualified = (hss_time > 30.0) or (max_out_streak > 10.0)
    # Savasan IHA v1.4 style penalty/score approximation
    penalty = 5.0 * hss_time + 5.0 * out_time + (75.0 if disqualified else 0.0)
    score = 100.0 * locks - penalty
    minutes = max(scenario.t_max / 60.0, 1e-6)
    ms_arr = np.array(plan_ms, dtype=float) if plan_ms else np.zeros(1)
    return CompetitionMetrics(
        method=name,
        hss_time_s=hss_time,
        out_time_s=out_time,
        max_out_streak_s=max_out_streak,
        hss_clean=hss_time == 0.0,
        border_clean=out_time == 0.0,
        disqualified=disqualified,
        clean=(hss_time == 0.0 and out_time == 0.0),
        locks=locks,
        penalty=penalty,
        score=score,
        guard_per_min=guard_entries / minutes,
        guard_share=guard_ticks / max(n_steps, 1),
        plan_ms_mean=float(ms_arr.mean()),
        plan_ms_max=float(ms_arr.max()),
        fallback_rate=fallbacks / max(replans_total, 1),
        min_clearance=min_clr,
    )


def summarize_competition(rows: dict[str, list[CompetitionMetrics]]) -> dict[str, dict]:
    """Aggregate competition metrics across scenarios (matches `hss/kiyas.py` columns)."""
    out = {}
    for name, ms in rows.items():
        n = max(len(ms), 1)
        out[name] = dict(
            runs=len(ms),
            hss_clean_pct=100.0 * sum(m.hss_clean for m in ms) / n,
            border_clean_pct=100.0 * sum(m.border_clean for m in ms) / n,
            no_dq_pct=100.0 * sum(not m.disqualified for m in ms) / n,
            clean_pct=100.0 * sum(m.clean for m in ms) / n,
            hss_time_mean=float(np.mean([m.hss_time_s for m in ms])) if ms else 0.0,
            out_time_mean=float(np.mean([m.out_time_s for m in ms])) if ms else 0.0,
            locks_mean=float(np.mean([m.locks for m in ms])) if ms else 0.0,
            score_mean=float(np.mean([m.score for m in ms])) if ms else 0.0,
            guard_per_min=float(np.mean([m.guard_per_min for m in ms])) if ms else 0.0,
            plan_ms_mean=float(np.mean([m.plan_ms_mean for m in ms])) if ms else 0.0,
            fallback_pct=100.0 * float(np.mean([m.fallback_rate for m in ms])) if ms else 0.0,
        )
    return out


# ------------------------------------------------------------------ Optional C++ (`libhss_capi`) ctypes bridge
_NAV_FIELDS = (
    "grid_res", "margin", "hard_margin", "roll_max_deg", "roll_tau", "roll_rate_max_deg",
    "l1_period", "l1_damping", "loiter_radius", "carrot", "cmd_distance", "replan_period",
    "switch_gain", "turn_cost", "guard_horizon", "slow_speed", "escape_horizon", "d_follow",
    "lead_tau", "use_heading_start", "use_stickiness", "use_guard", "use_carrot",
    "fallback_maxmin", "fallback_horizon", "fallback_hold", "area_return", "return_depth",
    "guard_hyst", "guard_min_hold", "guard_keep", "guard_aday", "plan_mode",
)
_STATUS_NAMES = ("route", "guard", "escape", "hold")


class HssCppBridge:
    """Optional ctypes wrapper around `Celebi-UAV/HSS` `libhss_capi.so` / `hss_capi.dll`."""

    def __init__(self, lib_path: str | Path):
        path = Path(lib_path)
        if not path.exists():
            raise FileNotFoundError(f"libhss_capi shared library not found at {path}")
        lib = ctypes.CDLL(str(path))
        dp = ctypes.POINTER(ctypes.c_double)
        lib.hss_nav_new.argtypes = [dp, ctypes.c_int, dp, ctypes.c_int]
        lib.hss_nav_new.restype = ctypes.c_void_p
        lib.hss_nav_free.argtypes = [ctypes.c_void_p]
        lib.hss_nav_free.restype = None
        lib.hss_nav_set_zones.argtypes = [ctypes.c_void_p, dp, ctypes.c_int]
        lib.hss_nav_set_zones.restype = ctypes.c_int
        lib.hss_nav_update.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, dp,
        ]
        lib.hss_nav_update.restype = ctypes.c_int
        self._lib = lib

    @classmethod
    def try_load(cls, candidates: list[str | Path] | None = None) -> "HssCppBridge | None":
        paths = candidates or [
            Path("libhss_capi.so"),
            Path("hss_capi.dll"),
            Path("cpp/build/libhss_capi.so"),
            Path("cpp/build/hss_capi.dll"),
        ]
        for p in paths:
            if Path(p).exists():
                return cls(p)
        return None

    def create_navigator(self, polygon, params: NavParams | None = None) -> "_CppNavigator":
        return _CppNavigator(self._lib, polygon, params or NavParams())


class _CppNavigator:
    def __init__(self, lib, polygon, params: NavParams):
        self._lib = lib
        poly = np.ascontiguousarray(polygon, dtype=np.float64).reshape(-1, 2)
        pvec = np.ascontiguousarray([float(getattr(params, f)) for f in _NAV_FIELDS], dtype=np.float64)
        self._h = lib.hss_nav_new(
            poly.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(poly),
            pvec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(pvec),
        )

    def set_zones(self, zones) -> bool:
        z = np.ascontiguousarray(zones, dtype=np.float64).reshape(-1, 3)
        return bool(self._lib.hss_nav_set_zones(
            self._h, z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(z),
        ))

    def update(self, t: float, pos, course_deg: float, speed: float, target, target_vel=None, wind=None):
        out = np.zeros(4, dtype=np.float64)
        hv = 1 if target_vel is not None else 0
        vx, vy = (float(target_vel[0]), float(target_vel[1])) if hv else (0.0, 0.0)
        hw = 1 if wind is not None else 0
        wx, wy = (float(wind[0]), float(wind[1])) if hw else (0.0, 0.0)
        st = self._lib.hss_nav_update(
            self._h, float(t), float(pos[0]), float(pos[1]), float(course_deg), float(speed),
            float(target[0]), float(target[1]), hv, vx, vy, hw, wx, wy,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return dict(
            point=out[:2].copy(),
            speed_limit=None if math.isnan(out[2]) else float(out[2]),
            plan_ms=float(out[3]),
            status=_STATUS_NAMES[st] if 0 <= st < 4 else "hold",
        )

    def close(self) -> None:
        if getattr(self, "_h", None):
            self._lib.hss_nav_free(self._h)
            self._h = None

    def __del__(self):
        self.close()
