"""Reactive / optimization-based steering controllers and safety filters (CBF & Hysteresis guards).

Reactive controllers (no global route; direct bank commands, registered in `REACTIVE_METHODS`):
- `VFH+`: Vector Field Histogram+ (Ulrich & Borenstein) with fixed-wing turn-radius masking
- `Fixed-Wing DWA`: Dynamic Window Approach over admissible bank-angle rollouts
- `Lyapunov VFG`: Smooth Lyapunov vector field + circular limit-cycle obstacle avoidance
- `MPPI`: Model Predictive Path Integral Control (vectorized NumPy rollouts, seeded)

Safety filters (guard modes selectable in `navcore.Navigator(..., guard_mode=...)`):
- `"rollout"`: classic `ZoneGuard` (`safety.py`)
- `"hyst"`: `HystGuard` (`hss_new`-style hysteresis guard with minimum hold + release margin)
- `"cbf"`: `CbfGuard` (exact 1D Control Barrier Function QP safety filter for fixed-wing turn rate)
"""

from __future__ import annotations

import math

import numpy as np

from .config import G, VehicleParams
from .safety import ZoneGuard, path_clearance, rollout


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _wrap_arr(a: np.ndarray) -> np.ndarray:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class _ReactiveBase:
    """Common interface matching `PotentialField` so `navcore` handles all reactive methods identically."""

    def __init__(self, veh: VehicleParams, margin: float, bounds):
        self.veh = veh
        self.margin = float(margin)
        self.bounds = bounds

    def roll_command(self, s, ground_vel, aim, C: np.ndarray, R: np.ndarray,
                     wind=(0.0, 0.0)) -> float:
        raise NotImplementedError

    def streamline(self, pos, aim, course: float, C: np.ndarray, R: np.ndarray,
                   length: float = 180.0, step: float = 10.0, v: float | None = None) -> np.ndarray:
        """Short predicted trajectory snippet for display."""
        v_use = self.veh.v_cruise if v is None else max(float(v), self.veh.v_stall)
        pos = np.asarray(pos, dtype=float)
        aim = np.asarray(aim, dtype=float)
        # Lightweight 2-point heading arrow or rollout
        pts = [pos.copy()]
        x, y, psi = float(pos[0]), float(pos[1]), float(course)
        dt = step / max(v_use, 5.0)
        for _ in range(int(length / step)):
            if math.hypot(aim[0] - x, aim[1] - y) < step:
                break

            class _Tmp:
                pass

            st = _Tmp()
            st.x, st.y, st.psi, st.phi, st.v, st.pos = x, y, psi, 0.0, v_use, np.array([x, y])
            gv = np.array([v_use * math.sin(psi), v_use * math.cos(psi)])
            phi = self.roll_command(st, gv, aim, C, R, (0.0, 0.0))
            psi += G * math.tan(phi) / v_use * dt
            x += v_use * math.sin(psi) * dt
            y += v_use * math.cos(psi) * dt
            pts.append(np.array([x, y]))
        return np.asarray(pts, dtype=float)


class VFHPlusController(_ReactiveBase):
    """Vector Field Histogram+ (Ulrich & Borenstein) with fixed-wing turn-circle masking."""

    def __init__(self, veh: VehicleParams, margin: float, bounds, n_sectors: int = 72):
        super().__init__(veh, margin, bounds)
        self.n_sectors = n_sectors
        self.sector_angles = np.linspace(-math.pi, math.pi, n_sectors, endpoint=False)
        self._prev_want: float | None = None

    def roll_command(self, s, ground_vel, aim, C: np.ndarray, R: np.ndarray,
                     wind=(0.0, 0.0)) -> float:
        gv = np.asarray(ground_vel, dtype=float)
        course = math.atan2(gv[0], gv[1]) if math.hypot(gv[0], gv[1]) > 0.5 else s.psi
        pos = np.asarray(s.pos, dtype=float)
        aim = np.asarray(aim, dtype=float)
        goal_ang = math.atan2(aim[0] - pos[0], aim[1] - pos[1])
        r_turn = self.veh.min_turn_radius(max(s.v, self.veh.v_cruise))
        d_max = max(2.8 * r_turn, 160.0)

        blocked = np.zeros(self.n_sectors, dtype=bool)
        if len(R):
            diff = C - pos[None, :]
            dist = np.hypot(diff[:, 0], diff[:, 1])
            ang = np.arctan2(diff[:, 0], diff[:, 1])
            for i in range(len(R)):
                if dist[i] > d_max + R[i] + self.margin:
                    continue
                eff_r = R[i] + self.margin + 0.35 * r_turn
                if dist[i] <= eff_r:
                    half = math.pi / 2.0
                else:
                    half = math.asin(min(1.0, eff_r / dist[i]))
                delta = np.abs(_wrap_arr(self.sector_angles - ang[i]))
                blocked |= delta <= half

        # Mask sectors pointing directly into a nearby arena wall
        if self.bounds is not None:
            x0, y0, x1, y1 = self.bounds
            wall_d = max(1.3 * r_turn, 60.0)
            ux = np.sin(self.sector_angles)
            uy = np.cos(self.sector_angles)
            if pos[0] - x0 < wall_d:
                blocked |= ux < -0.25
            if x1 - pos[0] < wall_d:
                blocked |= ux > 0.25
            if pos[1] - y0 < wall_d:
                blocked |= uy < -0.25
            if y1 - pos[1] < wall_d:
                blocked |= uy > 0.25

        # Score open sectors: pull toward goal + smooth turn from current & previous heading
        free_idx = np.flatnonzero(~blocked)
        if len(free_idx) == 0:
            # All masked: pick heading pointing most toward arena center / away from nearest obstacle
            if len(R):
                d = np.hypot(C[:, 0] - pos[0], C[:, 1] - pos[1]) - R
                i0 = int(np.argmin(d))
                want = math.atan2(pos[0] - C[i0, 0], pos[1] - C[i0, 1])
            else:
                want = goal_ang
        else:
            angs = self.sector_angles[free_idx]
            cost = 5.0 * np.abs(_wrap_arr(angs - goal_ang)) + 2.0 * np.abs(_wrap_arr(angs - course))
            if self._prev_want is not None:
                cost = cost + 1.5 * np.abs(_wrap_arr(angs - self._prev_want))
            want = float(angs[int(np.argmin(cost))])

        self._prev_want = want
        err = _wrap(want - course)
        rate = 1.1 * err
        phi = math.atan(max(s.v, self.veh.v_stall) * rate / G)
        return float(np.clip(phi, -self.veh.roll_max, self.veh.roll_max))


class FixedWingDWAController(_ReactiveBase):
    """Dynamic Window Approach adapted to fixed-wing bank-angle rollouts in wind."""

    def __init__(self, veh: VehicleParams, margin: float, bounds, horizon: float = 4.0, n_bank: int = 13):
        super().__init__(veh, margin, bounds)
        self.horizon = float(horizon)
        self.n_bank = int(n_bank)

    def roll_command(self, s, ground_vel, aim, C: np.ndarray, R: np.ndarray,
                     wind=(0.0, 0.0)) -> float:
        aim = np.asarray(aim, dtype=float)
        wx, wy = float(wind[0]), float(wind[1])
        dt = 0.25
        steps = max(4, int(round(self.horizon / dt)))
        # Dynamic window reachable within ~0.6 s of roll-rate limit
        dphi = min(self.veh.roll_max, self.veh.roll_rate_max * 0.6)
        lo = max(-self.veh.roll_max, s.phi - dphi)
        hi = min(self.veh.roll_max, s.phi + dphi)
        cmds = np.linspace(lo, hi, self.n_bank)
        K = len(cmds)

        # Vectorized fixed-wing rollout for all K bank commands simultaneously
        x = np.full(K, float(s.x))
        y = np.full(K, float(s.y))
        psi = np.full(K, float(s.psi))
        phi = np.full(K, float(s.phi))
        v = max(float(s.v), self.veh.v_stall)
        min_clr = np.full(K, np.inf)

        for _ in range(steps):
            rate = np.clip((cmds - phi) / self.veh.roll_tau, -self.veh.roll_rate_max, self.veh.roll_rate_max)
            phi = phi + rate * dt
            psi = psi + G * np.tan(phi) / v * dt
            x = x + (v * np.sin(psi) + wx) * dt
            y = y + (v * np.cos(psi) + wy) * dt
            if len(R):
                d = np.hypot(x[:, None] - C[None, :, 0], y[:, None] - C[None, :, 1]) - R[None, :]
                min_clr = np.minimum(min_clr, d.min(axis=1))
            if self.bounds is not None:
                x0, y0, x1, y1 = self.bounds
                bc = np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y))
                min_clr = np.minimum(min_clr, bc)

        d_end = np.hypot(aim[0] - x, aim[1] - y)
        end_hdg_err = np.abs(_wrap_arr(np.arctan2(aim[0] - x, aim[1] - y) - psi))
        safe = min_clr >= self.margin * 0.6
        # Objective: minimize distance + heading error, reward clearance margin, small bank penalty
        clr_bonus = np.minimum(min_clr, 50.0)
        score = -d_end - 25.0 * end_hdg_err + 1.2 * clr_bonus - 8.0 * np.abs(cmds)
        if np.any(safe):
            score = np.where(safe, score, -1e9)
        else:
            score = min_clr - 0.05 * d_end
        return float(cmds[int(np.argmax(score))])


class LyapunovVFGController(_ReactiveBase):
    """Lyapunov Vector Field Guidance with smooth limit-cycle obstacle avoidance."""

    def __init__(self, veh: VehicleParams, margin: float, bounds):
        super().__init__(veh, margin, bounds)

    def _field(self, pos: np.ndarray, aim: np.ndarray, course: float, C: np.ndarray, R: np.ndarray,
               v: float) -> np.ndarray:
        to_aim = aim - pos
        d_aim = float(np.hypot(*to_aim))
        v_goal = to_aim / d_aim if d_aim > 1e-6 else np.zeros(2)
        r_turn = self.veh.min_turn_radius(max(v, self.veh.v_cruise))
        rho0 = max(2.2 * r_turn, 110.0)
        hdg = np.array([math.sin(course), math.cos(course)])

        f = v_goal.copy()
        if len(R):
            for i in range(len(R)):
                rel = pos - C[i]
                d = float(np.hypot(*rel))
                r_safe = float(R[i]) + self.margin
                if d >= r_safe + rho0:
                    continue
                # Smooth Lyapunov weight: 1 at boundary, 0 at r_safe + rho0
                w = max(0.0, 1.0 - max(d - r_safe, 0.0) / rho0) ** 2
                nrm = rel / max(d, 1e-6)
                # Limit-cycle tangent: pick consistent side aligned with current heading / goal bypass
                tan = np.array([nrm[1], -nrm[0]])
                if float(tan @ hdg) < 0.0:
                    tan = -tan
                # Blend radial escape + tangential limit cycle (Kim & Kim 2003)
                rad_gain = 1.6 if d < r_safe + 0.35 * rho0 else 0.7
                v_lc = rad_gain * nrm + 1.3 * tan
                v_lc = v_lc / max(float(np.hypot(*v_lc)), 1e-6)
                f = (1.0 - w) * f + (1.8 * w) * v_lc

        if self.bounds is not None:
            x0, y0, x1, y1 = self.bounds
            bm = max(1.2 * r_turn, 55.0)
            for dist_w, nrm in ((pos[0] - x0, (1.0, 0.0)), (x1 - pos[0], (-1.0, 0.0)),
                                (pos[1] - y0, (0.0, 1.0)), (y1 - pos[1], (0.0, -1.0))):
                if dist_w < bm:
                    w = ((bm - max(dist_w, 0.0)) / bm) ** 2
                    f = f + 2.5 * w * np.asarray(nrm)
        return f

    def roll_command(self, s, ground_vel, aim, C: np.ndarray, R: np.ndarray,
                     wind=(0.0, 0.0)) -> float:
        gv = np.asarray(ground_vel, dtype=float)
        course = math.atan2(gv[0], gv[1]) if math.hypot(gv[0], gv[1]) > 0.5 else s.psi
        f = self._field(np.asarray(s.pos, dtype=float), np.asarray(aim, dtype=float), course, C, R, s.v)
        if float(np.hypot(*f)) < 1e-9:
            return 0.0
        want = math.atan2(f[0], f[1])
        err = _wrap(want - course)
        rate = 1.0 * err
        phi = math.atan(max(s.v, self.veh.v_stall) * rate / G)
        return float(np.clip(phi, -self.veh.roll_max, self.veh.roll_max))


class MPPIController(_ReactiveBase):
    """Model Predictive Path Integral (MPPI) control with vectorized fixed-wing rollouts."""

    def __init__(self, veh: VehicleParams, margin: float, bounds,
                 n_samples: int = 40, horizon: int = 12, dt: float = 0.25,
                 lam: float = 12.0, sigma: float = 0.35, seed: int = 20261120):
        super().__init__(veh, margin, bounds)
        self.K = int(n_samples)
        self.H = int(horizon)
        self.dt = float(dt)
        self.lam = float(lam)
        self.sigma = float(sigma)
        self._seed = int(seed)
        self._rng = np.random.default_rng(seed)
        self._u_mean = np.zeros(self.H, dtype=float)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self._u_mean[:] = 0.0

    def roll_command(self, s, ground_vel, aim, C: np.ndarray, R: np.ndarray,
                     wind=(0.0, 0.0)) -> float:
        aim = np.asarray(aim, dtype=float)
        wx, wy = float(wind[0]), float(wind[1])
        # Shift warm-start control sequence
        self._u_mean[:-1] = self._u_mean[1:]
        self._u_mean[-1] = 0.0

        noise = self._rng.normal(0.0, self.sigma, size=(self.K, self.H))
        noise[0] = 0.0                                     # keep nominal rollout
        U = np.clip(self._u_mean[None, :] + noise, -self.veh.roll_max, self.veh.roll_max)

        x = np.full(self.K, float(s.x))
        y = np.full(self.K, float(s.y))
        psi = np.full(self.K, float(s.psi))
        phi = np.full(self.K, float(s.phi))
        v = max(float(s.v), self.veh.v_stall)
        J = np.zeros(self.K, dtype=float)
        m = self.margin

        for h in range(self.H):
            cmd = U[:, h]
            rate = np.clip((cmd - phi) / self.veh.roll_tau, -self.veh.roll_rate_max, self.veh.roll_rate_max)
            phi = phi + rate * self.dt
            psi = psi + G * np.tan(phi) / v * self.dt
            x = x + (v * np.sin(psi) + wx) * self.dt
            y = y + (v * np.cos(psi) + wy) * self.dt

            # Running distance & bank cost
            J += 0.15 * np.hypot(aim[0] - x, aim[1] - y) + 2.0 * (cmd ** 2)
            # Steep obstacle & border barrier penalty
            if len(R):
                clr = (np.hypot(x[:, None] - C[None, :, 0], y[:, None] - C[None, :, 1]) - R[None, :]).min(axis=1)
                viol = np.maximum(0.0, m - clr)
                J += 40.0 * viol + 500.0 * (clr < 0.0)
            if self.bounds is not None:
                x0, y0, x1, y1 = self.bounds
                bc = np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y))
                viol_b = np.maximum(0.0, m - bc)
                J += 40.0 * viol_b + 500.0 * (bc < 0.0)

        # Terminal distance cost
        J += 1.5 * np.hypot(aim[0] - x, aim[1] - y)

        beta = float(J.min())
        w = np.exp(-(J - beta) / max(self.lam, 1e-6))
        w_sum = float(w.sum())
        if w_sum > 1e-12:
            self._u_mean = (w[:, None] * U).sum(axis=0) / w_sum
        return float(np.clip(self._u_mean[0], -self.veh.roll_max, self.veh.roll_max))


REACTIVE_METHODS: dict[str, type[_ReactiveBase]] = {
    "VFH+": VFHPlusController,
    "Fixed-Wing DWA": FixedWingDWAController,
    "Lyapunov VFG": LyapunovVFGController,
    "MPPI": MPPIController,
}


# ------------------------------------------------------------------ Safety Filters (Guard Modes)

class HystGuard:
    """Hysteresis look-ahead guard (`hss_new` style) for `navcore.Navigator` (reduces chatter)."""

    def __init__(self, veh: VehicleParams, bounds=None, margin: float = 5.0,
                 release: float = 15.0, horizon: float = 6.0, min_hold_calls: int = 12):
        self.veh = veh
        self.bounds = bounds
        self.margin = float(margin)
        self.release = float(release)
        self.horizon = float(horizon)
        self.min_hold_calls = int(min_hold_calls)
        self.side = 0.0
        self._hold = 0

    def reset(self) -> None:
        self.side = 0.0
        self._hold = 0

    def __call__(self, s, wind, phi_cmd: float, C: np.ndarray, R: np.ndarray) -> tuple[float, bool]:
        if len(R) == 0 and self.bounds is None:
            return phi_cmd, False

        def clr(cmd: float) -> float:
            return path_clearance(rollout(s.x, s.y, s.psi, s.phi, s.v, cmd, wind, self.veh, self.horizon), C, R, self.bounds)

        c0 = clr(phi_cmd)
        if self.side == 0.0 and c0 >= self.margin:
            return phi_cmd, False
        if self.side != 0.0:
            self._hold += 1
            if self._hold >= self.min_hold_calls and c0 >= self.margin + self.release:
                self.side = 0.0
                self._hold = 0
                return phi_cmd, False
        pm = self.veh.roll_max
        if self.side != 0.0 and clr(self.side * pm) >= self.margin:
            return self.side * pm, True
        cr, cl = clr(pm), clr(-pm)
        # Side-switch threshold (`taraf_esik` = 10 m)
        if self.side != 0.0 and abs(cr - cl) < 10.0:
            best_side, best = (self.side, cr if self.side > 0 else cl)
        else:
            best_side, best = (1.0, cr) if cr >= cl else (-1.0, cl)
        if best > c0 or self.side != 0.0:
            if self.side == 0.0:
                self._hold = 0
            self.side = best_side
            return best_side * pm, True
        self.side = 0.0
        self._hold = 0
        return phi_cmd, False


class CbfGuard:
    """Control Barrier Function (CBF-QP) safety filter for fixed-wing coordinated turns.

    Enforces a turn-radius-aware high-order barrier function for every circular no-fly zone
    and area boundary edge:
        h_i(x, y, psi) = d_i - (R_i + m) - R_turn * (1 - cos(theta_rel)) >= 0
    where `theta_rel` is the angle between current velocity and the obstacle center.
    Solves min_omega (omega - omega_nom)^2 s.t. L_f h_i + L_g h_i * omega + gamma * h_i >= 0
    analytically in 1D (exact QP projection onto the feasible turn-rate interval).
    """

    def __init__(self, veh: VehicleParams, bounds=None, margin: float = 8.0, gamma: float = 0.55):
        self.veh = veh
        self.bounds = bounds
        self.margin = float(margin)
        self.gamma = float(gamma)

    def reset(self) -> None:
        pass

    def __call__(self, s, wind, phi_cmd: float, C: np.ndarray, R: np.ndarray) -> tuple[float, bool]:
        if len(R) == 0 and self.bounds is None:
            return phi_cmd, False

        v = max(float(s.v), self.veh.v_stall)
        wx, wy = float(wind[0]), float(wind[1])
        vx = v * math.sin(s.psi) + wx
        vy = v * math.cos(s.psi) + wy
        gs = max(math.hypot(vx, vy), 5.0)
        course = math.atan2(vx, vy)
        r_turn = self.veh.min_turn_radius(gs)

        w_max = G * math.tan(self.veh.roll_max) / v
        w_nom = G * math.tan(float(np.clip(phi_cmd, -self.veh.roll_max, self.veh.roll_max))) / v
        w_lo, w_hi = -w_max, w_max

        # Collect linear CBF constraints: a_i * omega >= b_i
        constraints: list[tuple[float, float]] = []

        if len(R):
            for i in range(len(R)):
                dx = float(C[i, 0]) - s.x
                dy = float(C[i, 1]) - s.y
                d = max(math.hypot(dx, dy), 1e-3)
                r_safe = float(R[i]) + self.margin
                if d > r_safe + 2.6 * r_turn:
                    continue
                brg = math.atan2(dx, dy)
                alpha = _wrap(brg - course)   # 0 = flying straight at obstacle
                # Closing rate & barrier value
                # h = (d - r_safe) - 0.5 * r_turn * (1 + cos(alpha))
                # Notice: when heading straight at obstacle (alpha=0), requires extra buffer r_turn;
                # when heading away (alpha=pi), buffer is 0.
                h = (d - r_safe) - 0.65 * r_turn * (1.0 + math.cos(alpha))
                # d(d)/dt = -gs * cos(alpha); d(alpha)/dt = (gs * sin(alpha) / d) - omega
                # dh/dt = -gs * cos(alpha) + 0.65 * r_turn * sin(alpha) * (gs * sin(alpha) / d - omega)
                lf_h = -gs * math.cos(alpha) + 0.65 * r_turn * (gs * math.sin(alpha) ** 2 / d)
                lg_h = -0.65 * r_turn * math.sin(alpha)
                # Break symmetry when flying dead-center (|sin(alpha)| ~ 0)
                if abs(alpha) < 0.08:
                    lg_h = 0.65 * r_turn * (0.15 if alpha <= 0.0 else -0.15)
                constraints.append((lg_h, -(lf_h + self.gamma * h)))

        if self.bounds is not None:
            x0, y0, x1, y1 = self.bounds
            walls = (
                (s.x - x0, -math.pi / 2.0),   # west wall lies at bearing -pi/2
                (x1 - s.x, math.pi / 2.0),    # east wall lies at bearing +pi/2
                (s.y - y0, math.pi),          # south wall lies at bearing pi
                (y1 - s.y, 0.0),              # north wall lies at bearing 0
            )
            for dist_w, wall_brg in walls:
                if dist_w > self.margin + 2.0 * r_turn:
                    continue
                alpha = _wrap(wall_brg - course)
                h = (dist_w - self.margin) - 0.65 * r_turn * (1.0 + math.cos(alpha))
                lf_h = -gs * math.cos(alpha)
                lg_h = -0.65 * r_turn * math.sin(alpha)
                if abs(alpha) < 0.08:
                    lg_h = 0.65 * r_turn * (0.15 if alpha <= 0.0 else -0.15)
                constraints.append((lg_h, -(lf_h + self.gamma * h)))

        for a_i, b_i in constraints:
            if abs(a_i) < 1e-6:
                continue
            if a_i > 0.0:
                w_lo = max(w_lo, b_i / a_i)
            else:
                w_hi = min(w_hi, b_i / a_i)

        if w_lo <= w_hi:
            w_star = float(np.clip(w_nom, w_lo, w_hi))
        else:
            # Conflicting constraints (tight pinch): pick least-violating max turn
            def viol(w: float) -> float:
                return sum(max(0.0, b_i - a_i * w) for a_i, b_i in constraints)
            w_star = w_max if viol(w_max) <= viol(-w_max) else -w_max

        if abs(w_star - w_nom) < 1e-4:
            return phi_cmd, False
        phi_out = math.atan(v * w_star / G)
        return float(np.clip(phi_out, -self.veh.roll_max, self.veh.roll_max)), True


GUARD_MODES = ("rollout", "hyst", "cbf")


def make_guard(mode: str, veh: VehicleParams, bounds, margin: float, release: float, horizon: float):
    if mode == "rollout":
        return ZoneGuard(veh, bounds=bounds, margin=margin, release=release, horizon=horizon)
    if mode == "hyst":
        return HystGuard(veh, bounds=bounds, margin=margin, release=release, horizon=horizon)
    if mode == "cbf":
        return CbfGuard(veh, bounds=bounds, margin=max(margin, 6.0))
    raise ValueError(f"unknown guard_mode {mode!r}; choose from {GUARD_MODES}")
