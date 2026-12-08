"""Path-following guidance laws (alternatives to ArduPlane L1) and moving-target intercept laws.

Path-following guidance laws (`GUIDANCE_LAWS`):
- `"L1"`           ArduPlane AP_L1_Control (`guidance.L1Guidance`)
- `"Pure Pursuit"` geometric lookahead circle intersection -> curvature -> coordinated bank
- `"Stanley"`      nonlinear cross-track heading law adapted to fixed-wing
- `"NLGL"`         Park, Deyst & How (2004) Nonlinear Guidance Law (fixed L1 lookahead circle)
- `"Vector Field"` Nelson et al. (2007) Vector Field path following
- `"Carrot"`       Sujit et al. (2014) Carrot-Chasing guidance

Target intercept / aim-point laws (`INTERCEPT_LAWS`):
- `"trailing"`         classic trailing aim (`d_follow` behind target)
- `"Lead"`             constant-bearing / quadratic lead intercept fading to trailing close-in
- `"PN"`               True Proportional Navigation (`a_lat = N * V_c * lambda_dot`)
- `"APN"`              Augmented Proportional Navigation (includes estimated target lateral accel)
- `"Dubins Intercept"` iterative Dubins-CS time-to-go intercept prediction
"""

from __future__ import annotations

import math

import numpy as np

from .config import ApproachParams, G, GuidanceParams, VehicleParams
from .dubins import dubins_cs
from .guidance import L1Guidance, L1Output, turn_angle_deg


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _segment_frame(pos, wp_a, wp_b):
    """Return (ab_unit, ab_len, along, xtrack_right, course_ab) in east/north frame."""
    p = np.asarray(pos, dtype=float)
    a = np.asarray(wp_a, dtype=float)
    b = np.asarray(wp_b, dtype=float)
    ab = b - a
    ab_len = float(np.hypot(*ab))
    if ab_len < 1e-6:
        ab = b - p
        ab_len = max(float(np.hypot(*ab)), 1e-6)
    u = ab / ab_len
    rel = p - a
    along = float(rel @ u)
    # Right-hand perpendicular to u = (u_e, u_n) is (u_n, -u_e)
    xtrack_right = float(rel[0] * u[1] - rel[1] * u[0])
    course_ab = math.atan2(u[0], u[1])
    return u, ab_len, along, xtrack_right, course_ab


class _BaseGuidance:
    """Shares ArduPlane-style leg switching with L1Guidance so only lateral tracking differs."""

    def __init__(self, params: GuidanceParams, vehicle: VehicleParams):
        self.p = params
        self.veh = vehicle
        self.roll_max = vehicle.roll_max
        self._l1_ref = L1Guidance(params, vehicle)

    def reset(self) -> None:
        self._l1_ref.reset()

    def leg_complete(self, wp_radius: float, pos, groundspeed: float, a, b, c) -> bool:
        return self._l1_ref.leg_complete(wp_radius, pos, groundspeed, a, b, c)

    def update_waypoint(self, pos, ground_vel, wp_a, wp_b, dt: float) -> L1Output:
        raise NotImplementedError


class PurePursuitGuidance(_BaseGuidance):
    """Lookahead point on segment A->B at distance L_d; curvature k = 2 sin(alpha) / L_d."""

    def update_waypoint(self, pos, ground_vel, wp_a, wp_b, dt: float) -> L1Output:
        gv = np.asarray(ground_vel, dtype=float)
        gs = max(float(np.hypot(*gv)), 0.5)
        course = math.atan2(gv[0], gv[1])
        u, ab_len, along, xt_right, _ = _segment_frame(pos, wp_a, wp_b)
        ld = max(35.0, 0.85 * self.p.l1_distance(gs))
        s_tgt = min(ab_len, max(0.0, along) + math.sqrt(max(ld * ld - xt_right * xt_right, 1.0)))
        aim = np.asarray(wp_a, dtype=float) + u * s_tgt
        alpha = _wrap(math.atan2(aim[0] - pos[0], aim[1] - pos[1]) - course)
        dist = max(float(np.hypot(aim[0] - pos[0], aim[1] - pos[1])), 1.0)
        lat_acc = 2.0 * gs * gs / dist * math.sin(alpha)
        roll = float(np.clip(math.atan(lat_acc / G), -self.roll_max, self.roll_max))
        return L1Output(roll, lat_acc, xt_right, alpha, ld, "track")


class StanleyGuidance(_BaseGuidance):
    """Stanley cross-track steering law adapted to fixed-wing coordinated turns."""

    def __init__(self, params: GuidanceParams, vehicle: VehicleParams, k_e: float = 0.65, k_psi: float = 1.1):
        super().__init__(params, vehicle)
        self.k_e = k_e
        self.k_psi = k_psi

    def update_waypoint(self, pos, ground_vel, wp_a, wp_b, dt: float) -> L1Output:
        gv = np.asarray(ground_vel, dtype=float)
        gs = max(float(np.hypot(*gv)), 0.5)
        course = math.atan2(gv[0], gv[1])
        _, _, _, xt_right, course_ab = _segment_frame(pos, wp_a, wp_b)
        # Positive xt_right -> steer left (negative angle)
        psi_des = course_ab - math.atan2(self.k_e * xt_right, gs)
        err = _wrap(psi_des - course)
        lat_acc = gs * self.k_psi * err
        roll = float(np.clip(math.atan(lat_acc / G), -self.roll_max, self.roll_max))
        return L1Output(roll, lat_acc, xt_right, err, self.p.l1_distance(gs), "track")


class NLGLGuidance(_BaseGuidance):
    """Park, Deyst & How (2004) Nonlinear Guidance Law with fixed lookahead circle L1."""

    def update_waypoint(self, pos, ground_vel, wp_a, wp_b, dt: float) -> L1Output:
        gv = np.asarray(ground_vel, dtype=float)
        gs = max(float(np.hypot(*gv)), 0.5)
        course = math.atan2(gv[0], gv[1])
        u, ab_len, along, xt_right, _ = _segment_frame(pos, wp_a, wp_b)
        l1 = self.p.l1_distance(gs)
        # Intersect circle of radius l1 centered at `pos` with line A->B; if outside, project onto A->B
        if abs(xt_right) < l1:
            s_ref = min(ab_len, max(0.0, along + math.sqrt(l1 * l1 - xt_right * xt_right)))
        else:
            s_ref = min(ab_len, max(0.0, along))
        vtp = np.asarray(wp_a, dtype=float) + u * s_ref
        eta = float(np.clip(_wrap(math.atan2(vtp[0] - pos[0], vtp[1] - pos[1]) - course), -math.pi / 2, math.pi / 2))
        lat_acc = 2.0 * gs * gs / max(l1, 1.0) * math.sin(eta)
        roll = float(np.clip(math.atan(lat_acc / G), -self.roll_max, self.roll_max))
        return L1Output(roll, lat_acc, xt_right, eta, l1, "track")


class VectorFieldGuidance(_BaseGuidance):
    """Nelson et al. (2007) sliding-mode Vector Field path following."""

    def __init__(self, params: GuidanceParams, vehicle: VehicleParams,
                 chi_inf_deg: float = 65.0, k_vf: float = 0.035, k_hdg: float = 1.2):
        super().__init__(params, vehicle)
        self.chi_inf = math.radians(chi_inf_deg)
        self.k_vf = k_vf
        self.k_hdg = k_hdg

    def update_waypoint(self, pos, ground_vel, wp_a, wp_b, dt: float) -> L1Output:
        gv = np.asarray(ground_vel, dtype=float)
        gs = max(float(np.hypot(*gv)), 0.5)
        course = math.atan2(gv[0], gv[1])
        _, _, _, xt_right, course_ab = _segment_frame(pos, wp_a, wp_b)
        chi_d = course_ab - self.chi_inf * (2.0 / math.pi) * math.atan(self.k_vf * xt_right)
        err = _wrap(chi_d - course)
        lat_acc = gs * self.k_hdg * err
        roll = float(np.clip(math.atan(lat_acc / G), -self.roll_max, self.roll_max))
        return L1Output(roll, lat_acc, xt_right, err, self.p.l1_distance(gs), "track")


class CarrotChasingGuidance(_BaseGuidance):
    """Sujit, Saripalli & Sousa (2014) Carrot-Chasing path following."""

    def __init__(self, params: GuidanceParams, vehicle: VehicleParams, delta: float = 55.0, k_hdg: float = 1.0):
        super().__init__(params, vehicle)
        self.delta = delta
        self.k_hdg = k_hdg

    def update_waypoint(self, pos, ground_vel, wp_a, wp_b, dt: float) -> L1Output:
        gv = np.asarray(ground_vel, dtype=float)
        gs = max(float(np.hypot(*gv)), 0.5)
        course = math.atan2(gv[0], gv[1])
        u, ab_len, along, xt_right, _ = _segment_frame(pos, wp_a, wp_b)
        s_carrot = min(ab_len, max(0.0, along) + self.delta)
        carrot = np.asarray(wp_a, dtype=float) + u * s_carrot
        err = _wrap(math.atan2(carrot[0] - pos[0], carrot[1] - pos[1]) - course)
        lat_acc = gs * self.k_hdg * err
        roll = float(np.clip(math.atan(lat_acc / G), -self.roll_max, self.roll_max))
        return L1Output(roll, lat_acc, xt_right, err, self.delta, "track")


GUIDANCE_LAWS: dict[str, type] = {
    "L1": L1Guidance,
    "Pure Pursuit": PurePursuitGuidance,
    "Stanley": StanleyGuidance,
    "NLGL": NLGLGuidance,
    "Vector Field": VectorFieldGuidance,
    "Carrot": CarrotChasingGuidance,
}


def make_guidance(name: str, params: GuidanceParams, vehicle: VehicleParams):
    if name not in GUIDANCE_LAWS:
        raise ValueError(f"unknown guidance_law {name!r}; choose from {list(GUIDANCE_LAWS)}")
    return GUIDANCE_LAWS[name](params, vehicle)


# ------------------------------------------------------------------ Target Intercept Laws

INTERCEPT_LAWS = ("trailing", "Lead", "PN", "APN", "Dubins Intercept")


class InterceptComputer:
    """Computes aim point (and optional direct terminal lateral-accel override for PN/APN)."""

    def __init__(self, law: str, veh: VehicleParams, app: ApproachParams):
        if law not in INTERCEPT_LAWS:
            raise ValueError(f"unknown intercept_law {law!r}; choose from {INTERCEPT_LAWS}")
        self.law = law
        self.veh = veh
        self.app = app
        self._prev_tv: np.ndarray | None = None
        self._prev_t: float | None = None

    def reset(self) -> None:
        self._prev_tv = None
        self._prev_t = None

    def compute(self, t: float, pos: np.ndarray, ground_vel: np.ndarray,
                tp: np.ndarray, tv: np.ndarray,
                los_clear: bool = True) -> tuple[np.ndarray, float | None]:
        """Return (aim_point, optional_direct_roll_rad).

        Direct roll is only returned by PN / APN when line-of-sight to the target is clear
        and the aircraft is closing from medium range; otherwise the route planner steers to `aim`.
        """
        tspeed = float(np.hypot(*tv))
        trailing = tp - tv / tspeed * self.app.d_follow if tspeed > 1e-6 else tp.copy()

        # Estimate target acceleration for APN
        t_acc = np.zeros(2)
        if self._prev_tv is not None and self._prev_t is not None and 1e-3 < t - self._prev_t < 1.0:
            t_acc = (tv - self._prev_tv) / (t - self._prev_t)
        self._prev_tv = tv.copy()
        self._prev_t = t

        if self.law == "trailing" or tspeed < 1e-6:
            return trailing, None

        r_vec = trailing - pos
        dist = float(np.hypot(*r_vec))
        vp = max(float(np.hypot(*ground_vel)), self.veh.v_cruise)

        if self.law == "Lead":
            # Solve ||r + tv * tau||^2 = (vp * tau)^2 for positive tau, clamped to [0, 8] s
            a = float(tv @ tv) - vp * vp
            b = 2.0 * float(r_vec @ tv)
            c = float(r_vec @ r_vec)
            tau = 0.0
            if abs(a) < 1e-6:
                tau = -c / b if b < -1e-6 else 0.0
            else:
                disc = b * b - 4.0 * a * c
                if disc >= 0.0:
                    sq = math.sqrt(disc)
                    roots = [x for x in ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)) if x > 0.0]
                    tau = min(roots) if roots else 0.0
            # Fade lead smoothly to 0 as range closes within 80 m so aircraft joins behind
            fade = min(1.0, max(0.0, (dist - 50.0) / 100.0))
            tau = min(tau, 6.0) * fade
            return trailing + tv * tau, None

        if self.law == "Dubins Intercept":
            # Fixed-point iteration: predict trailing point at Dubins CS arrival time
            course = math.atan2(ground_vel[0], ground_vel[1]) if vp > 0.5 else 0.0
            R = self.veh.min_turn_radius(vp)
            tau = min(dist / vp, 6.0)
            fade = min(1.0, max(0.0, (dist - 50.0) / 100.0))
            for _ in range(3):
                pred = trailing + tv * (tau * fade)
                best_l = math.inf
                for side in (-1, 1):
                    _, length = dubins_cs((pos[0], pos[1]), course, (pred[0], pred[1]), R, side)
                    if length >= 0.0 and length < best_l:
                        best_l = length
                if best_l < math.inf:
                    tau = min(best_l / vp, 6.0)
            return trailing + tv * (tau * fade), None

        # PN / APN: proportional navigation direct lateral acceleration when LOS is clear
        if self.law in ("PN", "APN") and los_clear and dist > 20.0:
            v_rel = tv - ground_vel
            r2 = max(dist * dist, 1.0)
            # In (east, north), clockwise LOS angle lambda = atan2(r_e, r_n)
            # d(lambda)/dt = (r_n * v_rel_e - r_e * v_rel_n) / r^2
            lam_dot = (r_vec[1] * v_rel[0] - r_vec[0] * v_rel[1]) / r2
            v_c = -float(r_vec @ v_rel) / dist             # closing speed (> 0 when closing)
            if v_c > 2.0:
                N = 3.5
                a_lat = N * v_c * lam_dot
                if self.law == "APN":
                    # Component of target accel perpendicular (clockwise) to LOS
                    u_los = r_vec / dist
                    u_perp = np.array([u_los[1], -u_los[0]])
                    a_lat += 0.5 * N * float(t_acc @ u_perp)
                roll = float(np.clip(math.atan(a_lat / G), -self.veh.roll_max, self.veh.roll_max))
                return trailing, roll
        return trailing, None
