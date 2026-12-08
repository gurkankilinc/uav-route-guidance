"""Unified two-layer algorithm benchmark CLI.

Layer 1 (`--layer navcore`): 50 Hz closed-loop pursuit over held-out scenarios (seeds 200+),
    reporting success rate with 95% Wilson CI, collision/border rates, p50/p95 compute time,
    control effort, Holm-Bonferroni adjusted paired tests vs best, and Pareto front.

Layer 2 (`--layer guided`): 5 Hz ArduPlane GUIDED competition arena (Savasan IHA v1.4),
    reporting HSS-free %, border-clean %, no-DQ %, clean %, locks, score, guard/min, and plan ms.

Examples:
    python scripts/benchmark_all.py --layer navcore --family all --n 10 --procs 4
    python scripts/benchmark_all.py --layer navcore --family kinodynamic --measured-latency --n 20
    python scripts/benchmark_all.py --layer guided --n 10
    python scripts/benchmark_all.py --sweep-guidance --n 10
    python scripts/benchmark_all.py --sweep-intercept --n 10
    python scripts/benchmark_all.py --sweep-guard --n 10
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

from uavguide.compare import monte_carlo, pairwise_table, pareto_front, summarize
from uavguide.competition import make_competition_scenario, simulate_guided, summarize_competition
from uavguide.config import Config, SimParams
from uavguide.guidance_laws import GUIDANCE_LAWS, INTERCEPT_LAWS
from uavguide.navcore import METHODS
from uavguide.navigator import yarisma_ayari
from uavguide.planners import PLANNERS, PLANNER_META, planners_by_family
from uavguide.potential import FIELD_METHODS
from uavguide.pursuit import PursuitPolicy, pursue
from uavguide.reactive import GUARD_MODES, REACTIVE_METHODS
from uavguide.scenarios import TEST_SEEDS, make_scenario
from uavguide.metrics import compute_metrics


def _methods_for_family(family: str) -> list[str]:
    if family == "all":
        return list(METHODS)
    if family == "reactive":
        return list(FIELD_METHODS) + list(REACTIVE_METHODS)
    return planners_by_family(family)


def _print_navcore_summary(rows, title: str) -> dict:
    summ = summarize(rows)
    front = pareto_front(summ)
    pw = pairwise_table(rows, n_boot=2000, seed=0)
    pw_map = {r["a"]: r for r in pw}

    print(f"\n=== {title} ===")
    hdr = f"{'Method':<24} {'Succ%':>6} {'95% CI':>12} {'Zone%':>6} {'Out%':>5} {'p50ms':>7} {'p95ms':>7} {'Effort':>7} {'p_adj':>7}"
    print(hdr)
    print("-" * len(hdr))
    for name, s in sorted(summ.items(), key=lambda kv: (-kv[1]["success_rate"], kv[1]["plan_ms_p50"])):
        ci = f"[{100*s['success_lo']:4.1f},{100*s['success_hi']:4.1f}]"
        padj = f"{pw_map[name]['p_adj']:.3f}" if name in pw_map else "  ref"
        star = "*" if name in front else " "
        print(
            f"{name:<23}{star} {100*s['success_rate']:5.1f}% {ci:>12} "
            f"{100*s['collision_rate']:5.1f}% {100*s['left_area_rate']:4.1f}% "
            f"{s['plan_ms_p50']:7.2f} {s['plan_ms_p95']:7.2f} {s['control_effort']:7.1f} {padj:>7}"
        )
    print(f"Pareto front (min p50 ms, max success): {', '.join(front)}")
    return {"summary": summ, "pareto": front, "pairwise": pw}


def run_navcore_benchmark(args) -> dict:
    cfg = replace(Config(), sim=SimParams(t_max=float(args.t_max)))
    seeds = list(TEST_SEEDS)[: args.n]
    methods = args.methods or _methods_for_family(args.family)
    policy = PursuitPolicy(
        replan_interval=args.interval if args.interval > 0 else None,
        guard=not args.no_guard,
        plan_latency="measured" if args.measured_latency else args.plan_latency,
        guidance_law=args.guidance,
        intercept_law=args.intercept,
        guard_mode=args.guard_mode,
    )
    make = partial(make_scenario, cfg=cfg)
    rows = monte_carlo(seeds, make, methods, policy, cfg, processes=args.procs)
    return _print_navcore_summary(rows, f"Layer 1 (50 Hz navcore, n={len(seeds)}, family={args.family})")


def run_sweep(args, kind: str) -> dict:
    cfg = replace(Config(), sim=SimParams(t_max=float(args.t_max)))
    seeds = list(TEST_SEEDS)[: args.n]
    base_method = args.base_method
    rows = {}
    if kind == "guidance":
        items = list(GUIDANCE_LAWS)
        for law in items:
            pol = PursuitPolicy(replan_interval=args.interval, guard=not args.no_guard, guidance_law=law)
            rows[law] = [compute_metrics(pursue(make_scenario(s, cfg), base_method, pol, cfg, seed=s),
                                         make_scenario(s, cfg), cfg) for s in seeds]
    elif kind == "intercept":
        items = list(INTERCEPT_LAWS)
        for law in items:
            pol = PursuitPolicy(replan_interval=args.interval, guard=not args.no_guard, intercept_law=law)
            rows[law] = [compute_metrics(pursue(make_scenario(s, cfg), base_method, pol, cfg, seed=s),
                                         make_scenario(s, cfg), cfg) for s in seeds]
    elif kind == "guard":
        items = list(GUARD_MODES)
        for gm in items:
            pol = PursuitPolicy(replan_interval=args.interval, guard=True, guard_mode=gm)
            rows[gm] = [compute_metrics(pursue(make_scenario(s, cfg), base_method, pol, cfg, seed=s),
                                        make_scenario(s, cfg), cfg) for s in seeds]
    return _print_navcore_summary(rows, f"Sweep {kind} on {base_method} (n={len(seeds)})")


def run_guided_benchmark(args) -> dict:
    seeds = list(range(args.n))
    scenarios = [make_competition_scenario(s, t_max=float(args.t_max)) for s in seeds]
    configs = {
        "A* + new_hyst": yarisma_ayari(plan_mode=0),
        "Hybrid A* + Dubins": yarisma_ayari(plan_mode=1, yakin_takip=200.0),
        "Hybrid A* + CSC": yarisma_ayari(plan_mode=2, yakin_takip=200.0),
        "A* + Hybrid Fallback": yarisma_ayari(plan_mode=3),
        "Dubins-RRT*": yarisma_ayari(plan_mode=4, rrt_n=120, yakin_takip=200.0),
        "Lazy Theta* (GUIDED)": yarisma_ayari(planner_name="Lazy Theta*"),
        "Visibility Graph (GUIDED)": yarisma_ayari(planner_name="Visibility Graph"),
        "Voronoi GVD (GUIDED)": yarisma_ayari(planner_name="Voronoi (GVD)"),
        "Trochoid Wind (GUIDED)": yarisma_ayari(planner_name="Trochoid (Wind)"),
        "GeoRota Old (GUIDED)": yarisma_ayari(planner_name="GeoRota (Old)"),
    }
    rows = {name: [] for name in configs}
    for sc in scenarios:
        for name, params in configs.items():
            rows[name].append(simulate_guided(sc, params, method_name=name))
    summ = summarize_competition(rows)

    print(f"\n=== Layer 2 (5 Hz GUIDED Competition v1.4, n={len(seeds)}) ===")
    hdr = f"{'Method':<26} {'HSS%':>6} {'Brd%':>6} {'NoDQ%':>6} {'Cln%':>6} {'Locks':>6} {'Score':>7} {'g/dk':>6} {'ms':>7}"
    print(hdr)
    print("-" * len(hdr))
    for name, s in sorted(summ.items(), key=lambda kv: -kv[1]["score_mean"]):
        print(
            f"{name:<26} {s['hss_clean_pct']:5.1f}% {s['border_clean_pct']:5.1f}% "
            f"{s['no_dq_pct']:5.1f}% {s['clean_pct']:5.1f}% {s['locks_mean']:6.2f} "
            f"{s['score_mean']:7.1f} {s['guard_per_min']:6.2f} {s['plan_ms_mean']:7.2f}"
        )
    return summ


def main() -> None:
    p = argparse.ArgumentParser(description="Two-layer UAV algorithm benchmark suite")
    p.add_argument("--layer", choices=["navcore", "guided", "both"], default="navcore")
    p.add_argument("--family", choices=["all", "grid", "geometric", "sampling", "kinodynamic", "reactive", "metaheuristic", "baseline"], default="all")
    p.add_argument("--methods", nargs="*", default=None)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--t-max", type=float, default=120.0)
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--procs", type=int, default=1)
    p.add_argument("--no-guard", action="store_true")
    p.add_argument("--measured-latency", action="store_true")
    p.add_argument("--plan-latency", type=float, default=0.0)
    p.add_argument("--guidance", default="L1")
    p.add_argument("--intercept", default="trailing")
    p.add_argument("--guard-mode", default="rollout")
    p.add_argument("--base-method", default="Theta* + DP")
    p.add_argument("--sweep-guidance", action="store_true")
    p.add_argument("--sweep-intercept", action="store_true")
    p.add_argument("--sweep-guard", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    out = {}
    if args.sweep_guidance:
        out["sweep_guidance"] = run_sweep(args, "guidance")
    if args.sweep_intercept:
        out["sweep_intercept"] = run_sweep(args, "intercept")
    if args.sweep_guard:
        out["sweep_guard"] = run_sweep(args, "guard")
    if not (args.sweep_guidance or args.sweep_intercept or args.sweep_guard):
        if args.layer in ("navcore", "both"):
            out["navcore"] = run_navcore_benchmark(args)
        if args.layer in ("guided", "both"):
            out["guided"] = run_guided_benchmark(args)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
