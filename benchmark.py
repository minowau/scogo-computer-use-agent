#!/usr/bin/env python3
"""Benchmark: sequential baseline vs concurrent loops.

    python3 benchmark.py              # main scenario + multi-seed aggregate
    python3 benchmark.py --seeds 10   # more random seeds
    python3 benchmark.py --no-multiseed

Main table: same scenario, same mock-model latency, same seed, real
time.  Multi-seed aggregate: 5 named scenarios (benchmark,
rapid_mind_changes, moving_targets, noisy_banner, simultaneous_race)
plus N randomised scenarios, each run for both agents at
time_scale=0.5 (scenario clock runs 2x; latencies reported in scenario
seconds) with per-run model seeds.  Writes results.json, chart.svg,
and refreshes the README tables between the BENCHMARK / MULTISEED
markers.
"""
import argparse
import asyncio
import json
import math
import statistics
from pathlib import Path

from scogo_agent import (ConcurrentAgent, MockMultimodalModel,
                         SequentialAgent, World, benchmark_scenario,
                         summarise)
from scogo_agent.scenarios import all_scenarios, random_scenario

HERE = Path(__file__).resolve().parent

ROWS = [
    ("Tasks completed correctly", "tasks_completed"),
    ("End-to-end latency p50 (s)", "latency_p50_s"),
    ("End-to-end latency p95 (s)", "latency_p95_s"),
    ("Actions executed", "actions_executed"),
    ("Stale actions executed", "stale_actions_executed"),
    ("Stale actions caught before execution", "invalidated_before_execution"),
    ("Pre-click revalidations (fresh re-capture)", "pre_click_revalidations"),
    ("Aborted before click by revalidation", "aborted_before_click"),
    ("Inferences cancelled (superseded)", "cancelled_inferences"),
    ("Model calls", "model_calls"),
    ("Model calls run to completion", "model_calls_completed"),
    ("Gated skips (calls avoided)", "gated_skips"),
    ("Frames observed / captured", "frames_observed_or_captured"),
    ("Frames dropped / skipped", "frames_dropped_or_skipped"),
    ("Cost proxy (tokens)", "cost_proxy_tokens"),
]


async def run_one(agent_cls, scenario, seed=7, time_scale=1.0,
                  latency=0.45, action_at=0.22, **agent_kwargs):
    world = World()
    model = MockMultimodalModel(latency=latency * time_scale,
                                action_at=action_at * time_scale, seed=seed)
    agent = agent_cls(world, model, time_scale=time_scale, **agent_kwargs)
    await agent.run(scenario)
    return summarise(agent, scenario)


VARIANTS = [
    ("sequential", SequentialAgent, {}),
    ("sequential+revalidate", SequentialAgent, {"revalidate": True}),
    ("sequential+revalidate+early_exit", SequentialAgent,
     {"revalidate": True, "early_exit": True}),
    ("concurrent_no_speculation", ConcurrentAgent,
     {"speculative": False}),
    ("concurrent", ConcurrentAgent, {}),
]


async def run_ablations(scenario) -> dict:
    results = await asyncio.gather(*(
        run_one(cls, scenario, **kw) for _, cls, kw in VARIANTS))
    return {name: {k: r[k] for k in (
        "tasks_completed", "latency_p50_s", "latency_p95_s",
        "latency_s_by_task", "stale_actions_executed",
        "invalidated_before_execution", "model_calls",
        "cost_proxy_tokens")} for (name, _, _), r in zip(VARIANTS, results)}


async def run_sensitivity() -> list:
    """Sweep mock-model latency 300ms-1.5s, action token at ~49% of
    latency (220/450, as in headline) so the win is not tied to one
    setting. Scenario duration extended at high latency so tasks can
    still complete; both agents get identical scenario/model."""
    from dataclasses import replace
    rows = []
    jobs = []
    for latency in (0.30, 0.45, 0.70, 1.00, 1.50):
        scenario = replace(
            benchmark_scenario(),
            duration=6.2 + 6 * max(0.0, latency - 0.45))
        action_at = round(latency * 0.22 / 0.45, 3)
        jobs.append((latency, action_at, "sequential",
                     run_one(SequentialAgent, scenario,
                             latency=latency, action_at=action_at)))
        jobs.append((latency, action_at, "concurrent",
                     run_one(ConcurrentAgent, scenario,
                             latency=latency, action_at=action_at)))
    results = await asyncio.gather(*(j[3] for j in jobs))
    by = {}
    for (latency, action_at, name, _), r in zip(jobs, results):
        by.setdefault(latency, {"model_latency_s": latency,
                                "action_token_at_s": action_at})[name] = {
            k: r[k] for k in ("tasks_completed", "latency_p50_s",
                              "latency_p95_s", "stale_actions_executed",
                              "model_calls")}
    return [by[k] for k in sorted(by)]


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(pct / 100 * len(ordered))) - 1]


def aggregate(runs: list[dict]) -> dict:
    latencies = [v for r in runs for v in r["latency_s_by_task"].values()]
    completed = sum(int(r["tasks_completed"].split("/")[0]) for r in runs)
    intended = sum(int(r["tasks_completed"].split("/")[1]) for r in runs)
    return {
        "runs": len(runs),
        "tasks_completed": f"{completed}/{intended}",
        "latency_mean_s": round(statistics.mean(latencies), 3)
        if latencies else None,
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "stale_actions_total": sum(r["stale_actions_executed"] for r in runs),
        "stale_actions_mean_per_run": round(
            statistics.mean(r["stale_actions_executed"] for r in runs), 2),
        "invalidated_total": sum(r["invalidated_before_execution"]
                                 for r in runs),
        "cancelled_total": sum(r["cancelled_inferences"] for r in runs),
        "model_calls_mean_per_run": round(
            statistics.mean(r["model_calls"] for r in runs), 2),
        "cost_proxy_mean_per_run": round(
            statistics.mean(r["cost_proxy_tokens"] for r in runs)),
    }


async def run_multiseed(seeds: int) -> dict:
    scenarios = list(all_scenarios().values()) + \
        [random_scenario(seed) for seed in range(1, seeds + 1)]
    semaphore = asyncio.Semaphore(8)

    async def guarded(agent_cls, scenario, seed):
        async with semaphore:
            return await run_one(agent_cls, scenario, seed=seed,
                                 time_scale=0.5)

    jobs = []
    for i, scenario in enumerate(scenarios):
        jobs.append(("concurrent", scenario.name,
                      guarded(ConcurrentAgent, scenario, 100 + i)))
        jobs.append(("sequential", scenario.name,
                      guarded(SequentialAgent, scenario, 100 + i)))
    results = await asyncio.gather(*(job[2] for job in jobs))
    by_agent = {"concurrent": [], "sequential": []}
    per_scenario = {}
    for (agent_name, scenario_name, _), result in zip(jobs, results):
        by_agent[agent_name].append(result)
        per_scenario.setdefault(scenario_name, {})[agent_name] = {
            k: result[k] for k in
            ("tasks_completed", "latency_p50_s", "latency_p95_s",
             "stale_actions_executed", "model_calls")}
    return {
        "scenario_count": len(scenarios),
        "random_seeds": seeds,
        "time_scale": 0.5,
        "note": "latencies in scenario seconds; mock model 450ms/action "
                "220ms scaled with scenario clock",
        "sequential": aggregate(by_agent["sequential"]),
        "concurrent": aggregate(by_agent["concurrent"]),
        "per_scenario": per_scenario,
    }


def make_chart(seq: dict, conc: dict) -> str:
    groups = [("Latency p50 (s)", seq["latency_p50_s"], conc["latency_p50_s"]),
              ("Latency p95 (s)", seq["latency_p95_s"], conc["latency_p95_s"]),
              ("Model calls", seq["model_calls"], conc["model_calls"])]
    width, height, base = 640, 360, 300
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
             f'height="{height}" font-family="sans-serif" font-size="13">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             '<text x="20" y="28" font-size="16" font-weight="bold">'
             'Sequential vs concurrent (lower is better)</text>',
             '<rect x="380" y="14" width="14" height="14" fill="#c0392b"/>'
             '<text x="400" y="26">Sequential</text>',
             '<rect x="490" y="14" width="14" height="14" fill="#2471a3"/>'
             '<text x="510" y="26">Concurrent</text>']
    for i, (label, s_val, c_val) in enumerate(groups):
        scale = 220 / max(s_val, c_val)
        x = 70 + i * 200
        for j, (val, colour) in enumerate([(s_val, "#c0392b"),
                                           (c_val, "#2471a3")]):
            h = val * scale
            bx = x + j * 62
            parts.append(f'<rect x="{bx}" y="{base - h:.0f}" width="54" '
                         f'height="{h:.0f}" fill="{colour}"/>')
            parts.append(f'<text x="{bx + 27}" y="{base - h - 6:.0f}" '
                         f'text-anchor="middle">{val}</text>')
        parts.append(f'<text x="{x + 58}" y="{base + 22}" '
                     f'text-anchor="middle">{label}</text>')
    parts.append(f'<line x1="40" y1="{base}" x2="{width - 20}" y2="{base}" '
                 'stroke="#333"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def make_sensitivity_chart(sensitivity) -> str:
    width, height, base, left = 640, 360, 300, 70
    max_y = max(r["sequential"]["latency_p50_s"] for r in sensitivity) * 1.15
    max_x = 1.5
    def X(v): return left + (v / max_x) * (width - left - 40)
    def Y(v): return base - (v / max_y) * (base - 60)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
             f'height="{height}" font-family="sans-serif" font-size="13">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             '<text x="20" y="28" font-size="16" font-weight="bold">'
             'Sensitivity: p50 latency vs mock-model latency (simulated)</text>',
             '<rect x="380" y="14" width="14" height="14" fill="#c0392b"/>'
             '<text x="400" y="26">Sequential</text>',
             '<rect x="490" y="14" width="14" height="14" fill="#2471a3"/>'
             '<text x="510" y="26">Concurrent</text>']
    for name, colour in (("sequential", "#c0392b"), ("concurrent", "#2471a3")):
        pts = " ".join(f"{X(r['model_latency_s']):.0f},"
                       f"{Y(r[name]['latency_p50_s']):.0f}"
                       for r in sensitivity)
        parts.append(f'<polyline points="{pts}" fill="none" '
                     f'stroke="{colour}" stroke-width="2.5"/>')
        for r in sensitivity:
            parts.append(f'<circle cx="{X(r["model_latency_s"]):.0f}" '
                         f'cy="{Y(r[name]["latency_p50_s"]):.0f}" r="4" '
                         f'fill="{colour}"/>')
    for r in sensitivity:
        parts.append(f'<text x="{X(r["model_latency_s"]):.0f}" y="{base+22}" '
                     f'text-anchor="middle">{r["model_latency_s"]}s</text>')
    parts.append(f'<line x1="{left}" y1="{base}" x2="{width-20}" y2="{base}" stroke="#333"/>')
    parts.append(f'<text x="{left}" y="{base+42}">mock-model latency</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _replace_between(text, start, end, body):
    if start in text and end in text:
        return text.split(start)[0] + start + "\n" + body + "\n" + end \
            + text.split(end, 1)[1]
    return text


def update_readme(seq, conc, multi, ablations=None, sensitivity=None) -> None:
    readme = HERE / "README.md"
    if not readme.exists():
        return
    lines = ["| Metric | Sequential baseline | Concurrent (this design) |",
             "|---|---|---|"]
    for label, key in ROWS:
        lines.append(f"| {label} | {seq[key]} | {conc[key]} |")
    lines.append("")
    lines.append("Per-task latency (s): sequential "
                 + json.dumps(seq["latency_s_by_task"])
                 + " · concurrent "
                 + json.dumps(conc["latency_s_by_task"]))
    text = _replace_between(readme.read_text(), "<!-- BENCHMARK:START -->",
                            "<!-- BENCHMARK:END -->", "\n".join(lines))
    if multi:
        s, c = multi["sequential"], multi["concurrent"]
        mlines = [
            f"Aggregate over {multi['scenario_count']} scenarios "
            f"(5 named + {multi['random_seeds']} randomised seeds), "
            f"both agents, time_scale={multi['time_scale']}:",
            "",
            "| Metric | Sequential | Concurrent |",
            "|---|---|---|",
            f"| Tasks completed | {s['tasks_completed']} | {c['tasks_completed']} |",
            f"| Latency mean (s) | {s['latency_mean_s']} | {c['latency_mean_s']} |",
            f"| Latency p50 (s) | {s['latency_p50_s']} | {c['latency_p50_s']} |",
            f"| Latency p95 (s) | {s['latency_p95_s']} | {c['latency_p95_s']} |",
            f"| Stale actions (total) | {s['stale_actions_total']} | {c['stale_actions_total']} |",
            f"| Stale caught before execution | {s['invalidated_total']} | {c['invalidated_total']} |",
            f"| Inferences cancelled | {s['cancelled_total']} | {c['cancelled_total']} |",
            f"| Model calls / run | {s['model_calls_mean_per_run']} | {c['model_calls_mean_per_run']} |",
            f"| Cost proxy / run | {s['cost_proxy_mean_per_run']} | {c['cost_proxy_mean_per_run']} |",
        ]
        text = _replace_between(text, "<!-- MULTISEED:START -->",
                                "<!-- MULTISEED:END -->", "\n".join(mlines))
    if ablations:
        labels = {"sequential": "Sequential (traditional)",
                  "sequential+revalidate": "Sequential + pre-click revalidation",
                  "sequential+revalidate+early_exit":
                      "Sequential + revalidation + early exit",
                  "concurrent_no_speculation":
                      "Concurrent, no speculation (final transcript only)",
                  "concurrent": "Concurrent (full design)"}
        alines = ["| Variant | Tasks | p50 (s) | p95 (s) | Stale executed | "
                  "Caught before exec | Model calls |",
                  "|---|---|---|---|---|---|---|"]
        for name, r in ablations.items():
            alines.append(
                f"| {labels[name]} | {r['tasks_completed']} | "
                f"{r['latency_p50_s']} | {r['latency_p95_s']} | "
                f"{r['stale_actions_executed']} | "
                f"{r['invalidated_before_execution']} | {r['model_calls']} |")
        text = _replace_between(text, "<!-- ABLATION:START -->",
                                "<!-- ABLATION:END -->", "\n".join(alines))
    if sensitivity:
        slines = ["| Model latency (s) | Action token at (s) | Seq p50 | "
                  "Conc p50 | Seq p95 | Conc p95 | Seq stale | Conc stale |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in sensitivity:
            s, c = r["sequential"], r["concurrent"]
            slines.append(
                f"| {r['model_latency_s']} | {r['action_token_at_s']} | "
                f"{s['latency_p50_s']} | {c['latency_p50_s']} | "
                f"{s['latency_p95_s']} | {c['latency_p95_s']} | "
                f"{s['stale_actions_executed']} | "
                f"{c['stale_actions_executed']} |")
        text = _replace_between(text, "<!-- SENSITIVITY:START -->",
                                "<!-- SENSITIVITY:END -->", "\n".join(slines))
    readme.write_text(text)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5,
                        help="randomised scenarios in multi-seed aggregate")
    parser.add_argument("--no-multiseed", action="store_true")
    parser.add_argument("--no-ablations", action="store_true",
                        help="skip stronger-baseline/speculation ablations "
                             "and latency sensitivity sweep")
    args = parser.parse_args()

    scenario = benchmark_scenario()
    print("Running concurrent agent...")
    conc = await run_one(ConcurrentAgent, scenario)
    print("Running sequential baseline...")
    seq = await run_one(SequentialAgent, scenario)

    ablations = sensitivity = None
    if not args.no_ablations:
        print("Running ablations (5 variants, parallel)...")
        ablations = await run_ablations(scenario)
        print("Running latency sensitivity sweep 300ms-1.5s (parallel)...")
        sensitivity = await run_sensitivity()
    multi = None
    if not args.no_multiseed:
        print(f"Running multi-seed aggregate "
              f"(5 named + {args.seeds} random scenarios, both agents)...")
        multi = await run_multiseed(args.seeds)

    results = {
        "scenario": scenario.name,
        "duration_s": scenario.duration,
        "screen_fps": 30,
        "mock_model": {"latency_s": 0.45, "action_token_at_s": 0.22,
                       "seed": 7},
        "sequential": seq,
        "concurrent": conc,
        "multiseed": multi,
        "ablations": ablations,
        "sensitivity_sweep": sensitivity,
        "simulated_note": "Headline numbers are simulated by "
        "construction: mock model latency/action-token timing are "
        "chosen assumptions, not measured from a real model.",
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2))
    (HERE / "chart.svg").write_text(make_chart(seq, conc))
    if sensitivity:
        (HERE / "sensitivity.svg").write_text(
            make_sensitivity_chart(sensitivity))
    update_readme(seq, conc, multi, ablations, sensitivity)

    print(f"\n{'Metric':<46}{'Sequential':>12}{'Concurrent':>12}")
    for label, key in ROWS:
        print(f"{label:<46}{str(seq[key]):>12}{str(conc[key]):>12}")
    print("\nPer-task latency (s):")
    print("  sequential:", seq["latency_s_by_task"])
    print("  concurrent:", conc["latency_s_by_task"])
    if multi:
        print(f"\nMulti-seed aggregate ({multi['scenario_count']} scenarios):")
        for name in ("sequential", "concurrent"):
            print(f"  {name}:", json.dumps(multi[name]))
    if ablations:
        print("\nAblations:")
        for name, r in ablations.items():
            print(f"  {name}: p50={r['latency_p50_s']} p95={r['latency_p95_s']} "
                  f"stale={r['stale_actions_executed']} calls={r['model_calls']}")
    if sensitivity:
        print("\nSensitivity sweep:")
        for r in sensitivity:
            print(f"  latency={r['model_latency_s']}s "
                  f"seq p50={r['sequential']['latency_p50_s']} "
                  f"conc p50={r['concurrent']['latency_p50_s']}")
    print("\nWrote results.json, chart.svg, README tables.")


if __name__ == "__main__":
    asyncio.run(main())
