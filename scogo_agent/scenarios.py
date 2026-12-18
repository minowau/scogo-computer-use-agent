"""Varied + randomised scenarios for multi-seed benchmarking."""

from __future__ import annotations

import random

from .core import Scenario, benchmark_scenario, demo_scenario  # noqa: F401

TARGETS = ["submit", "save", "settings", "profile", "cancel"]
POSITIONS = [(300, 300), (500, 420), (900, 300), (1000, 650), (200, 650),
             (760, 180)]


def rapid_mind_changes() -> Scenario:
    return Scenario("rapid_mind_changes", 4.6, [
        (0.30, "voice", "click Subm", False),
        (0.42, "voice", "no, click Save not Submit", True),
        (1.60, "voice", "open Sett", False),
        (1.72, "voice", "actually open Profile instead", True),
        (3.00, "voice", "click Can", False),
        (3.12, "voice", "wait, click Submit", True),
    ], ["save", "profile", "submit"])


def moving_targets() -> Scenario:
    return Scenario("moving_targets", 5.2, [
        (0.30, "voice", "click Save", True),
        (0.40, "move", "save", (500, 420)),
        (1.80, "voice", "click Settings", True),
        (1.90, "move", "settings", (300, 300)),
        (3.30, "voice", "click Profile", True),
        (3.38, "move", "profile", (1000, 650)),
        (3.55, "move", "profile", (900, 300)),
    ], ["save", "settings", "profile"])


def noisy_banner() -> Scenario:
    return Scenario("noisy_banner", 4.6, [
        (0.30, "voice", "click Submit", True),
        (0.90, "add", "banner", (600, 40)),
        (1.30, "add", "toast", (1100, 700)),
        (1.90, "voice", "click Save", True),
        (2.60, "add", "popup", (640, 400)),
        (3.20, "voice", "open Settings", True),
    ], ["submit", "save", "settings"])


def simultaneous_race() -> Scenario:
    """UI move and instruction change at the same instant."""
    return Scenario("simultaneous_race", 3.6, [
        (0.30, "voice", "click Submit", True),
        (0.45, "move", "submit", (860, 640)),
        (0.45, "voice", "no, click Save not Submit", True),
        (1.90, "voice", "click Profile", True),
        (2.02, "move", "profile", (900, 300)),
        (2.02, "voice", "actually click Settings instead", True),
    ], ["save", "settings"])


def random_scenario(seed: int, n_tasks: int = 4) -> Scenario:
    """Deterministic randomised scenario: each task may include a
    partial, a mid-generation move, and/or a mind-change."""
    rng = random.Random(seed)
    events, intended = [], []
    t = 0.3
    pool = TARGETS[:]
    rng.shuffle(pool)
    for i in range(n_tasks):
        target = pool[i % len(pool)]
        if rng.random() < 0.7:
            events.append((t, "voice",
                           f"click {target[:max(2, len(target) - 2)].title()}",
                           False))
            t += rng.uniform(0.08, 0.16)
        if rng.random() < 0.35:      # mind-change to a different target
            other = rng.choice([x for x in TARGETS if x != target])
            events.append((t, "voice", f"click {other.title()}", True))
            t += rng.uniform(0.05, 0.14)
            events.append((t, "voice",
                           f"no, click {target.title()} not {other.title()}",
                           True))
        else:
            events.append((t, "voice", f"click {target.title()}", True))
        if rng.random() < 0.55:      # UI moves during generation
            events.append((t + rng.uniform(0.03, 0.15), "move", target,
                           rng.choice(POSITIONS)))
        if rng.random() < 0.3:
            events.append((t + 0.5, "add", f"banner{i}", (600, 40)))
        intended.append(target)
        t += rng.uniform(1.25, 1.55)
    return Scenario(f"random_seed{seed}", t + 0.6, events, intended)


def all_scenarios() -> dict:
    scenarios = [benchmark_scenario(), rapid_mind_changes(),
                 moving_targets(), noisy_banner(), simultaneous_race()]
    return {s.name: s for s in scenarios}
