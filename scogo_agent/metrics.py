"""Metrics, executor scoring, validation/gating and summarise()."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from .types import Action, Frame, Instruction, DIFF_THRESHOLD

@dataclass
class Metrics:
    actions_executed: list = field(default_factory=list)
    stale_actions: int = 0
    invalidated_actions: int = 0     # caught before execution (concurrent)
    cancelled_inferences: int = 0
    gated_skips: int = 0             # model calls avoided by gating
    frames_observed: int = 0
    dropped_frames: int = 0
    first_correct_latency: dict = field(default_factory=dict)  # gen -> sec
    revalidations: int = 0           # fresh re-captures before clicking
    aborted_before_click: int = 0    # revalidation caught a stale action
    dry_run_clicks: int = 0

    def percentile(self, pct: float) -> float | None:
        values = sorted(self.first_correct_latency.values())
        if not values:
            return None
        rank = max(1, math.ceil(pct / 100 * len(values)))  # nearest-rank
        return values[rank - 1]


class Executor:
    """Executes actions and scores them against ground truth at the
    moment of execution.  Identical repeat actions are deduplicated."""

    def __init__(self, world: World, metrics: Metrics, log) -> None:
        self.world = world
        self.metrics = metrics
        self.log = log
        self._last_executed: tuple | None = None
        self.last_correct: dict[int, tuple[int, int]] = {}

    def execute(self, action: Action, elapsed: float) -> bool:
        key = (action.generation, action.target, action.x, action.y)
        if key == self._last_executed:
            return False
        self._last_executed = key

        correct = (
            action.generation == self.world.current_generation
            and action.target == self.world.current_target
            and self.world.elements.get(action.target) == (action.x, action.y)
        )
        record = {
            "t": round(elapsed, 3),
            "target": action.target,
            "x": action.x,
            "y": action.y,
            "generation": action.generation,
            "frame_version": action.frame_version,
            "correct": correct,
        }
        self.metrics.actions_executed.append(record)
        if correct:
            self.last_correct[action.generation] = (action.x, action.y)
            if action.generation not in self.metrics.first_correct_latency:
                issued = self.world.instructions[action.generation].issued_at
                self.metrics.first_correct_latency[action.generation] = elapsed - issued
            self.log(f"EXECUTE click {action.target} @ ({action.x},{action.y}) ✓")
        else:
            self.metrics.stale_actions += 1
            self.log(f"EXECUTE click {action.target} @ ({action.x},{action.y}) "
                     f"✗ STALE (gen {action.generation}, "
                     f"current gen {self.world.current_generation}, "
                     f"target now at {self.world.elements.get(action.target)})")
        return True


def validate_action(action: Action, latest_frame: Frame | None,
                    current_generation: int) -> list[str]:
    """Re-ground check before execution.  A frame-version bump alone does
    not invalidate an action; only a superseded instruction or the target
    actually having moved does."""
    reasons = []
    if action.generation != current_generation:
        reasons.append("superseded_instruction")
    if latest_frame is not None:
        if latest_frame.elements.get(action.target) != (action.x, action.y):
            reasons.append("target_moved")
    return reasons


def should_infer(instruction: Instruction | None, frame: Frame,
                 last_correct: dict, attempted_generation: int,
                 threshold: float = DIFF_THRESHOLD) -> tuple[bool, str]:
    """Keyframe / relevance gating: spend a model call only on a new
    instruction or a meaningful change that affects the target."""
    if instruction is None:
        return False, "no_instruction"
    done_at = last_correct.get(instruction.generation)
    if done_at is not None and frame.elements.get(instruction.target) == done_at:
        return False, "already_executed_at_current_coords"
    if instruction.generation != attempted_generation:
        return True, "new_instruction"
    if frame.diff_score >= threshold:
        return True, "meaningful_change"
    return False, "gated_low_diff"

def summarise(agent, scenario) -> dict:
    metrics, model = agent.metrics, agent.model
    intended_gens = [gen for gen, instr in agent.world.instructions.items()
                     if instr.target in scenario.intended_targets]
    latencies = {agent.world.instructions[g].target:
                 round(metrics.first_correct_latency[g], 3)
                 for g in intended_gens if g in metrics.first_correct_latency}
    values = sorted(latencies.values())
    def pct(p):
        if not values:
            return None
        return values[max(1, math.ceil(p / 100 * len(values))) - 1]
    return {
        "tasks_completed": f"{len(latencies)}/{len(scenario.intended_targets)}",
        "latency_s_by_task": latencies,
        "latency_p50_s": pct(50),
        "latency_p95_s": pct(95),
        "actions_executed": len(metrics.actions_executed),
        "stale_actions_executed": metrics.stale_actions,
        "invalidated_before_execution": metrics.invalidated_actions,
        "cancelled_inferences": metrics.cancelled_inferences,
        "model_calls": model.calls,
        "model_calls_completed": model.completed,
        "model_calls_cancelled": model.cancelled,
        "gated_skips": metrics.gated_skips,
        "frames_observed_or_captured": metrics.frames_observed,
        "frames_dropped_or_skipped": metrics.dropped_frames,
        "cost_proxy_tokens": model.cost_proxy_tokens,
        "pre_click_revalidations": metrics.revalidations,
        "aborted_before_click": metrics.aborted_before_click,
        "dry_run_clicks": metrics.dry_run_clicks,
        "actions": metrics.actions_executed,
    }
