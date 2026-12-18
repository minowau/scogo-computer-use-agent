"""Concurrent agent and sequential baselines (incl. stronger variants)."""
from __future__ import annotations
import asyncio, random, time
from .intent import parse_target
from .metrics import Executor, Metrics, should_infer, validate_action
from .simulation import Scenario, ScenarioDriver, World
from .types import (DIFF_THRESHOLD, SCREEN_FPS, Action, CancellationToken,
                    Frame, InferenceCancelled, Instruction, LatestFrameQueue)

class BaseAgent:
    def __init__(self, world: World, model,
                 verbose: bool = False, screen_source=None,
                 safe_executor=None, time_scale: float = 1.0) -> None:
        self.world = world
        self.model = model
        self.verbose = verbose
        self.screen_source = screen_source
        self.safe_executor = safe_executor
        self.time_scale = time_scale
        self.metrics = Metrics()
        self.voice_queue: asyncio.Queue = asyncio.Queue()
        self.done = False
        self.start_time = time.monotonic()
        self.log_lines: list[str] = []
        self.executor = Executor(world, self.metrics, self.log)

    def elapsed(self) -> float:
        # Logical seconds: time_scale < 1 runs scenarios faster than
        # real time (multi-seed benchmark) with latencies reported in
        # scenario time.
        return (time.monotonic() - self.start_time) / self.time_scale

    def log(self, message: str) -> None:
        line = f"[{self.elapsed():5.2f}s] {message}"
        self.log_lines.append(line)
        if self.verbose:
            print(line, flush=True)


class ConcurrentAgent(BaseAgent):
    """observe / listen / infer / execute as four concurrent loops."""

    def __init__(self, *args, speculative: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.speculative = speculative
        self.mailbox = LatestFrameQueue()
        self.latest_frame: Frame | None = None
        self.instruction: Instruction | None = None
        self.current_token: CancellationToken | None = None
        self.attempted_generation = 0
        self.wake = asyncio.Event()
        self.action_queue: asyncio.Queue = asyncio.Queue()
        self._rng = random.Random(11)
        if self.safe_executor is None:
            from .safe_executor import SafeExecutor
            from .screen import SimulatedScreenSource
            self.safe_executor = SafeExecutor(
                screen_source=self.screen_source
                or SimulatedScreenSource(self.world),
                execute=False,   # dry-run default; --execute opts in
                current_generation=lambda: self.world.current_generation,
                log=self.log)

    async def run(self, scenario: Scenario) -> Metrics:
        driver = ScenarioDriver(scenario, self.world, self)
        tasks = [asyncio.create_task(driver.run()),
                 asyncio.create_task(self.observe_loop()),
                 asyncio.create_task(self.listen_loop()),
                 asyncio.create_task(self.infer_loop()),
                 asyncio.create_task(self.execute_loop())]
        await tasks[0]
        self.done = True
        for task in tasks[1:]:
            task.cancel()
        await asyncio.gather(*tasks[1:], return_exceptions=True)
        self.metrics.dropped_frames = self.mailbox.dropped
        return self.metrics

    async def observe_loop(self) -> None:
        last_version = self.world.version
        while not self.done:
            if self.world.version != last_version:
                diff = 0.9
                last_version = self.world.version
            else:
                # cursor blink / minor animation: below the gate
                diff = self._rng.uniform(0.01, 0.08)
            if self.screen_source is not None:
                cap = self.screen_source.capture()
                frame = Frame(cap.version, self.elapsed(),
                              dict(cap.elements or self.world.elements),
                              cap.diff_score, cap.image_png, cap.width,
                              cap.height, cap.frame_hash, cap.source)
                diff = cap.diff_score
            else:
                frame = self.world.snapshot(self.elapsed(), diff)
            self.latest_frame = frame
            self.mailbox.put(frame)          # overwrites stale frame
            self.metrics.frames_observed += 1
            if diff >= DIFF_THRESHOLD:
                self.wake.set()
            await asyncio.sleep(self.time_scale / SCREEN_FPS)

    async def listen_loop(self) -> None:
        while not self.done:
            try:
                event = await asyncio.wait_for(self.voice_queue.get(), 0.05)
            except asyncio.TimeoutError:
                continue
            if not self.speculative and not event.is_final:
                continue  # ablation: wait for final transcript
            target = parse_target(event.text)
            if target is None:
                continue
            if self.instruction is None or target != self.instruction.target:
                # New intent: cancel any in-flight inference for the old one.
                if self.current_token is not None:
                    self.current_token.cancel()
                    self.log(f"LISTEN cancelling in-flight inference "
                             f"(gen {self.instruction.generation if self.instruction else '-'})")
                self.instruction = Instruction(
                    generation=event.generation or self.world.current_generation,
                    target=target, text=event.text,
                    issued_at=event.timestamp, is_final=event.is_final)
                self.wake.set()              # speculative start on partial
            else:
                self.instruction.text = event.text
                self.instruction.is_final = self.instruction.is_final or event.is_final

    async def infer_loop(self) -> None:
        while not self.done:
            try:
                await asyncio.wait_for(self.wake.wait(), 0.05)
            except asyncio.TimeoutError:
                continue
            self.wake.clear()
            frame = self.mailbox.take() or self.latest_frame
            if frame is None or self.instruction is None:
                continue
            instruction = self.instruction
            ok, reason = should_infer(instruction, frame,
                                      self.executor.last_correct,
                                      self.attempted_generation)
            if not ok:
                if reason in ("gated_low_diff",
                              "already_executed_at_current_coords"):
                    self.metrics.gated_skips += 1
                continue
            self.attempted_generation = instruction.generation
            token = CancellationToken()
            self.current_token = token
            self.log(f"INFER gen {instruction.generation} '{instruction.target}' "
                     f"on frame v{frame.version} ({reason})")
            try:
                async for chunk in self.model.stream(frame, instruction, token):
                    if chunk["type"] != "action":
                        continue
                    action = chunk["action"]
                    reasons = validate_action(action, self.latest_frame,
                                              self.world.current_generation)
                    if reasons:
                        self.metrics.invalidated_actions += 1
                        self.log(f"INFER action invalidated ({', '.join(reasons)}); "
                                 f"re-grounding on latest frame")
                        self.attempted_generation = 0  # force re-infer
                        self.wake.set()
                    else:
                        # Execute as soon as the action is complete;
                        # do not wait for the rationale tokens.
                        self.action_queue.put_nowait(action)
                    break  # early exit from the stream either way
            except InferenceCancelled:
                self.metrics.cancelled_inferences += 1
                self.log(f"INFER gen {instruction.generation} cancelled")
                self.wake.set()
            finally:
                if self.current_token is token:
                    self.current_token = None

    async def execute_loop(self) -> None:
        while not self.done:
            try:
                action = await asyncio.wait_for(self.action_queue.get(), 0.05)
            except asyncio.TimeoutError:
                continue
            # Final check: RE-CAPTURE the screen fresh and revalidate
            # immediately before the click (safe_executor hook).
            result = self.safe_executor.execute_action(
                action, grounded_frame=self.latest_frame)
            self.metrics.revalidations = self.safe_executor.revalidations
            self.metrics.dry_run_clicks = self.safe_executor.dry_runs
            if result.status == "aborted":
                self.metrics.aborted_before_click += 1
                reasons = result.reasons
            else:
                reasons = []
            if reasons:
                self.metrics.invalidated_actions += 1
                self.log(f"EXECUTE discarded stale action ({', '.join(reasons)})")
                self.attempted_generation = 0
                self.wake.set()
                continue
            self.executor.execute(action, self.elapsed())
            self.wake.set()


class SequentialAgent(BaseAgent):
    """Traditional baseline: capture -> wait for final transcript ->
    model (full response) -> execute -> repeat.  No cancellation, no
    version check, no gating, no early exit.

    Stronger variants for attribution (ablations):
    revalidate=True adds a pre-click fresh-snapshot revalidation
    (discard + re-loop instead of clicking stale); early_exit=True
    also executes on the action token instead of waiting for the
    full response.  Still sequential: no speculation on partials,
    no cancellation, voice only drained between loops."""

    def __init__(self, *args, revalidate: bool = False,
                 early_exit: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.revalidate = revalidate
        self.early_exit = early_exit

    async def run(self, scenario: Scenario) -> Metrics:
        driver = ScenarioDriver(scenario, self.world, self)
        driver_task = asyncio.create_task(driver.run())
        instruction: Instruction | None = None
        idle = True   # waiting for the next final instruction
        captures = 0
        while not self.done:
            # Drain voice events only between loops (the sequential flaw:
            # anything said while the model runs is acted on late).
            while not self.voice_queue.empty():
                event = self.voice_queue.get_nowait()
                target = parse_target(event.text)
                if target and event.is_final and event.generation:
                    if instruction is None or event.generation != instruction.generation:
                        instruction = Instruction(
                            generation=event.generation,
                            target=target, text=event.text,
                            issued_at=self.world.instructions[event.generation].issued_at,
                            is_final=True)
                        idle = False
            if instruction is None or idle:
                await asyncio.sleep(0.01)
                continue
            frame = self.world.snapshot(self.elapsed(), diff_score=1.0)
            captures += 1
            self.metrics.frames_observed = captures
            self.log(f"SEQ   capture frame v{frame.version}, calling model "
                     f"for '{instruction.target}' (gen {instruction.generation})")
            action = None
            async for chunk in self.model.stream(frame, instruction,
                                                 CancellationToken()):
                if chunk["type"] == "action":
                    action = chunk["action"]   # but keep waiting for the rest
                    if self.early_exit:
                        break
            if action is not None and self.revalidate:
                fresh = self.world.snapshot(self.elapsed(), diff_score=1.0)
                self.metrics.revalidations += 1
                reasons = validate_action(action, fresh,
                                          self.world.current_generation)
                if reasons:
                    self.metrics.invalidated_actions += 1
                    self.metrics.aborted_before_click += 1
                    self.log(f"SEQ   pre-click revalidation discarded "
                             f"stale action ({', '.join(reasons)}); re-looping")
                    continue
            if action is not None:
                executed = self.executor.execute(action, self.elapsed())
                if not executed:
                    # Model proposed the same action again: task looks done,
                    # go back to waiting for the next instruction.  (This
                    # extra confirmation call is part of the baseline cost.)
                    idle = True
        await driver_task
        total_frames = int(scenario.duration * SCREEN_FPS)
        self.metrics.dropped_frames = max(0, total_frames - captures)
        return self.metrics

