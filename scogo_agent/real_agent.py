"""Continuous real-desktop agent: the four loops, wired for real.

Previously real mode was one-shot (capture -> model -> click).  This
runs observe / listen / infer / execute concurrently against a real
screen source, a real (or mock) model, an ASR/text transcript stream
and the SafeExecutor, until Ctrl-C or --duration:

  observe  RealScreenSource captures (in a worker thread) into the
           capacity-1 latest-frame mailbox; meaningful diff wakes infer
  listen   ASR partials/finals (or typed lines) -> intent parse;
           new target bumps generation + cancels in-flight inference
  infer    gated model calls on the latest frame; streaming action
           token -> bounds pre-check -> execute queue; model errors
           are logged and retried a bounded number of times
  execute  SafeExecutor: fresh re-capture, bounds, semantic
           re-grounding, dry-run unless --execute

Everything is injectable (screen source, model, executor, transcript
provider) so the full loop is testable headlessly with fakes.
"""
from __future__ import annotations
import asyncio
import re
import time

from .core import (DIFF_THRESHOLD, Action, CancellationToken, Frame,
                   InferenceCancelled, Instruction, LatestFrameQueue)
from .intent import parse_intent, parse_target
from .safe_executor import validate_coordinates

_VERB_RE = re.compile(
    r"^(?:please\s+)?(?:click|tap|press|open|select|choose|hit)\s+"
    r"(?:on\s+)?(?:the\s+)?(.+?)(?:\s+button)?\.?$", re.IGNORECASE)


def extract_target(text: str) -> str | None:
    """Known-target intent first; else free-form label after the verb
    ('click the Save button' -> 'save', 'open System Settings' ->
    'system settings') so real desktops aren't limited to 5 labels."""
    intent = parse_intent(text)
    if intent.ambiguous:
        return None
    match = _VERB_RE.match(text.strip())
    if match:
        label = re.sub(r"\s+", " ", match.group(1).strip().lower())
        # Prefer the fuller free-form label ("system settings") over a
        # known-target substring ("settings"); single-word labels and
        # corrections fall through to the structured parser.
        if label and " " in label and not intent.is_correction:
            return label
    target = parse_target(text)
    if target:
        return target
    if match:
        label = re.sub(r"\s+", " ", match.group(1).strip().lower())
        return label or None
    return None


class ContinuousRealAgent:
    def __init__(self, screen_source, model, transcript_provider,
                 executor=None, fps: float = 10.0, verbose: bool = True,
                 max_attempts_per_generation: int = 3,
                 diff_threshold: float = DIFF_THRESHOLD,
                 element_provider=None) -> None:
        self.screen_source = screen_source
        self.model = model
        self.transcript_provider = transcript_provider
        self.fps = fps
        self.verbose = verbose
        self.max_attempts = max_attempts_per_generation
        self.diff_threshold = diff_threshold
        self.element_provider = element_provider
        self.mailbox = LatestFrameQueue()
        self.latest_frame: Frame | None = None
        self.instruction: Instruction | None = None
        self.generation = 0
        self.current_token: CancellationToken | None = None
        self.wake = asyncio.Event()
        self.action_queue: asyncio.Queue = asyncio.Queue()
        self.done = False
        self.start_time = time.monotonic()
        self.log_lines: list[str] = []
        self.attempts: dict[int, int] = {}
        self.executed_generations: set[int] = set()
        self.stats = {"frames_observed": 0, "frames_dropped": 0,
                      "transcripts": 0, "instructions": 0,
                      "model_calls": 0, "model_errors": 0,
                      "actions_queued": 0, "bounds_rejected": 0,
                      "dry_run_clicks": 0, "real_clicks": 0,
                      "aborted_before_click": 0, "cancelled_inferences": 0}
        if executor is None:
            from .safe_executor import SafeExecutor
            executor = SafeExecutor(
                screen_source=screen_source, execute=False,
                current_generation=lambda: self.generation, log=self.log,
                element_provider=element_provider)
        self.executor = executor
        # Keep executor generation view in sync with this agent.
        self.executor.current_generation = lambda: self.generation

    def log(self, message: str) -> None:
        line = f"[{time.monotonic() - self.start_time:6.2f}s] {message}"
        self.log_lines.append(line)
        if self.verbose:
            print(line, flush=True)

    # -- loops -------------------------------------------------------------

    async def observe_loop(self) -> None:
        interval = 1.0 / max(0.1, self.fps)
        while not self.done:
            started = time.monotonic()
            try:
                cap = await asyncio.to_thread(self.screen_source.capture)
            except Exception as exc:
                self.log(f"OBSERVE capture failed: {exc}")
                await asyncio.sleep(max(interval, 0.5))
                continue
            elements = dict(getattr(cap, "elements", {}) or {})
            frame = Frame(cap.version, time.monotonic(), elements,
                          cap.diff_score, cap.image_png, cap.width,
                          cap.height, cap.frame_hash, cap.source)
            self.latest_frame = frame
            self.mailbox.put(frame)          # latest wins, drop stale
            self.stats["frames_observed"] += 1
            self.stats["frames_dropped"] = self.mailbox.dropped
            if cap.diff_score >= self.diff_threshold:
                self.wake.set()
            delay = interval - (time.monotonic() - started)
            if delay > 0:
                await asyncio.sleep(delay)

    async def listen_loop(self) -> None:
        try:
            async for event in self.transcript_provider.stream():
                if self.done:
                    break
                self.stats["transcripts"] += 1
                target = extract_target(event.text)
                self.log(f"LISTEN {'final' if event.is_final else 'partial'} "
                         f"[{event.provider}]: {event.text!r}"
                         + (f" -> target {target!r}" if target else ""))
                if target is None:
                    continue
                if self.instruction is None or target != self.instruction.target:
                    if self.current_token is not None:
                        self.current_token.cancel()
                        self.log("LISTEN cancelling in-flight inference "
                                 f"(gen {self.generation})")
                    self.generation += 1
                    self.instruction = Instruction(
                        generation=self.generation, target=target,
                        text=event.text, issued_at=time.monotonic(),
                        is_final=event.is_final)
                    self.stats["instructions"] += 1
                    self.wake.set()          # speculative on partial
                else:
                    self.instruction.text = event.text
                    self.instruction.is_final = \
                        self.instruction.is_final or event.is_final
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.log(f"LISTEN transcript stream failed: {exc}")

    def _enrich_elements(self, frame: Frame) -> Frame:
        """Populate frame.elements from the semantic map when the
        capture has none (real screenshots): lets the mock model and
        target-moved checks work, and documents what was visible."""
        if frame.elements or self.element_provider is None:
            return frame
        try:
            element_map = self.element_provider.element_map(frame)
        except Exception:
            return frame
        return Frame(frame.version, frame.timestamp,
                     element_map.as_coord_dict(), frame.diff_score,
                     frame.image_png, frame.width, frame.height,
                     frame.frame_hash, frame.source)

    async def infer_loop(self) -> None:
        while not self.done:
            try:
                await asyncio.wait_for(self.wake.wait(), 0.05)
            except asyncio.TimeoutError:
                continue
            self.wake.clear()
            instruction = self.instruction
            frame = self.mailbox.take() or self.latest_frame
            if instruction is None or frame is None:
                continue
            if instruction.generation in self.executed_generations:
                continue                     # already done; gated
            attempts = self.attempts.get(instruction.generation, 0)
            if attempts >= self.max_attempts:
                continue                     # bounded retries
            self.attempts[instruction.generation] = attempts + 1
            frame = await asyncio.to_thread(self._enrich_elements, frame)
            token = CancellationToken()
            self.current_token = token
            self.stats["model_calls"] += 1
            self.log(f"INFER gen {instruction.generation} "
                     f"{instruction.target!r} on frame v{frame.version} "
                     f"(attempt {attempts + 1}/{self.max_attempts})")
            try:
                async for chunk in self.model.stream(frame, instruction, token):
                    if chunk["type"] != "action":
                        continue
                    action: Action = chunk["action"]
                    if action.generation != self.generation:
                        self.log("INFER discarding superseded action")
                        break
                    bounds = validate_coordinates(
                        action.x, action.y, frame.width, frame.height,
                        getattr(self.executor, "margin", 0))
                    if bounds:
                        self.stats["bounds_rejected"] += 1
                        self.log(f"INFER action rejected ({', '.join(bounds)}): "
                                 f"({action.x},{action.y}) outside "
                                 f"{frame.width}x{frame.height}")
                        break
                    self.action_queue.put_nowait((action, frame))
                    self.stats["actions_queued"] += 1
                    break                    # early exit on action token
            except InferenceCancelled:
                self.stats["cancelled_inferences"] += 1
                self.log(f"INFER gen {instruction.generation} cancelled")
                self.wake.set()
            except Exception as exc:
                self.stats["model_errors"] += 1
                self.log(f"INFER model error: {exc}")
                if self.attempts.get(instruction.generation, 0) < self.max_attempts:
                    await asyncio.sleep(0.2)
                    self.wake.set()
            finally:
                if self.current_token is token:
                    self.current_token = None

    async def execute_loop(self) -> None:
        while not self.done:
            try:
                action, grounded = await asyncio.wait_for(
                    self.action_queue.get(), 0.05)
            except asyncio.TimeoutError:
                continue
            if action.generation in self.executed_generations:
                continue  # duplicate queued before first click landed
            # SafeExecutor re-captures + bounds + semantic-checks; run in
            # a thread because capture/OCR may block.
            result = await asyncio.to_thread(
                self.executor.execute_action, action, grounded)
            if result.status == "aborted":
                self.stats["aborted_before_click"] += 1
                if action.generation == self.generation and \
                        self.attempts.get(action.generation, 0) < self.max_attempts:
                    self.log("EXECUTE re-grounding after abort")
                    self.wake.set()
            else:
                if result.status == "dry_run":
                    self.stats["dry_run_clicks"] += 1
                else:
                    self.stats["real_clicks"] += 1
                self.executed_generations.add(action.generation)

    # -- lifecycle ---------------------------------------------------------

    async def run(self, duration: float | None = None) -> dict:
        """Run all four loops until duration elapses, the transcript
        stream ends AND no work is pending (text/file mode), or
        cancellation (Ctrl-C handled by the CLI)."""
        self.start_time = time.monotonic()
        tasks = [asyncio.create_task(self.observe_loop()),
                 asyncio.create_task(self.listen_loop()),
                 asyncio.create_task(self.infer_loop()),
                 asyncio.create_task(self.execute_loop())]
        try:
            if duration is not None:
                await asyncio.sleep(duration)
            else:
                # Continuous: run until listen ends (file/stdin EOF) and
                # queues drain, or forever for mic ASR (Ctrl-C to stop).
                await tasks[1]
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline:
                    pending = (self.instruction is not None
                               and self.instruction.generation
                               not in self.executed_generations
                               and self.attempts.get(
                                   self.instruction.generation, 0)
                               < self.max_attempts)
                    if not pending and self.action_queue.empty():
                        break
                    await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            self.log("Stopping (cancelled).")
            raise
        finally:
            self.done = True
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.stats["frames_dropped"] = self.mailbox.dropped
        return dict(self.stats)
