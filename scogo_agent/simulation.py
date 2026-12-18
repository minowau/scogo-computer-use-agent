"""Simulated world, mock model and scenario driver."""
from __future__ import annotations
import asyncio, random, time
from dataclasses import dataclass
from .intent import parse_target
from .types import Action, CancellationToken, Frame, InferenceCancelled, Instruction, VoiceEvent

class World:
    def __init__(self) -> None:
        self.elements = {
            "submit": (800, 600),
            "cancel": (640, 600),
            "save": (720, 600),
            "settings": (120, 80),
            "profile": (1180, 60),
        }
        self.version = 1
        self.current_generation = 0
        self.current_target: str | None = None
        self.instructions: dict[int, Instruction] = {}

    def snapshot(self, timestamp: float, diff_score: float) -> Frame:
        return Frame(self.version, timestamp, dict(self.elements), diff_score)

    def move_element(self, name: str, pos: tuple[int, int]) -> None:
        self.elements[name] = pos
        self.version += 1

    def add_element(self, name: str, pos: tuple[int, int]) -> None:
        self.elements[name] = pos
        self.version += 1

    def register_voice(self, event: VoiceEvent) -> bool:
        """Update ground-truth user intent.  Returns True if the intent
        (target) changed, i.e. a new generation started."""
        target = parse_target(event.text)
        if target is None:
            return False
        if target != self.current_target:
            self.current_generation += 1
            self.current_target = target
            self.instructions[self.current_generation] = Instruction(
                generation=self.current_generation,
                target=target,
                text=event.text,
                issued_at=event.timestamp,
                is_final=event.is_final,
            )
            return True
        instr = self.instructions[self.current_generation]
        instr.text = event.text
        instr.is_final = instr.is_final or event.is_final
        return False


# --------------------------------------------------------------------------
# Mock multimodal model: streaming tokens, action emitted early.
# --------------------------------------------------------------------------

class MockMultimodalModel:
    """Simulates a fast multimodal model.

    Total latency `latency` (default 450 ms, i.e. ~2 FPS), but the
    structured action token is complete at `action_at` (default 220 ms);
    rationale tokens keep streaming afterwards.  A concurrent agent can
    execute as soon as the action is complete and close the stream; a
    sequential agent waits for the whole response.
    Coordinates are grounded on the frame passed in, so they go stale if
    the UI moves while the model is generating.
    """

    INPUT_TOKENS_PER_CALL = 1200   # image + prompt, cost-proxy assumption
    OUTPUT_TOKENS_PER_CHUNK = 20
    TOTAL_CHUNKS = 8               # 1 thinking + 1 action + 6 rationale

    def __init__(self, latency: float = 0.45, action_at: float = 0.22,
                 jitter: float = 0.005, seed: int = 7) -> None:
        self.latency = latency
        self.action_at = action_at
        self.jitter = jitter
        self._rng = random.Random(seed)
        self.calls = 0
        self.completed = 0
        self.cancelled = 0
        self.chunks_emitted = 0

    async def _wait_until(self, start: float, offset: float,
                          token: CancellationToken) -> None:
        while True:
            token.raise_if_cancelled()
            remaining = start + offset - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.01, remaining))

    async def stream(self, frame: Frame, instruction: Instruction,
                     token: CancellationToken):
        self.calls += 1
        start = time.monotonic()
        scale = 1.0 + self._rng.uniform(-self.jitter, self.jitter) / self.latency
        try:
            await self._wait_until(start, 0.05 * scale, token)
            self.chunks_emitted += 1
            yield {"type": "text", "text": f"Looking for {instruction.target}..."}

            await self._wait_until(start, self.action_at * scale, token)
            x, y = frame.elements[instruction.target]
            self.chunks_emitted += 1
            yield {"type": "action",
                   "action": Action(instruction.target, x, y,
                                    frame.version, instruction.generation)}

            rationale_offsets = [self.action_at + (self.latency - self.action_at)
                                 * i / 6 for i in range(1, 7)]
            for offset in rationale_offsets:
                await self._wait_until(start, offset * scale, token)
                self.chunks_emitted += 1
                yield {"type": "text", "text": "..."}
            self.completed += 1
        except InferenceCancelled:
            self.cancelled += 1
            raise

    @property
    def cost_proxy_tokens(self) -> int:
        return (self.calls * self.INPUT_TOKENS_PER_CALL
                + self.chunks_emitted * self.OUTPUT_TOKENS_PER_CHUNK)

@dataclass
class Scenario:
    name: str
    duration: float
    events: list
    intended_targets: list          # tasks that should complete correctly


def benchmark_scenario() -> Scenario:
    return Scenario(
        name="benchmark",
        duration=6.2,
        intended_targets=["submit", "save", "settings", "profile"],
        events=[
            # Task 1: UI shifts while the model is generating coordinates
            (0.30, "voice", "click Subm", False),
            (0.45, "voice", "click Submit", True),
            (0.48, "move", "submit", (860, 640)),
            # Task 2: user changes their mind mid-task
            (1.80, "voice", "click Can", False),
            (1.92, "voice", "click Cancel", True),
            (1.98, "voice", "actually click Sa", False),
            (2.10, "voice", "actually click Save", True),
            # Task 3: stable UI
            (3.40, "voice", "open Sett", False),
            (3.52, "voice", "open Settings", True),
            # Irrelevant meaningful change (banner) - should not cost a call
            (4.15, "add", "banner", (600, 40)),
            # Task 4: UI shifts again during generation
            (4.90, "voice", "click Prof", False),
            (5.05, "voice", "click Profile", True),
            (5.08, "move", "profile", (1120, 90)),
        ],
    )


def demo_scenario() -> Scenario:
    return Scenario(
        name="demo",
        duration=3.4,
        intended_targets=["submit", "save"],
        events=[
            (0.30, "voice", "click Subm", False),
            (0.45, "voice", "click Submit", True),
            (0.48, "move", "submit", (860, 640)),
            (1.80, "voice", "click Can", False),
            (1.92, "voice", "click Cancel", True),
            (1.98, "voice", "actually click Sa", False),
            (2.10, "voice", "actually click Save", True),
        ],
    )


class ScenarioDriver:
    def __init__(self, scenario: Scenario, world: World, agent) -> None:
        self.scenario = scenario
        self.world = world
        self.agent = agent

    async def run(self) -> None:
        start = time.monotonic()
        self.agent.start_time = start
        scale = getattr(self.agent, "time_scale", 1.0)
        for event in sorted(self.scenario.events, key=lambda e: e[0]):
            delay = start + event[0] * scale - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            kind = event[1]
            if kind == "voice":
                _, _, text, is_final = event
                voice = VoiceEvent(event[0], text, is_final)
                changed = self.world.register_voice(voice)
                if parse_target(text) == self.world.current_target:
                    voice = VoiceEvent(event[0], text, is_final,
                                       self.world.current_generation)
                self.agent.log(f"VOICE {'final' if is_final else 'partial'}: "
                               f"{text!r}" + ("  <- intent changed" if changed else ""))
                self.agent.voice_queue.put_nowait(voice)
            elif kind == "move":
                _, _, name, pos = event
                self.world.move_element(name, pos)
                self.agent.log(f"UI    {name} moved to {pos} "
                               f"(frame v{self.world.version})")
            elif kind == "add":
                _, _, name, pos = event
                self.world.add_element(name, pos)
                self.agent.log(f"UI    {name} appeared at {pos} "
                               f"(frame v{self.world.version})")
        delay = start + self.scenario.duration * scale - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        self.agent.done = True
