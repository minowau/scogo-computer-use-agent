import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scogo_agent.core import (  # noqa: E402
    Action, CancellationToken, Frame, InferenceCancelled, Instruction,
    ConcurrentAgent, LatestFrameQueue, MockMultimodalModel, SequentialAgent,
    World, benchmark_scenario, parse_target, should_infer, summarise,
    validate_action,
)


def frame(version=1, submit=(800, 600), diff=0.9):
    return Frame(version, 0.0, {"submit": submit, "save": (720, 600)}, diff)


class TestLatestFrameQueue(unittest.TestCase):
    def test_latest_frame_wins_and_stale_are_dropped(self):
        q = LatestFrameQueue()
        for v in range(1, 31):          # 30 FPS producer
            q.put(frame(version=v))
        latest = q.take()               # ~2 FPS consumer
        self.assertEqual(latest.version, 30)
        self.assertEqual(q.dropped, 29)
        self.assertIsNone(q.take())


class TestCancellation(unittest.TestCase):
    def test_cancelled_token_aborts_model_stream(self):
        async def run():
            model = MockMultimodalModel(latency=0.45, action_at=0.22)
            token = CancellationToken()
            instr = Instruction(1, "submit", "click Submit", 0.0, True)
            chunks = []

            async def consume():
                async for chunk in model.stream(frame(), instr, token):
                    chunks.append(chunk)

            task = asyncio.create_task(consume())
            await asyncio.sleep(0.1)    # mid-generation
            token.cancel()
            with self.assertRaises(InferenceCancelled):
                await task
            self.assertEqual(model.cancelled, 1)
            self.assertFalse(any(c["type"] == "action" for c in chunks))
        asyncio.run(run())

    def test_action_arrives_before_full_latency(self):
        async def run():
            model = MockMultimodalModel(latency=0.45, action_at=0.22)
            instr = Instruction(1, "submit", "click Submit", 0.0, True)
            seen = []
            async for chunk in model.stream(frame(), instr, CancellationToken()):
                seen.append(chunk["type"])
                if chunk["type"] == "action":
                    break               # early exit, like the concurrent agent
            self.assertEqual(seen[-1], "action")
            self.assertEqual(model.completed, 0)  # rationale never waited for
        asyncio.run(run())


class TestVersionInvalidation(unittest.TestCase):
    def test_target_moved_invalidates(self):
        action = Action("submit", 800, 600, frame_version=1, generation=1)
        reasons = validate_action(action, frame(version=2, submit=(860, 640)),
                                  current_generation=1)
        self.assertEqual(reasons, ["target_moved"])

    def test_version_bump_alone_does_not_invalidate(self):
        # Banner appeared (v2) but Submit did not move: action still valid.
        action = Action("submit", 800, 600, frame_version=1, generation=1)
        self.assertEqual(validate_action(action, frame(version=2), 1), [])

    def test_superseded_generation_invalidates(self):
        action = Action("submit", 800, 600, frame_version=1, generation=1)
        reasons = validate_action(action, frame(), current_generation=2)
        self.assertEqual(reasons, ["superseded_instruction"])


class TestGating(unittest.TestCase):
    def test_low_diff_frame_is_gated(self):
        instr = Instruction(1, "submit", "click Submit", 0.0, True)
        ok, reason = should_infer(instr, frame(diff=0.03), {},
                                  attempted_generation=1)
        self.assertFalse(ok)
        self.assertEqual(reason, "gated_low_diff")

    def test_new_instruction_always_infers(self):
        instr = Instruction(2, "save", "click Save", 0.0, False)
        ok, _ = should_infer(instr, frame(diff=0.01), {},
                             attempted_generation=1)
        self.assertTrue(ok)

    def test_already_done_at_same_coords_skips(self):
        instr = Instruction(1, "submit", "click Submit", 0.0, True)
        ok, reason = should_infer(instr, frame(diff=0.9),
                                  {1: (800, 600)}, attempted_generation=1)
        self.assertFalse(ok)
        self.assertEqual(reason, "already_executed_at_current_coords")

    def test_target_moved_after_execution_reinfers(self):
        instr = Instruction(1, "submit", "click Submit", 0.0, True)
        ok, _ = should_infer(instr, frame(version=2, submit=(860, 640)),
                             {1: (800, 600)}, attempted_generation=1)
        self.assertTrue(ok)


class TestParseTarget(unittest.TestCase):
    def test_partial_and_change(self):
        self.assertEqual(parse_target("click Subm"), "submit")  # partial
        self.assertEqual(parse_target("click Submit"), "submit")
        self.assertEqual(parse_target("actually click Save"), "save")
        self.assertIsNone(parse_target("hello there"))


if __name__ == "__main__":
    unittest.main()


class TestStrongerBaselinesAndAblation(unittest.TestCase):
    def _run(self, agent):
        scenario = benchmark_scenario()
        asyncio.run(agent.run(scenario))
        return summarise(agent, scenario)

    def test_sequential_revalidate_no_stale(self):
        world = World()
        agent = SequentialAgent(world, MockMultimodalModel(seed=7),
                                revalidate=True)
        s = self._run(agent)
        self.assertEqual(s["stale_actions_executed"], 0)
        self.assertGreater(s["aborted_before_click"], 0)

    def test_sequential_revalidate_early_exit_no_stale(self):
        world = World()
        agent = SequentialAgent(world, MockMultimodalModel(seed=7),
                                revalidate=True, early_exit=True)
        s = self._run(agent)
        self.assertEqual(s["stale_actions_executed"], 0)

    def test_concurrent_no_speculation_completes(self):
        world = World()
        agent = ConcurrentAgent(world, MockMultimodalModel(seed=7),
                                speculative=False)
        s = self._run(agent)
        self.assertEqual(s["tasks_completed"], "4/4")
        self.assertEqual(s["stale_actions_executed"], 0)
