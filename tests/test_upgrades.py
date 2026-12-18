import asyncio
import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scogo_agent.core import (  # noqa: E402
    Action, CancellationToken, ConcurrentAgent, Frame, Instruction,
    MockMultimodalModel, World, summarise, validate_action)
from scogo_agent.intent import parse_intent, parse_target  # noqa: E402
from scogo_agent.model_adapter import (  # noqa: E402
    ModelAdapterError, OpenAICompatibleVisionModel, extract_action_json,
    make_model, parse_sse_delta)
from scogo_agent.safe_executor import RecordingMouse, SafeExecutor  # noqa: E402
from scogo_agent.scenarios import (  # noqa: E402
    all_scenarios, random_scenario, simultaneous_race)
from scogo_agent.screen import (  # noqa: E402
    CapturedFrame, RealScreenSource, ScreenCaptureUnavailable,
    SimulatedScreenSource, average_hash, hash_distance, make_screen_source)


class TestIntentParser(unittest.TestCase):
    def test_negation_correction(self):
        intent = parse_intent("no, click save not submit")
        self.assertEqual(intent.target, "save")
        self.assertEqual(intent.negated_targets, ("submit",))
        self.assertGreaterEqual(intent.confidence, 0.9)

    def test_dont_click_x_click_y(self):
        self.assertEqual(parse_target("don't click submit, click save"),
                         "save")

    def test_only_negated_is_ambiguous(self):
        intent = parse_intent("not submit")
        self.assertIsNone(intent.target)
        self.assertTrue(intent.ambiguous)

    def test_two_positive_without_correction_is_ambiguous(self):
        intent = parse_intent("click save and submit")
        self.assertTrue(intent.ambiguous)
        self.assertEqual(set(intent.alternatives), {"save", "submit"})
        self.assertIsNone(parse_target("click save and submit"))

    def test_correction_last_wins(self):
        self.assertEqual(
            parse_target("click cancel, actually save instead"), "save")

    def test_partial_and_verb(self):
        intent = parse_intent("open sett")
        self.assertEqual(intent.target, "settings")
        self.assertEqual(intent.verb, "open")
        self.assertTrue(intent.is_partial)


class TestScreenSource(unittest.TestCase):
    def test_simulated_capture_contract(self):
        world = World()
        source = SimulatedScreenSource(world)
        cap = source.capture()
        self.assertEqual(cap.source, "simulated")
        self.assertEqual(cap.elements["submit"], (800, 600))
        world.move_element("submit", (860, 640))
        cap2 = source.capture()
        self.assertEqual(cap2.version, cap.version + 1)
        self.assertGreater(cap2.diff_score, 0.5)

    def test_hash_distance(self):
        self.assertEqual(hash_distance("0" * 16, "0" * 16), 0.0)
        self.assertEqual(hash_distance("f" * 16, "0" * 16), 1.0)
        self.assertEqual(len(average_hash([128] * 64)), 16)

    def test_real_source_graceful_without_backend_or_display(self):
        # Either a backend exists and capture fails cleanly (headless),
        # or construction raises with install instructions. Never an
        # obscure crash, and the simulated fallback always works.
        try:
            source = RealScreenSource()
            cap = source.capture()
            self.assertGreater(cap.width, 0)
            self.assertTrue(cap.image_png)
        except ScreenCaptureUnavailable as exc:
            self.assertTrue(str(exc))
        fallback = make_screen_source(real=False, world=World())
        self.assertEqual(fallback.capture().source, "simulated")

    def test_region_hash_changes_when_region_changes(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        def png(colour):
            img = Image.new("RGB", (200, 200), colour)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        dark = CapturedFrame(1, 0.0, png((0, 0, 0)), 200, 200, "0" * 16,
                             0.0, "test")
        # Half-black/half-white changes the average hash of the region.
        img = Image.new("RGB", (200, 200), (0, 0, 0))
        for x in range(100, 200):
            for y in range(200):
                img.putpixel((x, y), (255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        mixed = CapturedFrame(2, 0.0, buf.getvalue(), 200, 200, "0" * 16,
                              0.0, "test")
        self.assertIsNotNone(dark.region_hash(100, 100))
        self.assertGreater(
            hash_distance(dark.region_hash(100, 100),
                          mixed.region_hash(100, 100)), 0.25)


def fake_sse_transport(lines, captured=None):
    def transport(url, headers, payload, timeout):
        if captured is not None:
            captured.update(url=url, headers=headers, payload=payload)
        yield from lines
    return transport


def sse(text):
    return "data: " + json.dumps(
        {"choices": [{"delta": {"content": text}}]})


class TestModelAdapter(unittest.TestCase):
    def test_streaming_action_extracted_early(self):
        captured = {}
        lines = [sse('{"target": "save", "x": 720,'), sse(' "y": 600}'),
                 sse(" rationale follows"), "data: [DONE]"]
        model = OpenAICompatibleVisionModel(
            api_key="test-key", model="vision-x",
            base_url="https://example.invalid/v1",
            transport=fake_sse_transport(lines, captured))
        frame = Frame(3, 0.0, {"save": (720, 600)}, 0.9)
        instr = Instruction(1, "save", "click Save", 0.0, True)

        async def run():
            chunks = []
            async for chunk in model.stream(frame, instr,
                                            CancellationToken()):
                chunks.append(chunk)
                if chunk["type"] == "action":
                    break        # early exit, like the concurrent agent
            return chunks
        chunks = asyncio.run(run())
        action = chunks[-1]["action"]
        self.assertEqual((action.target, action.x, action.y),
                         ("save", 720, 600))
        self.assertEqual(action.frame_version, 3)
        self.assertEqual(captured["url"],
                         "https://example.invalid/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"],
                         "Bearer test-key")
        self.assertTrue(captured["payload"]["stream"])

    def test_screenshot_sent_as_image(self):
        captured = {}
        model = OpenAICompatibleVisionModel(
            api_key="k", transport=fake_sse_transport(
                [sse('{"target":"save","x":1,"y":2}'), "data: [DONE]"],
                captured))
        frame = Frame(1, 0.0, {}, 0.9, image_png=b"\x89PNGfake")
        instr = Instruction(1, "save", "click Save", 0.0, True)
        asyncio.run(_drain(model, frame, instr))
        content = captured["payload"]["messages"][1]["content"]
        self.assertTrue(any(c["type"] == "image_url" and
                            c["image_url"]["url"].startswith(
                                "data:image/png;base64,")
                            for c in content))

    def test_no_key_raises_and_make_model_falls_back(self):
        import os
        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            with self.assertRaises(ModelAdapterError):
                OpenAICompatibleVisionModel(api_key="")
            self.assertIsInstance(make_model(real=True),
                                  MockMultimodalModel)
        finally:
            if old is not None:
                os.environ["OPENAI_API_KEY"] = old

    def test_cancellation_aborts_stream(self):
        def slow_transport(url, headers, payload, timeout):
            yield sse("thinking")
            import time
            time.sleep(0.3)
            yield sse('{"target":"save","x":1,"y":2}')
        model = OpenAICompatibleVisionModel(
            api_key="k", transport=slow_transport)
        frame = Frame(1, 0.0, {"save": (1, 2)}, 0.9)
        instr = Instruction(1, "save", "click Save", 0.0, True)
        token = CancellationToken()

        async def run():
            async def consume():
                async for _ in model.stream(frame, instr, token):
                    pass
            task = asyncio.create_task(consume())
            await asyncio.sleep(0.05)
            token.cancel()
            with self.assertRaises(Exception):
                await task
        asyncio.run(run())
        self.assertEqual(model.cancelled, 1)

    def test_parse_helpers(self):
        self.assertEqual(parse_sse_delta(sse("hi")), "hi")
        self.assertIsNone(parse_sse_delta("data: [DONE]"))
        self.assertEqual(
            extract_action_json('pre {"target":"save","x":1,"y":2} post'),
            {"target": "save", "x": 1, "y": 2})
        self.assertIsNone(extract_action_json('{"target":"save","x":1'))


async def _drain(model, frame, instr):
    async for _ in model.stream(frame, instr, CancellationToken()):
        pass


class TestSafeExecutor(unittest.TestCase):
    def test_dry_run_default_revalidates_fresh(self):
        world = World()
        mouse = RecordingMouse()
        executor = SafeExecutor(
            screen_source=SimulatedScreenSource(world), execute=False,
            mouse=mouse, current_generation=lambda: 1)
        result = executor.execute_action(Action("save", 720, 600, 1, 1))
        self.assertEqual(result.status, "dry_run")
        self.assertTrue(result.revalidated)
        self.assertEqual(mouse.clicks, [])       # nothing really clicked
        self.assertEqual(executor.revalidations, 1)

    def test_aborts_when_target_moved_after_grounding(self):
        world = World()
        executor = SafeExecutor(
            screen_source=SimulatedScreenSource(world), execute=True,
            mouse=RecordingMouse(), current_generation=lambda: 1)
        action = Action("submit", 800, 600, 1, 1)   # grounded coords
        world.move_element("submit", (860, 640))     # UI moves after
        result = executor.execute_action(action)
        self.assertEqual(result.status, "aborted")
        self.assertIn("target_moved", result.reasons)
        self.assertEqual(executor.mouse.clicks, [])

    def test_aborts_when_superseded_and_execute_clicks_when_valid(self):
        world = World()
        mouse = RecordingMouse()
        executor = SafeExecutor(
            screen_source=SimulatedScreenSource(world), execute=True,
            mouse=mouse, current_generation=lambda: 2)
        stale = executor.execute_action(Action("save", 720, 600, 1, 1))
        self.assertEqual(stale.status, "aborted")
        self.assertIn("superseded_instruction", stale.reasons)
        fresh = executor.execute_action(Action("save", 720, 600, 1, 2))
        self.assertEqual(fresh.status, "executed")
        self.assertEqual(mouse.clicks, [(720, 600)])


class TestSimultaneousRace(unittest.TestCase):
    def test_validate_reports_both_reasons(self):
        action = Action("submit", 800, 600, frame_version=1, generation=1)
        frame = Frame(2, 0.0, {"submit": (860, 640)}, 0.9)
        reasons = validate_action(action, frame, current_generation=2)
        self.assertEqual(set(reasons),
                         {"superseded_instruction", "target_moved"})

    def test_simultaneous_move_and_cancel_no_stale(self):
        async def run():
            world = World()
            agent = ConcurrentAgent(
                world, MockMultimodalModel(latency=0.225, action_at=0.11,
                                           seed=3),
                time_scale=0.5)
            scenario = simultaneous_race()
            await agent.run(scenario)
            return summarise(agent, scenario)
        summary = asyncio.run(run())
        self.assertEqual(summary["stale_actions_executed"], 0)
        self.assertEqual(summary["tasks_completed"], "2/2")
        self.assertGreaterEqual(summary["pre_click_revalidations"], 2)


class TestScenarios(unittest.TestCase):
    def test_named_and_random_scenarios_well_formed(self):
        for scenario in list(all_scenarios().values()) + \
                [random_scenario(seed) for seed in range(1, 6)]:
            self.assertTrue(scenario.intended_targets)
            times = [e[0] for e in scenario.events]
            self.assertEqual(times, sorted(times))
            self.assertLess(max(times), scenario.duration)

    def test_random_scenario_deterministic(self):
        self.assertEqual(random_scenario(4).events,
                         random_scenario(4).events)
        self.assertNotEqual(random_scenario(4).events,
                            random_scenario(5).events)


if __name__ == "__main__":
    unittest.main()
