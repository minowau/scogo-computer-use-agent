import asyncio
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scogo_agent.asr import (  # noqa: E402
    ASRUnavailable, FakeMic, FasterWhisperASR, OpenAIWhisperASR,
    TextInputASR, TranscriptEvent, VoskASR, make_asr, pcm_to_wav,
    wav_to_pcm)
from scogo_agent.core import Action, Frame, MockMultimodalModel  # noqa: E402
from scogo_agent.elements import (  # noqa: E402
    Element, ElementMap, ElementProviderUnavailable, OCRElementProvider,
    StaticElementMapProvider, UITreeElementProvider,
    make_element_provider, semantic_revalidate)
from scogo_agent.real_agent import ContinuousRealAgent, extract_target  # noqa: E402
from scogo_agent.safe_executor import (  # noqa: E402
    RecordingMouse, SafeExecutor, validate_coordinates)
from scogo_agent.screen import CapturedFrame  # noqa: E402


def frame(elements=None, width=1280, height=800, version=1):
    return CapturedFrame(version, 0.0, None, width, height, "0" * 16,
                         0.9, "test", elements or {})


class FakeScreenSource:
    """Synthetic desktop: elements dict the test can mutate."""
    name = "fake-desktop"
    def __init__(self, elements, width=1280, height=800):
        self.elements = dict(elements)
        self.width, self.height = width, height
        self.version = 1
        self.captures = 0
    def capture(self):
        self.captures += 1
        return CapturedFrame(self.version, 0.0, None, self.width,
                             self.height, "0" * 16, 0.9, self.name,
                             dict(self.elements))


# ---------------------------------------------------------------- bounds
class TestCoordinateBounds(unittest.TestCase):
    def test_valid_point(self):
        self.assertEqual(validate_coordinates(720, 600, 1280, 800), [])
        self.assertEqual(validate_coordinates(0, 0, 1280, 800), [])
        self.assertEqual(validate_coordinates(1279, 799, 1280, 800), [])

    def test_out_of_bounds_and_negative(self):
        for x, y in [(-1, 100), (100, -5), (1280, 100), (100, 800),
                     (99999, 99999)]:
            self.assertEqual(validate_coordinates(x, y, 1280, 800),
                             ["coordinate_out_of_bounds"], (x, y))

    def test_non_finite_and_non_number(self):
        self.assertEqual(validate_coordinates(math.nan, 1, 1280, 800),
                         ["coordinate_not_finite"])
        self.assertEqual(validate_coordinates(1, math.inf, 1280, 800),
                         ["coordinate_not_finite"])
        self.assertEqual(validate_coordinates("10", 1, 1280, 800),
                         ["coordinate_not_a_number"])
        self.assertEqual(validate_coordinates(True, 1, 1280, 800),
                         ["coordinate_not_a_number"])

    def test_margin(self):
        self.assertEqual(validate_coordinates(5, 400, 1280, 800, margin=10),
                         ["coordinate_out_of_bounds"])
        self.assertEqual(validate_coordinates(10, 400, 1280, 800, margin=10),
                         [])
        self.assertEqual(validate_coordinates(1275, 400, 1280, 800, margin=10),
                         ["coordinate_out_of_bounds"])
        self.assertEqual(validate_coordinates(100, 100, 1280, 800, margin=-1),
                         ["invalid_margin"])

    def test_unknown_dimensions(self):
        self.assertEqual(validate_coordinates(1, 1, None, None),
                         ["screen_dimensions_unknown"])

    def test_executor_rejects_out_of_bounds_before_click(self):
        source = FakeScreenSource({"save": (720, 600)})
        mouse = RecordingMouse()
        executor = SafeExecutor(screen_source=source, execute=True,
                                mouse=mouse, current_generation=lambda: 1)
        result = executor.execute_action(Action("save", 5000, 600, 1, 1))
        self.assertEqual(result.status, "aborted")
        self.assertIn("coordinate_out_of_bounds", result.reasons)
        self.assertTrue(result.bounds_checked)
        self.assertEqual(mouse.clicks, [])
        self.assertEqual(executor.bounds_rejections, 1)
        nan_result = executor.execute_action(
            Action("save", float("nan"), 600, 1, 1))
        self.assertIn("coordinate_not_finite", nan_result.reasons)
        self.assertEqual(mouse.clicks, [])


# ---------------------------------------------------------------- semantic
class TestSemanticRevalidation(unittest.TestCase):
    def test_verified_nearby(self):
        provider = StaticElementMapProvider(
            [Element("Save", 725, 598, 80, 30, 0.92, "static")])
        result = semantic_revalidate(Action("save", 720, 600, 1, 1),
                                     frame(), provider)
        self.assertEqual(result.status, "verified")
        self.assertAlmostEqual(result.confidence, 0.92)
        self.assertLess(result.distance, 10)

    def test_moved_far_is_mismatch_with_found_coords(self):
        provider = StaticElementMapProvider({"save": (200, 200)})
        result = semantic_revalidate(Action("save", 720, 600, 1, 1),
                                     frame(), provider)
        self.assertEqual(result.status, "mismatch")
        self.assertIn("semantic_target_moved", result.reasons)
        self.assertEqual((result.found.x, result.found.y), (200, 200))

    def test_not_found_and_low_confidence(self):
        provider = StaticElementMapProvider({"cancel": (640, 600)})
        result = semantic_revalidate(Action("save", 720, 600, 1, 1),
                                     frame(), provider)
        self.assertIn("semantic_target_not_found", result.reasons)
        weak = StaticElementMapProvider(
            [Element("Save", 720, 600, confidence=0.1)])
        result = semantic_revalidate(Action("save", 720, 600, 1, 1),
                                     frame(), weak)
        self.assertIn("semantic_low_confidence", result.reasons)

    def test_label_containment_match(self):
        element_map = ElementMap([Element("Save changes", 720, 600)])
        self.assertIsNotNone(element_map.find("save"))

    def test_executor_aborts_on_semantic_mismatch(self):
        # Pixel-identical region, but the label at the coords is now
        # "Delete": semantic check must abort where pixel hash cannot.
        source = FakeScreenSource({})
        provider = StaticElementMapProvider(
            [Element("Delete", 720, 600, confidence=0.95)])
        mouse = RecordingMouse()
        executor = SafeExecutor(screen_source=source, execute=True,
                                mouse=mouse, current_generation=lambda: 1,
                                element_provider=provider)
        result = executor.execute_action(Action("save", 720, 600, 1, 1))
        self.assertEqual(result.status, "aborted")
        self.assertIn("semantic_target_not_found", result.reasons)
        self.assertEqual(result.semantic_method, "static")
        self.assertEqual(mouse.clicks, [])

    def test_pixel_hash_fallback_is_labelled_low_confidence(self):
        source = FakeScreenSource({"save": (720, 600)})
        executor = SafeExecutor(screen_source=source, execute=False,
                                current_generation=lambda: 1)
        result = executor.execute_action(Action("save", 720, 600, 1, 1))
        self.assertEqual(result.status, "dry_run")
        self.assertEqual(result.semantic_method, "pixel_hash")
        self.assertLessEqual(result.semantic_confidence, 0.4)
        self.assertIn("do not prove", result.semantic_limitation)
        self.assertEqual(executor.pixel_hash_fallbacks, 1)

    def test_require_semantic_aborts_without_provider(self):
        source = FakeScreenSource({"save": (720, 600)})
        executor = SafeExecutor(screen_source=source, execute=True,
                                mouse=RecordingMouse(),
                                current_generation=lambda: 1,
                                require_semantic=True)
        result = executor.execute_action(Action("save", 720, 600, 1, 1))
        self.assertEqual(result.status, "aborted")
        self.assertIn("semantic_unavailable", result.reasons)

    def test_ocr_provider_with_fake_module(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        import io
        buf = io.BytesIO()
        Image.new("RGB", (400, 200), (255, 255, 255)).save(buf, format="PNG")

        class FakeTesseract:
            class Output:
                DICT = "dict"
            @staticmethod
            def image_to_data(image, output_type=None):
                return {"text": ["Save", "Cancel", "junk"],
                        "conf": [96, 88, 10],
                        "left": [100, 200, 0], "top": [50, 50, 0],
                        "width": [60, 70, 10], "height": [24, 24, 10]}
        provider = OCRElementProvider(ocr_module=FakeTesseract)
        shot = CapturedFrame(1, 0.0, buf.getvalue(), 400, 200, "0" * 16,
                             0.9, "test")
        element_map = provider.element_map(shot)
        save = element_map.find("save")
        self.assertEqual((save.x, save.y), (130, 62))
        self.assertAlmostEqual(save.confidence, 0.96)
        self.assertIsNone(element_map.find("junk"))  # low conf filtered

    def test_ui_tree_provider_synthetic_and_unavailable(self):
        provider = UITreeElementProvider(
            tree_walker=lambda: [Element("Save", 720, 600, source="ui-tree")])
        self.assertEqual(provider.element_map(frame()).find("save").x, 720)
        with self.assertRaises(ElementProviderUnavailable):
            make_element_provider("template")  # needs --template-dir
        self.assertIsNone(make_element_provider("none"))


# ---------------------------------------------------------------- ASR
async def collect(provider):
    return [event async for event in provider.stream()]


class TestASR(unittest.TestCase):
    def test_text_partial_and_final(self):
        events = asyncio.run(collect(TextInputASR(
            lines=["click Subm...", "click Submit", ""])))
        self.assertEqual([(e.text, e.is_final) for e in events],
                         [("click Subm", False), ("click Submit", True)])

    def test_faster_whisper_fake_mic_and_transcriber(self):
        chunk = b"\x00\x00" * 16000          # 1 s of silence PCM
        mic = FakeMic([chunk, chunk])
        heard = []
        def fake_transcribe(pcm):
            heard.append(len(pcm))
            return ("click save" if len(pcm) > len(chunk)
                    else "click sa", 0.8)
        provider = FasterWhisperASR(mic=mic, transcriber=fake_transcribe)
        events = asyncio.run(collect(provider))
        self.assertTrue(events[0].is_final is False)
        self.assertEqual(events[-1].text, "click save")
        self.assertTrue(events[-1].is_final)
        self.assertEqual(events[-1].provider, "faster-whisper")

    def test_openai_whisper_fake_transport(self):
        seen = {}
        def transport(base_url, api_key, model, wav):
            seen.update(base_url=base_url, model=model, wav=wav[:4])
            return {"text": "open settings"}
        chunk = b"\x00\x00" * 16000
        provider = OpenAIWhisperASR(api_key="test", transport=transport,
                                    mic=FakeMic([chunk]))
        events = asyncio.run(collect(provider))
        self.assertEqual(events[-1].text, "open settings")
        self.assertTrue(events[-1].is_final)
        self.assertEqual(seen["wav"], b"RIFF")   # real WAV was uploaded

    def test_vosk_true_partials_fake_recognizer(self):
        class FakeRecognizer:
            def __init__(self):
                self.calls = 0
            def AcceptWaveform(self, chunk):
                self.calls += 1
                return self.calls >= 2
            def PartialResult(self):
                return json.dumps({"partial": "click sa"})
            def Result(self):
                return json.dumps({"text": "click save"})
            def FinalResult(self):
                return json.dumps({"text": ""})
        provider = VoskASR(mic=FakeMic([b"\x00" * 100, b"\x00" * 100]),
                           recognizer=FakeRecognizer())
        events = asyncio.run(collect(provider))
        self.assertEqual([(e.text, e.is_final) for e in events],
                         [("click sa", False), ("click save", True)])

    def test_factory_and_unavailable_messages(self):
        self.assertIsInstance(make_asr("text"), TextInputASR)
        with self.assertRaises(ASRUnavailable):
            make_asr("bogus")
        import os
        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            with self.assertRaises(ASRUnavailable):
                make_asr("openai-whisper")
        finally:
            if old is not None:
                os.environ["OPENAI_API_KEY"] = old

    def test_wav_roundtrip(self):
        pcm = b"\x01\x00\xff\x7f" * 100
        back, rate = wav_to_pcm(pcm_to_wav(pcm))
        self.assertEqual(back, pcm)
        self.assertEqual(rate, 16000)


# ---------------------------------------------------------------- continuous
class TestContinuousRealAgent(unittest.TestCase):
    def make_agent(self, source, lines, provider=None):
        agent = ContinuousRealAgent(
            source, MockMultimodalModel(latency=0.09, action_at=0.04,
                                        jitter=0.001),
            TextInputASR(lines=lines), fps=50, verbose=False,
            element_provider=provider)
        return agent

    def test_continuous_two_instructions_dry_run(self):
        async def run():
            source = FakeScreenSource({"submit": (800, 600),
                                       "save": (720, 600)})
            queue = asyncio.Queue()
            agent = ContinuousRealAgent(
                source, MockMultimodalModel(latency=0.09, action_at=0.04,
                                            jitter=0.001),
                TextInputASR(queue=queue), fps=50, verbose=False)
            async def feed():
                await queue.put("click Submit")
                await asyncio.sleep(0.4)   # let it land before next command
                await queue.put("click Save")
                await asyncio.sleep(0.4)
                await queue.put(None)
            feeder = asyncio.create_task(feed())
            stats = await agent.run(duration=1.2)
            await feeder
            return agent, stats
        agent, stats = asyncio.run(run())
        self.assertEqual(stats["instructions"], 2)
        self.assertEqual(stats["dry_run_clicks"], 2)
        self.assertEqual(stats["real_clicks"], 0)      # dry-run default
        self.assertGreater(stats["frames_observed"], 10)
        self.assertEqual(agent.executor.revalidations, 2)

    def test_mind_change_cancels_and_only_final_target_clicks(self):
        async def run():
            source = FakeScreenSource({"cancel": (640, 600),
                                       "save": (720, 600)})
            queue = asyncio.Queue()
            agent = ContinuousRealAgent(
                source, MockMultimodalModel(latency=0.3, action_at=0.15,
                                            jitter=0.001),
                TextInputASR(queue=queue), fps=50, verbose=False)
            async def feed():
                await queue.put("click Cancel")
                await asyncio.sleep(0.05)
                await queue.put("actually click Save")
                await asyncio.sleep(0.8)
                await queue.put(None)
            feeder = asyncio.create_task(feed())
            stats = await agent.run(duration=1.2)
            await feeder
            return agent, stats
        agent, stats = asyncio.run(run())
        self.assertEqual(stats["instructions"], 2)
        self.assertEqual(stats["dry_run_clicks"], 1)   # only Save
        self.assertGreaterEqual(stats["cancelled_inferences"], 1)

    def test_semantic_provider_grounds_and_verifies(self):
        async def run():
            source = FakeScreenSource({})   # real screenshot: no elements
            provider = StaticElementMapProvider({"save": (720, 600)})
            agent = self.make_agent(source, ["click Save"],
                                    provider=provider)
            stats = await agent.run(duration=0.8)
            return agent, stats
        agent, stats = asyncio.run(run())
        self.assertEqual(stats["dry_run_clicks"], 1)
        self.assertEqual(agent.executor.semantic_verified, 1)

    def test_out_of_bounds_model_action_never_clicks(self):
        class BadModel(MockMultimodalModel):
            async def stream(self, frame, instruction, token):
                self.calls += 1
                yield {"type": "action",
                       "action": Action(instruction.target, 99999, -1,
                                        frame.version,
                                        instruction.generation)}
        async def run():
            source = FakeScreenSource({"save": (720, 600)})
            agent = ContinuousRealAgent(
                source, BadModel(), TextInputASR(lines=["click Save"]),
                fps=50, verbose=False)
            stats = await agent.run(duration=0.6)
            return agent, stats
        agent, stats = asyncio.run(run())
        self.assertGreaterEqual(stats["bounds_rejected"], 1)
        self.assertEqual(stats["dry_run_clicks"], 0)
        self.assertEqual(stats["real_clicks"], 0)

    def test_extract_target_freeform(self):
        self.assertEqual(extract_target("click the Save button"), "save")
        self.assertEqual(extract_target("open System Settings"),
                         "system settings")
        self.assertIsNone(extract_target("hello there"))


if __name__ == "__main__":
    unittest.main()
