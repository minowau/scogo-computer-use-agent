"""WebRTC streaming (fake tracks) + prompt caching / persistent
connections (fake transport).  Stdlib only; aiortc/httpx absence is
itself tested as a graceful path."""
import asyncio
import http.client
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scogo_agent.asr import ChunkedASR, SAMPLE_RATE
from scogo_agent.core import CancellationToken, Frame, Instruction
from scogo_agent.intent import parse_intent
from scogo_agent.model_adapter import (
    OpenAICompatibleVisionModel, PersistentHTTPTransport,
    parse_sse_usage)
from scogo_agent.webrtc_stream import (
    FakeAudioFrame, FakeAudioTrack, FakeVideoFrame, FakeVideoTrack,
    FileSignaling, InMemorySignaling, WebRTCAudioMic, WebRTCFrameSource,
    WebRTCScreenSource, WebRTCUnavailable, WebSocketSignaling,
    convert_video_frame, ensure_aiortc, make_signaling, make_webrtc_asr,
    run_fake_webrtc_demo, to_mono_16k)


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- WebRTC

class TestWebRTCVideo(unittest.TestCase):
    def test_backpressure_latest_frame_wins(self):
        async def scenario():
            track = FakeVideoTrack([
                FakeVideoFrame(elements={"save": (i, i)}, timestamp=i / 30)
                for i in range(30)])
            source = WebRTCScreenSource(track)
            received = await source.frames.pump()
            return source, received
        source, received = run(scenario())
        self.assertEqual(received, 30)
        # Capacity-1 mailbox: 29 overwritten, only the latest remains.
        self.assertEqual(source.mailbox.dropped, 29)
        latest = source.mailbox.peek()
        self.assertEqual(latest.elements["save"], (29, 29))
        self.assertEqual(source.capture().elements["save"], (29, 29))
        self.assertEqual(source.frames.stats["frames_received"], 30)

    def test_capture_before_any_frame_raises_clearly(self):
        with self.assertRaises(WebRTCUnavailable):
            WebRTCScreenSource().capture()

    def test_av_like_frame_conversion(self):
        class FakeImage:
            width, height = 64, 32
            def save(self, buf, format=None):
                buf.write(b"\x89PNGfakeimage")
        class FakeAvFrame:
            width, height = 64, 32
            def to_image(self):
                return FakeImage()
        cap = convert_video_frame(FakeAvFrame(), version=1, timestamp=0.0)
        self.assertEqual((cap.width, cap.height, cap.source),
                         (64, 32, "webrtc"))
        self.assertTrue(cap.image_png.startswith(b"\x89PNG"))
        cap2 = convert_video_frame(b"\x89PNGraw", version=2, timestamp=0.0)
        self.assertEqual(cap2.image_png, b"\x89PNGraw")

    def test_version_bumps_only_on_material_change(self):
        source = WebRTCFrameSource()
        a = source.ingest(FakeVideoFrame(image_png=b"same"))
        b = source.ingest(FakeVideoFrame(image_png=b"same"))
        self.assertEqual(a.version, b.version)
        c = source.ingest(FakeVideoFrame(image_png=b"different-bytes!!"))
        self.assertGreater(c.version, b.version)


class TestWebRTCAudio(unittest.TestCase):
    def test_audio_track_to_asr_intent(self):
        # Fake transcriber ASR fed by the WebRTC audio track.
        class FakeChunked(ChunkedASR):
            name = "fake-chunked"
            async def transcribe(self, pcm):
                return "click Save", 0.9
        pcm = b"\x01\x00" * SAMPLE_RATE       # 1 s of 16 kHz mono
        track = FakeAudioTrack([FakeAudioFrame(pcm=pcm)])
        provider = FakeChunked(mic=WebRTCAudioMic(track))

        async def collect():
            return [e async for e in provider.stream()]
        events = run(collect())
        self.assertTrue(events)
        self.assertEqual(events[-1].text, "click Save")
        self.assertTrue(events[-1].is_final)
        self.assertEqual(parse_intent(events[-1].text).target, "save")

    def test_resample_and_downmix(self):
        stereo_8k = b"".join(
            int(v).to_bytes(2, "little", signed=True)
            for pair in [(1000, 3000)] * 8000 for v in pair)
        out = to_mono_16k(stereo_8k, 8000, channels=2)
        self.assertEqual(len(out), SAMPLE_RATE * 2)   # 1 s @16 kHz mono

    def test_make_webrtc_asr_rejects_text(self):
        with self.assertRaises(WebRTCUnavailable):
            make_webrtc_asr(FakeAudioTrack([]), provider="text")


class TestSignaling(unittest.TestCase):
    def test_in_memory_pair(self):
        async def scenario():
            a, b = InMemorySignaling.pair()
            await a.send({"type": "offer", "sdp": "x"})
            offer = await b.recv()
            await b.send({"type": "answer", "sdp": "y"})
            return offer, await a.recv()
        offer, answer = run(scenario())
        self.assertEqual((offer["type"], answer["type"]),
                         ("offer", "answer"))

    def test_file_signaling_roundtrip(self):
        async def scenario(tmp):
            a = FileSignaling(os.path.join(tmp, "a.jsonl"),
                              os.path.join(tmp, "b.jsonl"),
                              poll_seconds=0.01)
            b = FileSignaling(os.path.join(tmp, "b.jsonl"),
                              os.path.join(tmp, "a.jsonl"),
                              poll_seconds=0.01)
            await a.send({"type": "offer", "sdp": "sdp-a"})
            got = await asyncio.wait_for(b.recv(), 2)
            await b.send({"type": "answer", "sdp": "sdp-b"})
            return got, await asyncio.wait_for(a.recv(), 2)
        with tempfile.TemporaryDirectory() as tmp:
            offer, answer = run(scenario(tmp))
        self.assertEqual(offer["sdp"], "sdp-a")
        self.assertEqual(answer["sdp"], "sdp-b")

    def test_websocket_signaling_fake(self):
        class FakeWS:
            def __init__(self):
                self.sent = []
            async def send(self, data):
                self.sent.append(data)
            async def recv(self):
                return json.dumps({"type": "answer", "sdp": "z"})
        fake = FakeWS()

        async def connect(url):
            self.assertEqual(url, "ws://relay.invalid")
            return fake
        sig = WebSocketSignaling("ws://relay.invalid", connect=connect)

        async def scenario():
            await sig.send({"type": "offer", "sdp": "a"})
            return await sig.recv()
        self.assertEqual(run(scenario())["sdp"], "z")
        self.assertEqual(json.loads(fake.sent[0])["type"], "offer")

    def test_make_signaling_validation(self):
        a, b = make_signaling("loopback")
        self.assertIsInstance(a, InMemorySignaling)
        with self.assertRaises(WebRTCUnavailable):
            make_signaling("file")
        with self.assertRaises(WebRTCUnavailable):
            make_signaling("websocket")
        with self.assertRaises(WebRTCUnavailable):
            make_signaling("carrier-pigeon")

    def test_missing_aiortc_graceful(self):
        def bad_importer(name):
            raise ImportError("no aiortc")
        with self.assertRaises(WebRTCUnavailable) as ctx:
            ensure_aiortc(importer=bad_importer)
        self.assertIn("pip install aiortc", str(ctx.exception))

    def test_fake_demo(self):
        stats = run(run_fake_webrtc_demo(frames=30))
        self.assertEqual(stats["video"]["frames_received"], 30)
        self.assertEqual(stats["video"]["frames_dropped"], 29)
        self.assertEqual(stats["audio_chunks_received"], 3)


# ------------------------------------------------- persistent connections

class FakeResponse:
    def __init__(self, lines, status=200, will_close=False):
        self._lines = [line.encode() for line in lines]
        self.status = status
        self.will_close = will_close
    def __iter__(self):
        return iter(self._lines)
    def read(self, n=-1):
        return b"error-body"


class FakeConnection:
    def __init__(self, lines, fail_first=False):
        self.lines = lines
        self.fail_first = fail_first
        self.requests = []
        self.closed = False
    def request(self, method, path, body=None, headers=None):
        self.requests.append((method, path, headers))
        if self.fail_first:
            self.fail_first = False
            raise http.client.RemoteDisconnected("idle close")
    def getresponse(self):
        return FakeResponse(self.lines)
    def close(self):
        self.closed = True


class TestPersistentTransport(unittest.TestCase):
    def test_connection_reused_across_requests(self):
        created = []
        def factory(scheme, host, port, timeout):
            conn = FakeConnection(["data: {}\n"])
            created.append(conn)
            return conn
        transport = PersistentHTTPTransport(connection_factory=factory)
        url = "https://api.example.invalid/v1/chat/completions"
        for _ in range(3):
            lines = list(transport(url, {}, {"x": 1}, 5.0))
            self.assertEqual(lines, ["data: {}\n"])
        self.assertEqual(len(created), 1)                 # one connection
        self.assertEqual(len(created[0].requests), 3)
        self.assertEqual(transport.stats["connections_created"], 1)
        self.assertEqual(transport.stats["connections_reused"], 2)
        headers = created[0].requests[0][2]
        self.assertEqual(headers["Connection"], "keep-alive")
        transport.close()
        self.assertTrue(created[0].closed)

    def test_early_exit_discards_connection(self):
        created = []
        def factory(scheme, host, port, timeout):
            conn = FakeConnection(["data: a\n", "data: b\n", "data: c\n"])
            created.append(conn)
            return conn
        transport = PersistentHTTPTransport(connection_factory=factory)
        gen = transport("https://h.invalid/v1", {}, {}, 5.0)
        self.assertEqual(next(gen), "data: a\n")
        gen.close()                       # early exit, unread body
        self.assertTrue(created[0].closed)
        self.assertEqual(transport.stats["connections_discarded"], 1)
        list(transport("https://h.invalid/v1", {}, {}, 5.0))
        self.assertEqual(len(created), 2)  # fresh connection next time

    def test_stale_pooled_connection_retried_once(self):
        created = []
        def factory(scheme, host, port, timeout):
            conn = FakeConnection(["data: ok\n"])
            created.append(conn)
            return conn
        transport = PersistentHTTPTransport(connection_factory=factory)
        url = "https://h.invalid/v1"
        list(transport(url, {}, {}, 5.0))          # pool the connection
        created[0].fail_first = True               # server idled it out
        lines = list(transport(url, {}, {}, 5.0))  # transparent retry
        self.assertEqual(lines, ["data: ok\n"])
        self.assertEqual(transport.stats["stale_retries"], 1)
        self.assertEqual(len(created), 2)


# ------------------------------------------------------- prompt caching

def sse_obj(obj):
    return "data: " + json.dumps(obj)


def sse_text(text):
    return sse_obj({"choices": [{"delta": {"content": text}}]})


def capture_transport(lines, captured_list):
    def transport(url, headers, payload, timeout):
        captured_list.append(payload)
        yield from lines
    return transport


class TestPromptCaching(unittest.TestCase):
    def _model(self, captured, lines=None, **kwargs):
        lines = lines or [sse_text('{"target":"save","x":1,"y":2}'),
                          "data: [DONE]"]
        return OpenAICompatibleVisionModel(
            api_key="k", transport=capture_transport(lines, captured),
            **kwargs)

    def _drain(self, model, frame, instr=None):
        instr = instr or Instruction(1, "save", "click Save", 0.0, True)
        async def collect():
            return [c async for c in model.stream(
                frame, instr, CancellationToken())]
        return run(collect())

    def test_openai_cache_key_stable_and_usage_metrics(self):
        captured = []
        usage = sse_obj({"choices": [], "usage": {
            "prompt_tokens": 1500, "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 1200}}})
        model = self._model(captured, lines=[
            sse_text('{"target":"save","x":1,"y":2}'), usage,
            "data: [DONE]"], base_url="https://api.openai.com/v1")
        frame = Frame(1, 0.0, {"save": (1, 2)}, 0.9, image_png=b"PNG1")
        self._drain(model, frame)
        self._drain(model, Frame(2, 0.0, {"save": (1, 2)}, 0.9,
                                 image_png=b"PNG2"))
        keys = [p["prompt_cache_key"] for p in captured]
        self.assertEqual(keys[0], keys[1])          # stable prefix key
        self.assertTrue(keys[0].startswith("scogo-"))
        self.assertEqual(captured[0]["stream_options"],
                         {"include_usage": True})
        # Stable system prefix first, byte-identical across calls.
        self.assertEqual(captured[0]["messages"][0],
                         captured[1]["messages"][0])
        stats = model.cache_stats()
        self.assertEqual(stats["cached_tokens"], 2400)
        self.assertEqual(stats["cache_hits"], 2)
        self.assertAlmostEqual(stats["cache_hit_rate"], 0.8)

    def test_anthropic_cache_control_blocks(self):
        captured = []
        model = self._model(
            captured, base_url="https://api.anthropic.com/v1",
            model="claude-sonnet-4-5")
        self.assertEqual(model.prompt_cache_mode, "anthropic")
        self._drain(model, Frame(1, 0.0, {}, 0.9, image_png=b"PNG"))
        payload = captured[0]
        self.assertNotIn("prompt_cache_key", payload)
        system = payload["messages"][0]["content"]
        self.assertEqual(system[0]["cache_control"], {"type": "ephemeral"})
        stable = payload["messages"][1]["content"][0]
        self.assertEqual(stable["cache_control"], {"type": "ephemeral"})
        # Dynamic instruction is last (after the cached prefix).
        self.assertIn("Instruction:", payload["messages"][1]
                      ["content"][-1]["text"])

    def test_anthropic_usage_parsing(self):
        line = sse_obj({"type": "message_delta", "usage": {
            "input_tokens": 100, "output_tokens": 10,
            "cache_read_input_tokens": 900,
            "cache_creation_input_tokens": 50}})
        usage = parse_sse_usage(line)
        self.assertEqual(usage["cached_tokens"], 900)
        self.assertEqual(usage["cache_creation_tokens"], 50)
        self.assertIsNone(parse_sse_usage(sse_text("hi")))

    def test_unchanged_screenshot_omitted_with_delta(self):
        captured = []
        model = self._model(captured)
        frame = Frame(1, 0.0, {"save": (1, 2)}, 0.9, image_png=b"SAMEPNG")
        self._drain(model, frame)
        self._drain(model, Frame(2, 0.0, {"save": (3, 4)}, 0.9,
                                 image_png=b"SAMEPNG"))
        self._drain(model, Frame(3, 0.0, {"save": (3, 4)}, 0.9,
                                 image_png=b"CHANGEDPNG"))
        def has_image(payload):
            return any(c["type"] == "image_url"
                       for c in payload["messages"][1]["content"])
        self.assertTrue(has_image(captured[0]))
        self.assertFalse(has_image(captured[1]))    # unchanged: omitted
        self.assertTrue(has_image(captured[2]))     # changed: resent
        delta_text = " ".join(c.get("text", "") for c in
                              captured[1]["messages"][1]["content"])
        self.assertIn("Screenshot unchanged", delta_text)
        self.assertIn("moved", delta_text)
        stats = model.cache_stats()
        self.assertEqual(stats["screenshots_sent"], 2)
        self.assertEqual(stats["screenshots_omitted_unchanged"], 1)

    def test_context_delta_can_be_disabled(self):
        captured = []
        model = self._model(captured, context_delta=False)
        frame = Frame(1, 0.0, {}, 0.9, image_png=b"SAME")
        self._drain(model, frame)
        self._drain(model, frame)
        for payload in captured:
            self.assertTrue(any(c["type"] == "image_url" for c in
                                payload["messages"][1]["content"]))

    def test_cache_off(self):
        captured = []
        model = self._model(captured, prompt_cache="off")
        self._drain(model, Frame(1, 0.0, {}, 0.9, image_png=b"PNG"))
        self.assertNotIn("prompt_cache_key", captured[0])
        self.assertIsInstance(captured[0]["messages"][0]["content"], str)


if __name__ == "__main__":
    unittest.main()
