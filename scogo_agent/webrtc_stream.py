"""WebRTC streaming: screen track -> mailbox, audio track -> ASR.

The post suggests streaming screen + audio over WebRTC instead of
polling screenshots.  This module wires that into the existing loops
without making aiortc a hard dependency:

  remote screen track --recv()--> WebRTCFrameSource --put()-->
      capacity-1 LatestFrameQueue (latest wins, stale dropped+counted)
      and WebRTCScreenSource.capture() for ContinuousRealAgent /
      SafeExecutor re-capture
  remote audio track --recv()--> WebRTCAudioMic.chunks() (16 kHz mono
      int16 PCM) --> any existing ASR provider (make_webrtc_asr)
      --> TranscriptEvent --> intent parsing in the listen loop

aiortc (pip install aiortc, pulls in av/PyAV) is imported lazily and
only for real peer connections / sender tracks.  Everything else --
frame/audio conversion, backpressure, signaling -- works with fake
tracks in tests, stdlib only.

Signaling is abstracted (WebRTC itself deliberately leaves it out):
  InMemorySignaling  two endpoints in one process (loopback demo/tests)
  FileSignaling      JSON-lines file (offer/answer exchange by hand,
                     shared folder, scp, ...)
  WebSocketSignaling optional `websockets` client to a relay you run

A "track" here is anything with ``async recv()`` returning frames:
aiortc MediaStreamTrack (av.VideoFrame / av.AudioFrame), or the
FakeVideoTrack / FakeAudioTrack below.  Conversion accepts av frames
(to_image()/to_ndarray()), objects with image_png/elements/width/
height, raw PNG bytes, and PCM bytes / int16 sample sequences.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import time
from dataclasses import dataclass, field

from .asr import SAMPLE_RATE, MicSource, TranscriptEvent, make_asr
from .screen import (CapturedFrame, ScreenSource, _thumbnail_hash,
                     hash_distance)
from .types import Frame, LatestFrameQueue

INSTALL_HINT = ("WebRTC needs aiortc: pip install aiortc "
                "(pulls in av/PyAV). The simulated demo, benchmark, "
                "fake-track tests and non-WebRTC real mode need "
                "none of it.")


class WebRTCUnavailable(RuntimeError):
    pass


def ensure_aiortc(importer=None):
    """Import aiortc or raise WebRTCUnavailable with install hint.
    ``importer`` is injectable so the missing-dependency path is
    testable on machines where aiortc happens to be installed."""
    if importer is None:
        def importer(name):
            import importlib
            return importlib.import_module(name)
    try:
        return importer("aiortc")
    except ImportError as exc:
        raise WebRTCUnavailable(INSTALL_HINT) from exc


# --------------------------------------------------------------------------
# Fake tracks (tests, loopback demo without a desktop)
# --------------------------------------------------------------------------

@dataclass
class FakeVideoFrame:
    image_png: bytes | None = None
    width: int = 1280
    height: int = 800
    elements: dict = field(default_factory=dict)
    timestamp: float = 0.0
    source: str = "webrtc-fake"


@dataclass
class FakeAudioFrame:
    pcm: bytes = b""                  # int16 PCM
    sample_rate: int = SAMPLE_RATE
    channels: int = 1


class _FakeTrack:
    kind = "unknown"

    def __init__(self, frames, delay: float = 0.0) -> None:
        self._frames = list(frames)
        self.delay = delay
        self.received = 0
        self.stopped = False

    async def recv(self):
        if self.delay:
            await asyncio.sleep(self.delay)
        if not self._frames:
            raise StopAsyncIteration
        self.received += 1
        return self._frames.pop(0)

    def stop(self) -> None:
        self.stopped = True


class FakeVideoTrack(_FakeTrack):
    kind = "video"


class FakeAudioTrack(_FakeTrack):
    kind = "audio"


# --------------------------------------------------------------------------
# Frame / audio conversion
# --------------------------------------------------------------------------

def _png_from_av_frame(raw) -> bytes | None:
    """av.VideoFrame -> PNG bytes via PIL if available."""
    to_image = getattr(raw, "to_image", None)
    if to_image is None:
        return None
    try:
        img = to_image()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None


def convert_video_frame(raw, *, version: int, timestamp: float,
                        last_hash: str | None = None) -> CapturedFrame:
    """Any track frame -> CapturedFrame (same contract as screen.py,
    so mailbox/gating/re-grounding code is shared)."""
    if isinstance(raw, CapturedFrame):
        return raw
    if isinstance(raw, Frame):
        return CapturedFrame(raw.version, raw.timestamp, raw.image_png,
                             raw.width, raw.height, raw.frame_hash,
                             raw.diff_score, raw.source or "webrtc",
                             dict(raw.elements))
    if isinstance(raw, (bytes, bytearray)):
        png, width, height, elements = bytes(raw), 1280, 800, {}
    else:
        png = getattr(raw, "image_png", None) or _png_from_av_frame(raw)
        width = int(getattr(raw, "width", 1280) or 1280)
        height = int(getattr(raw, "height", 800) or 800)
        elements = dict(getattr(raw, "elements", {}) or {})
    frame_hash = _thumbnail_hash(png) if png else f"{version:016x}"
    diff = 1.0 if last_hash is None else hash_distance(frame_hash, last_hash)
    return CapturedFrame(version=version, timestamp=timestamp,
                         image_png=png, width=width, height=height,
                         frame_hash=frame_hash, diff_score=diff,
                         source="webrtc", elements=elements)


def _pcm_from_audio_frame(raw) -> tuple[bytes, int, int]:
    """Any audio frame -> (int16 PCM bytes, sample_rate, channels)."""
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw), SAMPLE_RATE, 1
    pcm = getattr(raw, "pcm", None)
    if pcm is not None:
        return (bytes(pcm), int(getattr(raw, "sample_rate", SAMPLE_RATE)),
                int(getattr(raw, "channels", 1)))
    # av.AudioFrame: to_ndarray() -> (channels, samples) or packed.
    to_ndarray = getattr(raw, "to_ndarray", None)
    if to_ndarray is not None:
        arr = to_ndarray()
        rate = int(getattr(raw, "sample_rate", SAMPLE_RATE))
        try:
            import numpy as np
            a = np.asarray(arr)
            if a.dtype != np.int16:
                a = (np.clip(a, -1.0, 1.0) * 32767).astype(np.int16) \
                    if a.dtype.kind == "f" else a.astype(np.int16)
            channels = a.shape[0] if a.ndim == 2 else 1
            return a.tobytes(), rate, channels
        except ImportError:
            pass
    samples = getattr(raw, "samples", None)
    if samples is not None:
        import array
        return (array.array("h", samples).tobytes(),
                int(getattr(raw, "sample_rate", SAMPLE_RATE)),
                int(getattr(raw, "channels", 1)))
    raise WebRTCUnavailable(f"unsupported audio frame type: {type(raw)!r}")


def to_mono_16k(pcm: bytes, sample_rate: int, channels: int = 1) -> bytes:
    """Downmix + naive linear resample int16 PCM to 16 kHz mono --
    what every ASR provider in asr.py expects.  (A production path
    would use a proper resampler; commands are short and ASR is
    robust to this.)"""
    import array
    samples = array.array("h")
    samples.frombytes(pcm[:len(pcm) // 2 * 2])
    if channels > 1:
        mono = array.array("h", [
            sum(samples[i:i + channels]) // channels
            for i in range(0, len(samples) - channels + 1, channels)])
    else:
        mono = samples
    if sample_rate == SAMPLE_RATE or not mono:
        return mono.tobytes()
    ratio = SAMPLE_RATE / float(sample_rate)
    out_len = max(1, int(len(mono) * ratio))
    out = array.array("h")
    for i in range(out_len):
        pos = i / ratio
        lo = int(pos)
        hi = min(lo + 1, len(mono) - 1)
        frac = pos - lo
        out.append(int(mono[lo] * (1 - frac) + mono[hi] * frac))
    return out.tobytes()


# --------------------------------------------------------------------------
# Screen track -> mailbox / ScreenSource
# --------------------------------------------------------------------------

class WebRTCFrameSource:
    """Pumps a video track into the capacity-1 latest-frame mailbox.

    Backpressure is the point: a 30 FPS WebRTC screen track feeding a
    ~2 FPS model must never queue -- each new frame overwrites the
    unconsumed one and the drop is counted, exactly as in simulation.
    """

    def __init__(self, track=None, mailbox: LatestFrameQueue | None = None,
                 on_frame=None) -> None:
        self.track = track
        self.mailbox = mailbox or LatestFrameQueue()
        self.on_frame = on_frame          # callable(CapturedFrame)
        self.latest: CapturedFrame | None = None
        self.frames_received = 0
        self._version = 0
        self._last_hash: str | None = None
        self._task: asyncio.Task | None = None

    def ingest(self, raw, timestamp: float | None = None) -> CapturedFrame:
        """Convert + publish one raw track frame (sync; testable)."""
        # Version bumps only on material change, as in RealScreenSource.
        probe = convert_video_frame(raw, version=self._version,
                                    timestamp=timestamp or time.monotonic(),
                                    last_hash=self._last_hash)
        if self._last_hash is None or probe.diff_score > 0.02:
            self._version += 1
            probe = CapturedFrame(self._version, probe.timestamp,
                                  probe.image_png, probe.width, probe.height,
                                  probe.frame_hash, probe.diff_score,
                                  probe.source, probe.elements)
        self._last_hash = probe.frame_hash
        self.latest = probe
        self.frames_received += 1
        self.mailbox.put(Frame(probe.version, probe.timestamp,
                               dict(probe.elements), probe.diff_score,
                               probe.image_png, probe.width, probe.height,
                               probe.frame_hash, probe.source))
        if self.on_frame is not None:
            self.on_frame(probe)
        return probe

    async def pump(self, max_frames: int | None = None) -> int:
        """recv() loop until track ends / max_frames. Returns count."""
        if self.track is None:
            raise WebRTCUnavailable("no video track attached yet")
        count = 0
        while max_frames is None or count < max_frames:
            try:
                raw = await self.track.recv()
            except StopAsyncIteration:
                break
            self.ingest(raw)
            count += 1
        return count

    def start(self) -> asyncio.Task:
        self._task = asyncio.create_task(self.pump())
        return self._task

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        stop = getattr(self.track, "stop", None)
        if stop is not None:
            stop()

    @property
    def stats(self) -> dict:
        return {"frames_received": self.frames_received,
                "frames_dropped": self.mailbox.dropped,
                "frames_taken": self.mailbox.taken,
                "latest_version": self.latest.version if self.latest else None}


class WebRTCScreenSource(ScreenSource):
    """ScreenSource adapter over a WebRTC video track, so
    ContinuousRealAgent.observe_loop and SafeExecutor's fresh
    re-capture work unchanged: capture() returns the newest frame
    the track has delivered (never a queued backlog)."""

    name = "webrtc"

    def __init__(self, track=None,
                 mailbox: LatestFrameQueue | None = None) -> None:
        self.frames = WebRTCFrameSource(track, mailbox)
        self.mailbox = self.frames.mailbox

    def attach(self, track) -> None:
        self.frames.track = track

    def start(self) -> asyncio.Task:
        return self.frames.start()

    async def stop(self) -> None:
        await self.frames.stop()

    def capture(self) -> CapturedFrame:
        if self.frames.latest is None:
            raise WebRTCUnavailable(
                "no WebRTC video frame received yet (peer not connected "
                "or sender not sending); cannot capture.")
        return self.frames.latest


# --------------------------------------------------------------------------
# Audio track -> ASR / intent
# --------------------------------------------------------------------------

class WebRTCAudioMic(MicSource):
    """MicSource over a WebRTC audio track: chunks() yields 16 kHz
    mono int16 PCM, so every provider in asr.py (faster-whisper,
    OpenAI Whisper, Vosk, ...) can consume remote voice unchanged."""

    name = "webrtc-audio"

    def __init__(self, track=None) -> None:
        self.track = track
        self.chunks_received = 0
        self._queue: asyncio.Queue = asyncio.Queue()
        self._task: asyncio.Task | None = None

    def attach(self, track) -> None:
        self.track = track

    async def _pump_to_queue(self) -> None:
        try:
            while True:
                raw = await self.track.recv()
                pcm, rate, channels = _pcm_from_audio_frame(raw)
                self.chunks_received += 1
                self._queue.put_nowait(to_mono_16k(pcm, rate, channels))
        except StopAsyncIteration:
            pass
        finally:
            self._queue.put_nowait(None)

    async def chunks(self):
        if self.track is None:
            raise WebRTCUnavailable("no audio track attached yet")
        self._task = asyncio.create_task(self._pump_to_queue())
        try:
            while True:
                chunk = await self._queue.get()
                if chunk is None:
                    return
                yield chunk
        finally:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)


def make_webrtc_asr(audio_track, provider: str = "vosk", **kwargs):
    """ASR provider fed by a WebRTC audio track.  Vosk default: true
    streaming partials are what speculative inference wants."""
    mic = WebRTCAudioMic(audio_track)
    if provider == "text":
        raise WebRTCUnavailable(
            "text ASR has no audio input; use vosk/faster-whisper/"
            "openai-whisper for a WebRTC audio track.")
    return make_asr(provider, mic=mic, **kwargs)


# --------------------------------------------------------------------------
# Signaling abstraction
# --------------------------------------------------------------------------

class SignalingChannel:
    """async send(dict) / recv() -> dict for SDP + ICE messages."""
    name = "abstract"

    async def send(self, message: dict) -> None:  # pragma: no cover
        raise NotImplementedError

    async def recv(self) -> dict:  # pragma: no cover
        raise NotImplementedError


class InMemorySignaling(SignalingChannel):
    """One endpoint of an in-process pair (loopback demo/tests)."""
    name = "in-memory"

    def __init__(self, inbox: asyncio.Queue, outbox: asyncio.Queue) -> None:
        self._inbox, self._outbox = inbox, outbox

    @classmethod
    def pair(cls) -> tuple["InMemorySignaling", "InMemorySignaling"]:
        a_to_b: asyncio.Queue = asyncio.Queue()
        b_to_a: asyncio.Queue = asyncio.Queue()
        return cls(b_to_a, a_to_b), cls(a_to_b, b_to_a)

    async def send(self, message: dict) -> None:
        await self._outbox.put(dict(message))

    async def recv(self) -> dict:
        return await self._inbox.get()


class FileSignaling(SignalingChannel):
    """JSON-lines file signaling: each side appends messages to its
    send file and polls the peer's file.  Works over a shared folder
    or by copying files; deliberately simple, not low-latency."""
    name = "file"

    def __init__(self, send_path: str, recv_path: str,
                 poll_seconds: float = 0.2) -> None:
        self.send_path, self.recv_path = send_path, recv_path
        self.poll_seconds = poll_seconds
        self._offset = 0
        self._buffer: list[dict] = []

    async def send(self, message: dict) -> None:
        def write():
            with open(self.send_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(message) + "\n")
        await asyncio.to_thread(write)

    async def recv(self) -> dict:
        while not self._buffer:
            def read_new():
                if not os.path.exists(self.recv_path):
                    return []
                with open(self.recv_path, encoding="utf-8") as handle:
                    handle.seek(self._offset)
                    lines = handle.readlines()
                    self._offset = handle.tell()
                return [json.loads(line) for line in lines if line.strip()]
            self._buffer = await asyncio.to_thread(read_new)
            if not self._buffer:
                await asyncio.sleep(self.poll_seconds)
        return self._buffer.pop(0)


class WebSocketSignaling(SignalingChannel):
    """Optional `websockets` client to a signaling relay you run
    (messages are JSON dicts; the relay just forwards them)."""
    name = "websocket"

    def __init__(self, url: str, connect=None) -> None:
        self.url = url
        self._connect = connect          # injectable for tests
        self._ws = None

    async def _ensure(self):
        if self._ws is None:
            if self._connect is not None:
                self._ws = await self._connect(self.url)
            else:
                try:
                    import websockets
                except ImportError as exc:
                    raise WebRTCUnavailable(
                        "websocket signaling needs: pip install "
                        "websockets") from exc
                self._ws = await websockets.connect(self.url)
        return self._ws

    async def send(self, message: dict) -> None:
        ws = await self._ensure()
        await ws.send(json.dumps(message))

    async def recv(self) -> dict:
        ws = await self._ensure()
        return json.loads(await ws.recv())


def make_signaling(kind: str = "loopback", *, send_path=None,
                   recv_path=None, url=None):
    """Factory for CLI --webrtc-signaling.  'loopback' returns a pair
    (both endpoints, same process); file/websocket return one side."""
    kind = (kind or "loopback").lower()
    if kind in ("loopback", "memory", "in-memory"):
        return InMemorySignaling.pair()
    if kind == "file":
        if not send_path or not recv_path:
            raise WebRTCUnavailable(
                "file signaling needs --webrtc-send-file and "
                "--webrtc-recv-file paths.")
        return FileSignaling(send_path, recv_path)
    if kind in ("websocket", "ws"):
        if not url:
            raise WebRTCUnavailable(
                "websocket signaling needs --webrtc-websocket-url.")
        return WebSocketSignaling(url)
    raise WebRTCUnavailable(
        f"unknown signaling {kind!r} (loopback|file|websocket)")


# --------------------------------------------------------------------------
# aiortc peer (real WebRTC; lazy import)
# --------------------------------------------------------------------------

class WebRTCPeer:
    """One aiortc RTCPeerConnection wired to the agent's sinks.

    Incoming video -> WebRTCScreenSource mailbox; incoming audio ->
    WebRTCAudioMic queue.  Outgoing tracks (screen/mic sender side)
    are added with add_sender_tracks().  SDP offer/answer (+ ICE
    candidates as they are gathered into the local description by
    aiortc) are exchanged over a SignalingChannel.
    """

    def __init__(self, signaling: SignalingChannel,
                 screen_source: WebRTCScreenSource | None = None,
                 audio_mic: WebRTCAudioMic | None = None,
                 ice_servers: list | None = None) -> None:
        aiortc = ensure_aiortc()
        self._aiortc = aiortc
        config = None
        if ice_servers:
            config = aiortc.RTCConfiguration(iceServers=[
                aiortc.RTCIceServer(urls=url) for url in ice_servers])
        self.pc = aiortc.RTCPeerConnection(configuration=config)
        self.signaling = signaling
        self.screen_source = screen_source or WebRTCScreenSource()
        self.audio_mic = audio_mic or WebRTCAudioMic()
        self._pump_tasks: list[asyncio.Task] = []

        @self.pc.on("track")
        def on_track(track):
            if track.kind == "video":
                self.screen_source.attach(track)
                self._pump_tasks.append(self.screen_source.start())
            elif track.kind == "audio":
                self.audio_mic.attach(track)

    def add_sender_tracks(self, video_track=None, audio_track=None) -> None:
        if video_track is not None:
            self.pc.addTrack(video_track)
        if audio_track is not None:
            self.pc.addTrack(audio_track)

    async def create_offer(self) -> dict:
        await self.pc.setLocalDescription(await self.pc.createOffer())
        message = {"type": "offer", "sdp": self.pc.localDescription.sdp}
        await self.signaling.send(message)
        return message

    async def handle_offer_and_answer(self, message: dict) -> dict:
        await self.pc.setRemoteDescription(self._aiortc.RTCSessionDescription(
            sdp=message["sdp"], type=message["type"]))
        await self.pc.setLocalDescription(await self.pc.createAnswer())
        answer = {"type": "answer", "sdp": self.pc.localDescription.sdp}
        await self.signaling.send(answer)
        return answer

    async def handle_answer(self, message: dict) -> None:
        await self.pc.setRemoteDescription(self._aiortc.RTCSessionDescription(
            sdp=message["sdp"], type=message["type"]))

    async def negotiate(self, role: str = "offerer") -> None:
        """Full SDP exchange over the signaling channel."""
        if role == "offerer":
            await self.create_offer()
            await self.handle_answer(await self.signaling.recv())
        elif role == "answerer":
            await self.handle_offer_and_answer(await self.signaling.recv())
        else:
            raise WebRTCUnavailable(f"unknown role {role!r}")

    async def close(self) -> None:
        for task in self._pump_tasks:
            task.cancel()
        await asyncio.gather(*self._pump_tasks, return_exceptions=True)
        await self.pc.close()


def make_sender_tracks(screen_source=None, mic=None, fps: float = 10.0):
    """aiortc sender tracks: screen frames (real capture if a source
    is given, else a synthetic test pattern) + mic PCM.  Lazy aiortc/
    av import; raises WebRTCUnavailable when missing."""
    ensure_aiortc()
    try:
        import av
        from aiortc import MediaStreamTrack
    except ImportError as exc:
        raise WebRTCUnavailable(INSTALL_HINT) from exc
    import fractions

    class ScreenVideoTrack(MediaStreamTrack):
        kind = "video"

        def __init__(self):
            super().__init__()
            self._pts = 0
            self._start = time.monotonic()

        async def recv(self):
            await asyncio.sleep(1.0 / max(1.0, fps))
            png = None
            if screen_source is not None:
                try:
                    png = (await asyncio.to_thread(
                        screen_source.capture)).image_png
                except Exception:
                    png = None
            if png:
                frame = av.VideoFrame.from_image(
                    _pil_from_png(png))
            else:
                frame = av.VideoFrame(width=640, height=400, format="rgb24")
                for plane in frame.planes:
                    plane.update(bytes(plane.buffer_size))
            self._pts += int(90000 / max(1.0, fps))
            frame.pts = self._pts
            frame.time_base = fractions.Fraction(1, 90000)
            return frame

    class MicAudioTrack(MediaStreamTrack):
        kind = "audio"

        def __init__(self):
            super().__init__()
            self._pts = 0
            self._chunks = mic.chunks() if mic is not None else None

        async def recv(self):
            if self._chunks is not None:
                pcm = await self._chunks.__anext__()
            else:
                await asyncio.sleep(0.02)
                pcm = b"\x00\x00" * 320        # 20 ms silence @16 kHz
            frame = av.AudioFrame(format="s16", layout="mono",
                                  samples=len(pcm) // 2)
            frame.planes[0].update(pcm)
            frame.sample_rate = SAMPLE_RATE
            frame.pts = self._pts
            frame.time_base = fractions.Fraction(1, SAMPLE_RATE)
            self._pts += len(pcm) // 2
            return frame

    return ScreenVideoTrack(), MicAudioTrack()


def _pil_from_png(png: bytes):
    from PIL import Image
    return Image.open(io.BytesIO(png)).convert("RGB")


async def run_webrtc_loopback(duration: float = 3.0,
                              screen_source=None) -> dict:
    """Two aiortc peers in one process: sender streams screen+mic,
    receiver feeds the mailbox + audio mic.  Proves the transport
    end-to-end where aiortc is installed; raises WebRTCUnavailable
    (install hint) where it is not.  Not a desktop substitute."""
    ensure_aiortc()
    sig_a, sig_b = InMemorySignaling.pair()
    sender = WebRTCPeer(sig_a)
    receiver = WebRTCPeer(sig_b)
    video, audio = make_sender_tracks(screen_source=screen_source)
    sender.add_sender_tracks(video, audio)
    try:
        await asyncio.gather(sender.negotiate("offerer"),
                             receiver.negotiate("answerer"))
        await asyncio.sleep(duration)
        stats = {"signaling": "loopback (in-memory)",
                 "video": receiver.screen_source.frames.stats,
                 "audio_chunks_received":
                     receiver.audio_mic.chunks_received}
        # Drain whatever audio arrived so the count is meaningful.
        return stats
    finally:
        await sender.close()
        await receiver.close()


async def run_fake_webrtc_demo(frames: int = 30) -> dict:
    """Stdlib-only loopback: fake tracks through the same mailbox /
    ASR path, for machines without aiortc.  Clearly labelled fake --
    it exercises conversion + backpressure, not the wire protocol."""
    video = FakeVideoTrack([
        FakeVideoFrame(elements={"save": (720, 600)}, timestamp=i / 30)
        for i in range(frames)])
    source = WebRTCScreenSource(video)
    await source.frames.pump()
    audio = FakeAudioTrack([FakeAudioFrame(pcm=b"\x01\x00" * 1600)
                            for _ in range(3)])
    mic = WebRTCAudioMic(audio)
    chunks = [chunk async for chunk in mic.chunks()]
    return {"signaling": "fake tracks (no aiortc; not wire WebRTC)",
            "video": source.frames.stats,
            "audio_chunks_received": len(chunks),
            "latest_frame_version": source.capture().version}
