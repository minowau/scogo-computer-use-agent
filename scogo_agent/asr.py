"""Speech recognition: partial-transcript streaming interface + adapters.

Every provider exposes the same async stream:

    async for event in provider.stream():
        event.text, event.is_final, event.confidence, event.provider

Partials matter: the listen loop speculatively starts inference on a
partial ("click Subm...") and cancels on a mind-change, so providers
emit growing partials, then a final per utterance.

Providers (optional, lazily imported; text fallback always works):
  text               stdin / file / queue lines (no mic, no deps)
  faster-whisper     local Whisper (pip install faster-whisper),
                     chunked mic/file audio, word-level partials
  openai-whisper     Whisper API (OPENAI_API_KEY), chunked audio
  vosk               offline streaming ASR with true partials
                     (pip install vosk + a model dir, VOSK_MODEL_PATH)
  speechrecognition  SpeechRecognition library (pip install
                     SpeechRecognition); finals via background listener

Microphone capture is separate and injectable: SoundDeviceMic
(pip install sounddevice) or PyAudioMic (pip install pyaudio), both
yielding 16 kHz mono int16 PCM chunks.  Tests inject FakeMic +
fake transcribers; nothing here needs hardware to import.
"""
from __future__ import annotations
import asyncio
import io
import json
import os
import sys
import time
import urllib.request
import uuid
import wave
from dataclasses import dataclass

SAMPLE_RATE = 16000


class ASRUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class TranscriptEvent:
    text: str
    is_final: bool
    confidence: float = 0.0
    timestamp: float = 0.0
    provider: str = "text"


def pcm_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()


def wav_to_pcm(wav_bytes: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        return wav.readframes(wav.getnframes()), wav.getframerate()


# --------------------------------------------------------------------------
# Microphone sources: async iterator of PCM chunks (16k mono int16)
# --------------------------------------------------------------------------

class MicSource:
    name = "abstract"
    async def chunks(self):  # pragma: no cover - interface
        raise NotImplementedError
        yield b""


class FakeMic(MicSource):
    """Tests / file replay: pre-recorded PCM chunks."""
    name = "fake"
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)
    async def chunks(self):
        for chunk in self._chunks:
            yield chunk


class SoundDeviceMic(MicSource):
    name = "sounddevice"
    def __init__(self, sample_rate: int = SAMPLE_RATE,
                 chunk_seconds: float = 0.25) -> None:
        self.sample_rate = sample_rate
        self.chunk_frames = int(sample_rate * chunk_seconds)
    async def chunks(self):
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise ASRUnavailable(
                "Microphone capture needs sounddevice: pip install "
                "sounddevice (or pyaudio), or use --asr text.") from exc
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        def callback(indata, frames, time_info, status):
            loop.call_soon_threadsafe(queue.put_nowait, bytes(indata))
        stream = sd.RawInputStream(
            samplerate=self.sample_rate, channels=1, dtype="int16",
            blocksize=self.chunk_frames, callback=callback)
        with stream:
            while True:
                yield await queue.get()


class PyAudioMic(MicSource):
    name = "pyaudio"
    def __init__(self, sample_rate: int = SAMPLE_RATE,
                 chunk_seconds: float = 0.25) -> None:
        self.sample_rate = sample_rate
        self.chunk_frames = int(sample_rate * chunk_seconds)
    async def chunks(self):
        try:
            import pyaudio
        except ImportError as exc:
            raise ASRUnavailable(
                "Microphone capture needs pyaudio: pip install pyaudio "
                "(or sounddevice), or use --asr text.") from exc
        audio = pyaudio.PyAudio()
        stream = audio.open(format=pyaudio.paInt16, channels=1,
                            rate=self.sample_rate, input=True,
                            frames_per_buffer=self.chunk_frames)
        try:
            while True:
                yield await asyncio.to_thread(
                    stream.read, self.chunk_frames, False)
        finally:
            stream.stop_stream()
            stream.close()
            audio.terminate()


def make_mic() -> MicSource:
    """sounddevice preferred, pyaudio fallback, clear error otherwise."""
    try:
        import sounddevice  # noqa: F401
        return SoundDeviceMic()
    except ImportError:
        pass
    try:
        import pyaudio  # noqa: F401
        return PyAudioMic()
    except ImportError:
        raise ASRUnavailable(
            "No microphone backend: pip install sounddevice (preferred) "
            "or pyaudio; or use --asr text / --audio-file.")


# --------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------

class ASRProvider:
    name = "abstract"
    async def stream(self):  # pragma: no cover - interface
        raise NotImplementedError
        yield TranscriptEvent("", True)


class TextInputASR(ASRProvider):
    """Fallback: lines from a queue, a file, or stdin.  Each line is a
    final transcript; a line ending in '...' is emitted as a partial
    first, so speculative/cancellation behaviour is testable by typing.
    """
    name = "text"
    def __init__(self, lines=None, path: str | None = None,
                 queue: asyncio.Queue | None = None) -> None:
        self._lines = lines
        self._path = path
        self._queue = queue

    async def stream(self):
        if self._queue is not None:
            while True:
                line = await self._queue.get()
                if line is None:
                    return
                for event in self._events(str(line)):
                    yield event
            return
        if self._path and self._path != "-":
            with open(self._path, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
        elif self._lines is not None:
            lines = list(self._lines)
        else:  # stdin, read in a thread so the loop never blocks
            lines = None
            while True:
                line = await asyncio.to_thread(sys.stdin.readline)
                if not line:
                    return
                for event in self._events(line):
                    yield event
        for line in lines or []:
            for event in self._events(line):
                yield event

    def _events(self, line: str):
        text = line.strip()
        if not text:
            return
        now = time.monotonic()
        if text.endswith("..."):
            yield TranscriptEvent(text[:-3].strip(), False, 0.6, now, "text")
        else:
            yield TranscriptEvent(text, True, 1.0, now, "text")


class ChunkedASR(ASRProvider):
    """Base for chunk-transcribing providers (Whisper family): buffer
    mic/file audio, transcribe growing windows, emit partials when the
    text changes, finalise on silence-length gap or stream end.
    ``transcribe(pcm) -> (text, confidence)`` is the provider hook."""
    name = "chunked"
    def __init__(self, mic: MicSource | None = None,
                 audio_path: str | None = None,
                 chunk_seconds: float = 1.0,
                 sample_rate: int = SAMPLE_RATE) -> None:
        self.mic = mic
        self.audio_path = audio_path
        self.chunk_bytes = int(sample_rate * 2 * chunk_seconds)
        self.sample_rate = sample_rate

    async def _audio_chunks(self):
        if self.audio_path:
            with open(self.audio_path, "rb") as handle:
                data = handle.read()
            pcm, _ = wav_to_pcm(data) if data[:4] == b"RIFF" else (data, self.sample_rate)
            for i in range(0, len(pcm), self.chunk_bytes):
                yield pcm[i:i + self.chunk_bytes]
            return
        mic = self.mic or make_mic()
        async for chunk in mic.chunks():
            yield chunk

    async def transcribe(self, pcm: bytes) -> tuple[str, float]:
        raise NotImplementedError

    async def stream(self):
        buffer = b""
        last_partial = ""
        async for chunk in self._audio_chunks():
            buffer += chunk
            if len(buffer) < self.chunk_bytes:
                continue
            text, confidence = await self.transcribe(buffer)
            text = text.strip()
            if text and text != last_partial:
                last_partial = text
                yield TranscriptEvent(text, False, confidence,
                                      time.monotonic(), self.name)
        if buffer:
            text, confidence = await self.transcribe(buffer)
            text = text.strip()
            if text:
                yield TranscriptEvent(text, True, confidence,
                                      time.monotonic(), self.name)


class FasterWhisperASR(ChunkedASR):
    """Local faster-whisper. Model size via WHISPER_MODEL (default
    'base'); first run downloads weights. transcriber injectable."""
    name = "faster-whisper"
    def __init__(self, model_size: str | None = None, transcriber=None,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.model_size = model_size or os.environ.get("WHISPER_MODEL", "base")
        self._transcriber = transcriber
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise ASRUnavailable(
                    "faster-whisper not installed: pip install "
                    "faster-whisper (or --asr openai-whisper|vosk|text)."
                ) from exc
            self._model = WhisperModel(self.model_size, device="auto",
                                       compute_type="int8")
        return self._model

    async def transcribe(self, pcm: bytes) -> tuple[str, float]:
        if self._transcriber is not None:
            result = self._transcriber(pcm)
            return result if isinstance(result, tuple) else (result, 0.8)
        model = await asyncio.to_thread(self._load)
        def run():
            import array
            samples = array.array("h")
            samples.frombytes(pcm[:len(pcm) // 2 * 2])
            floats = [s / 32768.0 for s in samples]
            try:
                import numpy as np
                audio = np.array(floats, dtype=np.float32)
            except ImportError:
                audio = floats
            segments, _info = model.transcribe(audio, language="en",
                                               beam_size=1)
            parts, probs = [], []
            for segment in segments:
                parts.append(segment.text)
                probs.append(getattr(segment, "avg_logprob", -0.3))
            confidence = max(0.0, min(1.0, 1.0 + (sum(probs) / len(probs))
                                      )) if probs else 0.0
            return "".join(parts).strip(), confidence
        return await asyncio.to_thread(run)


class OpenAIWhisperASR(ChunkedASR):
    """OpenAI Whisper API (or compatible): POST /audio/transcriptions
    per chunk window. Env: OPENAI_API_KEY, OPENAI_BASE_URL,
    WHISPER_API_MODEL (default whisper-1). Transport injectable."""
    name = "openai-whisper"
    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, transport=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        if not self.api_key and transport is None:
            raise ASRUnavailable(
                "OPENAI_API_KEY not set for --asr openai-whisper; export "
                "it or use --asr faster-whisper|vosk|text.")
        self.base_url = (base_url or os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.environ.get("WHISPER_API_MODEL", "whisper-1")
        self.transport = transport

    def _post(self, wav: bytes) -> dict:
        if self.transport is not None:
            return self.transport(self.base_url, self.api_key, self.model, wav)
        boundary = "----scogo" + uuid.uuid4().hex
        body = b""
        for field_name, value in (("model", self.model),
                                  ("response_format", "json")):
            body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                     f'name="{field_name}"\r\n\r\n{value}\r\n').encode()
        body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                 f'name="file"; filename="chunk.wav"\r\n'
                 f"Content-Type: audio/wav\r\n\r\n").encode() + wav + \
            f"\r\n--{boundary}--\r\n".encode()
        request = urllib.request.Request(
            f"{self.base_url}/audio/transcriptions", data=body, method="POST",
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode())

    async def transcribe(self, pcm: bytes) -> tuple[str, float]:
        result = await asyncio.to_thread(self._post, pcm_to_wav(pcm, self.sample_rate))
        return str(result.get("text", "")).strip(), 0.85


class VoskASR(ASRProvider):
    """Offline streaming ASR with true partials (KaldiRecognizer).
    Needs pip install vosk + model dir (VOSK_MODEL_PATH). Recognizer
    factory injectable for tests."""
    name = "vosk"
    def __init__(self, mic: MicSource | None = None,
                 audio_path: str | None = None,
                 model_path: str | None = None, recognizer=None) -> None:
        self.mic = mic
        self.audio_path = audio_path
        self.model_path = model_path or os.environ.get("VOSK_MODEL_PATH")
        self._recognizer = recognizer

    def _load_recognizer(self):
        if self._recognizer is not None:
            return self._recognizer
        try:
            from vosk import KaldiRecognizer, Model
        except ImportError as exc:
            raise ASRUnavailable(
                "vosk not installed: pip install vosk, download a model "
                "from alphacephei.com/vosk/models and set VOSK_MODEL_PATH."
            ) from exc
        if not self.model_path:
            raise ASRUnavailable(
                "VOSK_MODEL_PATH not set (path to a downloaded Vosk model).")
        return KaldiRecognizer(Model(self.model_path), SAMPLE_RATE)

    async def stream(self):
        recognizer = await asyncio.to_thread(self._load_recognizer)
        if self.audio_path:
            with open(self.audio_path, "rb") as handle:
                data = handle.read()
            pcm, _ = wav_to_pcm(data) if data[:4] == b"RIFF" else (data, SAMPLE_RATE)
            chunks = [pcm[i:i + 8000] for i in range(0, len(pcm), 8000)]
            source = FakeMic(chunks)
        else:
            source = self.mic or make_mic()
        last_partial = ""
        async for chunk in source.chunks():
            if recognizer.AcceptWaveform(chunk):
                text = json.loads(recognizer.Result()).get("text", "").strip()
                if text:
                    yield TranscriptEvent(text, True, 0.9,
                                          time.monotonic(), self.name)
                    last_partial = ""
            else:
                text = json.loads(recognizer.PartialResult()).get(
                    "partial", "").strip()
                if text and text != last_partial:
                    last_partial = text
                    yield TranscriptEvent(text, False, 0.7,
                                          time.monotonic(), self.name)
        text = json.loads(recognizer.FinalResult()).get("text", "").strip()
        if text:
            yield TranscriptEvent(text, True, 0.9, time.monotonic(), self.name)


class SpeechRecognitionASR(ASRProvider):
    """SpeechRecognition library: background listener -> final events
    (engine: vosk|google|sphinx). No true partials from this library;
    use --asr vosk for partials. Recognizer injectable for tests."""
    name = "speechrecognition"
    def __init__(self, engine: str = "vosk", recognizer=None,
                 audio_path: str | None = None) -> None:
        self.engine = engine
        self._recognizer = recognizer
        self.audio_path = audio_path

    def _load(self):
        if self._recognizer is not None:
            return self._recognizer
        try:
            import speech_recognition as sr
        except ImportError as exc:
            raise ASRUnavailable(
                "SpeechRecognition not installed: pip install "
                "SpeechRecognition (plus PyAudio for the mic).") from exc
        return sr.Recognizer()

    def _recognise(self, recognizer, audio) -> str:
        method = {"vosk": "recognize_vosk", "google": "recognize_google",
                  "sphinx": "recognize_sphinx"}.get(self.engine,
                                                    "recognize_google")
        return getattr(recognizer, method)(audio)

    async def stream(self):
        recognizer = self._load()
        if self.audio_path:
            import speech_recognition as sr
            with sr.AudioFile(self.audio_path) as source:
                audio = recognizer.record(source)
            text = await asyncio.to_thread(self._recognise, recognizer, audio)
            if text.strip():
                yield TranscriptEvent(text.strip(), True, 0.85,
                                      time.monotonic(), self.name)
            return
        try:
            import speech_recognition as sr
        except ImportError as exc:
            raise ASRUnavailable(
                "SpeechRecognition not installed: pip install "
                "SpeechRecognition PyAudio") from exc
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        def callback(_recognizer, audio):
            try:
                text = self._recognise(_recognizer, audio)
            except Exception:
                return
            if text.strip():
                loop.call_soon_threadsafe(queue.put_nowait, text.strip())
        stop = recognizer.listen_in_background(sr.Microphone(), callback)
        try:
            while True:
                text = await queue.get()
                yield TranscriptEvent(text, True, 0.85,
                                      time.monotonic(), self.name)
        finally:
            stop(wait_for_stop=False)


def make_asr(provider: str = "text", *, mic=None, audio_path=None,
             input_path=None, lines=None, queue=None) -> ASRProvider:
    """Factory for CLI --asr. Unknown/unavailable raises ASRUnavailable
    with install instructions; 'text' always works."""
    provider = (provider or "text").lower()
    if provider == "text":
        return TextInputASR(lines=lines, path=input_path, queue=queue)
    if provider in ("faster-whisper", "faster_whisper", "whisper-local"):
        return FasterWhisperASR(mic=mic, audio_path=audio_path)
    if provider in ("openai-whisper", "whisper-api", "whisper"):
        return OpenAIWhisperASR(mic=mic, audio_path=audio_path)
    if provider == "vosk":
        return VoskASR(mic=mic, audio_path=audio_path)
    if provider in ("speechrecognition", "speech-recognition", "sr"):
        return SpeechRecognitionASR(audio_path=audio_path)
    raise ASRUnavailable(
        f"unknown ASR provider {provider!r} "
        "(text|faster-whisper|openai-whisper|vosk|speechrecognition)")
