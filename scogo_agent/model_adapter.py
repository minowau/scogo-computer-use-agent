"""Real multimodal model adapter: OpenAI-compatible vision API.

Configuration is environment-only (never hardcode a key):
    OPENAI_API_KEY   required for the real adapter
    OPENAI_MODEL     default "gpt-4o-mini" (any vision model works)
    OPENAI_BASE_URL  default "https://api.openai.com/v1"
                     (point at any OpenAI-compatible endpoint)
    SCOGO_PROMPT_CACHE          auto|openai|anthropic|off (default auto:
                                anthropic when the base URL/model look
                                Anthropic/Claude, else openai)
    SCOGO_PROMPT_CACHE_RETENTION  optional OpenAI prompt_cache_retention
                                value (e.g. "24h"); sent only when set
    SCOGO_ANTHROPIC_CACHE_TTL   optional "5m"|"1h" cache_control ttl
    SCOGO_CONTEXT_DELTA         1 (default) omit an unchanged screenshot
                                and send an element delta instead;
                                0 always resend the screenshot
    SCOGO_HTTP_TRANSPORT        auto|http.client|httpx (default auto:
                                httpx when installed, else http.client)

Latency hygiene, per the post's "persistent connections + prompt
caching" suggestion:

  * Persistent connections -- one pooled keep-alive transport per
    model instance (http.client connection pool, or a long-lived
    httpx.Client when available), reused across calls instead of a
    fresh TCP+TLS handshake per inference.  A pooled connection is
    only reused after a fully-read response; early exit on the
    action token discards it (unread body), and a stale pooled
    connection is retried once on a fresh one.
  * Prompt caching -- the system prompt + stable task context form a
    byte-stable prefix, always first, with the dynamic instruction
    and screenshot last.  OpenAI mode sends a stable
    ``prompt_cache_key`` (hash of model + stable prefix);
    Anthropic mode marks the stable blocks with
    ``cache_control: ephemeral``.  Usage chunks are parsed for
    cached-token counts (OpenAI ``prompt_tokens_details.cached_tokens``,
    Anthropic ``cache_read_input_tokens`` /
    ``cache_creation_input_tokens``) into cache metrics.  Note: usage
    arrives at the *end* of a stream, so an early exit on the action
    token may not see it -- metrics count what was actually observed.
  * Context delta -- when the screenshot is unchanged since the last
    call (same frame hash / image bytes), it is not resent; a short
    "unchanged + element delta" note goes instead.  This assumes a
    sessionful / cache-backed endpoint can reuse prior grounding;
    set SCOGO_CONTEXT_DELTA=0 for a purely stateless endpoint.

Contract matches MockMultimodalModel.stream(): an async generator
yielding {"type": "text", ...} chunks, {"type": "usage", ...} when
the provider reports usage, and one {"type": "action", "action":
Action} as soon as the streamed JSON action object is complete --
the caller executes then and closes the stream instead of waiting
for rationale tokens.  Cancellation token and timeout are honoured
between streamed chunks; a superseded generation aborts.

Transport is injectable for tests: ``transport(url, headers, payload,
timeout) -> Iterable[str]`` yielding SSE lines.  The default is the
persistent transport above, run in a worker thread so the event
loop never blocks.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import http.client
import json
import os
import threading
import urllib.parse

from .core import Action, CancellationToken, Frame, Instruction, \
    InferenceCancelled, MockMultimodalModel

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"

# Byte-stable prefix: never interpolate anything dynamic into these.
SYSTEM_PROMPT = (
    "You are a computer-use grounding model. Given a screenshot and an "
    "instruction, reply with ONE JSON object first, exactly: "
    '{"target": "<element name>", "x": <int>, "y": <int>} '
    "with pixel coordinates of the element centre. After the JSON you "
    "may add a one-line rationale."
)
STABLE_CONTEXT = (
    "Task: ground the named UI element in the screenshot. Coordinates "
    "are absolute pixels in the captured screen, origin top-left. "
    "Reply with the action JSON first and nothing before it. If the "
    "element is not visible, still return your best-guess centre "
    "coordinates for where it should be."
)


class ModelAdapterError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Persistent HTTP transport (connection pooling / keep-alive)
# --------------------------------------------------------------------------

class PersistentHTTPTransport:
    """Callable SSE transport with a keep-alive connection pool.

    ``connection_factory(scheme, host, port, timeout)`` is injectable
    for tests (fake connections); default http.client, or a
    persistent httpx.Client when backend="httpx"/auto+installed.
    """

    def __init__(self, backend: str | None = None,
                 connection_factory=None) -> None:
        self.backend = (backend or os.environ.get(
            "SCOGO_HTTP_TRANSPORT", "auto")).lower()
        self.connection_factory = connection_factory
        self._pool: dict[tuple, list] = {}
        self._lock = threading.Lock()
        self._httpx_client = None
        self.backend_used = None
        self.stats = {"requests": 0, "connections_created": 0,
                      "connections_reused": 0, "connections_discarded": 0,
                      "stale_retries": 0}

    # -- pool helpers ------------------------------------------------------
    def _new_connection(self, scheme, host, port, timeout):
        self.stats["connections_created"] += 1
        if self.connection_factory is not None:
            return self.connection_factory(scheme, host, port, timeout)
        cls = http.client.HTTPSConnection if scheme == "https" \
            else http.client.HTTPConnection
        return cls(host, port, timeout=timeout)

    def _checkout(self, key, scheme, host, port, timeout):
        with self._lock:
            pooled = self._pool.get(key) or []
            if pooled:
                conn = pooled.pop()
                self.stats["connections_reused"] += 1
                return conn, True
        return self._new_connection(scheme, host, port, timeout), False

    def _checkin(self, key, conn, reusable: bool) -> None:
        if reusable:
            with self._lock:
                self._pool.setdefault(key, []).append(conn)
        else:
            self.stats["connections_discarded"] += 1
            try:
                conn.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            pooled = [c for conns in self._pool.values() for c in conns]
            self._pool.clear()
        for conn in pooled:
            try:
                conn.close()
            except Exception:
                pass
        if self._httpx_client is not None:
            self._httpx_client.close()
            self._httpx_client = None

    # -- httpx backend (optional) ------------------------------------------
    def _httpx(self):
        if self._httpx_client is None:
            import httpx  # optional; caller handles ImportError
            self._httpx_client = httpx.Client(
                limits=httpx.Limits(max_keepalive_connections=4))
        return self._httpx_client

    def _call_httpx(self, url, headers, payload, timeout):
        client = self._httpx()
        self.backend_used = "httpx"
        with client.stream("POST", url, json=payload, headers=headers,
                           timeout=timeout) as response:
            if response.status_code >= 400:
                body = response.read()[:300]
                raise ModelAdapterError(
                    f"model HTTP {response.status_code}: {body!r}")
            yield from response.iter_lines()

    # -- http.client backend -------------------------------------------------
    def _call_http_client(self, url, headers, payload, timeout):
        self.backend_used = "http.client"
        parsed = urllib.parse.urlsplit(url)
        scheme = parsed.scheme or "https"
        host = parsed.hostname
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        key = (scheme, host, port)
        body = json.dumps(payload).encode()
        send_headers = {**headers, "Connection": "keep-alive",
                        "Accept": "text/event-stream",
                        "Content-Length": str(len(body))}
        attempt = 0
        while True:
            attempt += 1
            conn, reused = self._checkout(key, scheme, host, port, timeout)
            completed = False
            settled = False       # connection already returned/discarded
            response = None
            try:
                conn.request("POST", path, body=body, headers=send_headers)
                response = conn.getresponse()
                if response.status >= 400:
                    detail = response.read()[:300]
                    raise ModelAdapterError(
                        f"model HTTP {response.status}: {detail!r}")
                for raw in response:
                    yield raw.decode("utf-8", "replace") \
                        if isinstance(raw, (bytes, bytearray)) else raw
                completed = True
                return
            except (http.client.RemoteDisconnected, ConnectionResetError,
                    BrokenPipeError) as exc:
                # Stale pooled connection (server closed it while idle):
                # retry once on a fresh connection.  Only when reused --
                # a fresh connection failing is a real error, and a POST
                # that may have reached the server is not blindly resent
                # beyond this one well-known idle-close case.
                self._checkin(key, conn, reusable=False)
                settled = True
                if reused and attempt == 1:
                    self.stats["stale_retries"] += 1
                    continue
                raise ModelAdapterError(
                    f"model connection failed: {exc}") from exc
            finally:
                if not settled:
                    # Reuse only after a fully-read response; early
                    # exit (unread body) or an error discards it.
                    reusable = completed and not getattr(
                        response, "will_close", False)
                    self._checkin(key, conn, reusable=reusable)

    def __call__(self, url, headers, payload, timeout):
        self.stats["requests"] += 1
        if self.backend in ("auto", "httpx") \
                and self.connection_factory is None:
            try:
                yield from self._call_httpx(url, headers, payload, timeout)
                return
            except ImportError:
                if self.backend == "httpx":
                    raise ModelAdapterError(
                        "SCOGO_HTTP_TRANSPORT=httpx but httpx is not "
                        "installed: pip install httpx")
                # auto: fall through to http.client
        yield from self._call_http_client(url, headers, payload, timeout)


def _default_transport(url, headers, payload, timeout):
    """Backwards-compatible one-shot wrapper (new pool per call);
    the model itself holds a persistent transport instance."""
    yield from PersistentHTTPTransport()(url, headers, payload, timeout)


# --------------------------------------------------------------------------
# SSE parsing
# --------------------------------------------------------------------------

def extract_action_json(buffer: str) -> dict | None:
    """Return the first complete {...} JSON object in streamed text."""
    start = buffer.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(buffer)):
        if buffer[i] == "{":
            depth += 1
        elif buffer[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(buffer[start:i + 1])
                except json.JSONDecodeError:
                    return None
                if {"target", "x", "y"} <= obj.keys():
                    return obj
                return None
    return None


def _sse_obj(line: str) -> dict | None:
    line = line.strip()
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if data == "[DONE]":
        return None
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return None


def parse_sse_delta(line: str) -> str | None:
    """Text delta from one SSE line (OpenAI or Anthropic shape)."""
    obj = _sse_obj(line)
    if obj is None:
        return None
    try:
        return obj["choices"][0]["delta"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        pass
    delta = obj.get("delta") or {}
    if isinstance(delta, dict) and delta.get("type") == "text_delta":
        return delta.get("text") or ""
    return None


def parse_sse_usage(line: str) -> dict | None:
    """Normalised usage from an SSE line, else None.

    OpenAI:    usage{prompt_tokens, completion_tokens,
                      prompt_tokens_details{cached_tokens}}
    Anthropic: usage{input_tokens, output_tokens,
                      cache_read_input_tokens,
                      cache_creation_input_tokens}
    """
    obj = _sse_obj(line)
    if obj is None:
        return None
    usage = obj.get("usage")
    if not usage and isinstance(obj.get("message"), dict):
        usage = obj["message"].get("usage")
    if not isinstance(usage, dict) or not usage:
        return None
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens",
                         usage.get("cache_read_input_tokens", 0)) or 0
    return {
        "prompt_tokens": usage.get("prompt_tokens",
                                   usage.get("input_tokens", 0)) or 0,
        "completion_tokens": usage.get("completion_tokens",
                                       usage.get("output_tokens", 0)) or 0,
        "cached_tokens": int(cached),
        "cache_creation_tokens":
            int(usage.get("cache_creation_input_tokens", 0) or 0),
        "raw": usage,
    }


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

class OpenAICompatibleVisionModel:
    """Streaming vision model with the mock's interface + counters."""

    INPUT_TOKENS_PER_CALL = 1200   # cost-proxy assumption, as in mock
    OUTPUT_TOKENS_PER_CHUNK = 20

    def __init__(self, api_key: str | None = None,
                 model: str | None = None,
                 base_url: str | None = None,
                 timeout: float = 10.0, transport=None,
                 prompt_cache: str | None = None,
                 context_delta: bool | None = None) -> None:
        self.api_key = api_key if api_key is not None \
            else os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ModelAdapterError(
                "OPENAI_API_KEY is not set; export it or use the mock "
                "model (default without --real-model).")
        self.model = model or os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
        self.base_url = (base_url
                         or os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URL)
                         ).rstrip("/")
        self.timeout = timeout
        # Persistent pooled transport, reused across calls.
        self.persistent_transport = None if transport is not None \
            else PersistentHTTPTransport()
        self.transport = transport or self.persistent_transport
        # Prompt-cache mode: auto-detect Anthropic vs OpenAI.
        mode = (prompt_cache or os.environ.get(
            "SCOGO_PROMPT_CACHE", "auto")).lower()
        if mode == "auto":
            mode = "anthropic" if ("anthropic" in self.base_url
                                   or "claude" in self.model.lower()) \
                else "openai"
        self.prompt_cache_mode = mode if mode in (
            "openai", "anthropic", "off") else "openai"
        self.context_delta = context_delta if context_delta is not None \
            else os.environ.get("SCOGO_CONTEXT_DELTA", "1") != "0"
        # Stable cache key: same model + same stable prefix => same key.
        digest = hashlib.sha256(
            f"{self.model}\n{SYSTEM_PROMPT}\n{STABLE_CONTEXT}"
            .encode()).hexdigest()
        self.prompt_cache_key = f"scogo-{digest[:32]}"
        self.calls = 0
        self.completed = 0
        self.cancelled = 0
        self.chunks_emitted = 0
        # Cache / delta metrics (observed usage only; see module doc).
        self.cache_prompt_tokens = 0
        self.cache_cached_tokens = 0
        self.cache_creation_tokens = 0
        self.cache_hits = 0               # calls reporting cached > 0
        self.usage_reports = 0
        self.last_usage: dict | None = None
        self.screenshots_sent = 0
        self.screenshots_omitted_unchanged = 0
        self._last_signature: str | None = None
        self._last_elements: dict = {}

    # -- metrics -------------------------------------------------------------
    def cache_stats(self) -> dict:
        return {
            "mode": self.prompt_cache_mode,
            "prompt_cache_key": self.prompt_cache_key,
            "usage_reports": self.usage_reports,
            "cache_hits": self.cache_hits,
            "prompt_tokens": self.cache_prompt_tokens,
            "cached_tokens": self.cache_cached_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "cache_hit_rate": (self.cache_cached_tokens
                               / self.cache_prompt_tokens
                               if self.cache_prompt_tokens else 0.0),
            "screenshots_sent": self.screenshots_sent,
            "screenshots_omitted_unchanged":
                self.screenshots_omitted_unchanged,
        }

    def connection_stats(self) -> dict:
        if self.persistent_transport is None:
            return {"backend": "injected-transport"}
        return {"backend": self.persistent_transport.backend_used
                or self.persistent_transport.backend,
                **self.persistent_transport.stats}

    def close(self) -> None:
        if self.persistent_transport is not None:
            self.persistent_transport.close()

    # -- payload -------------------------------------------------------------
    @staticmethod
    def _frame_signature(frame) -> str:
        image_png = getattr(frame, "image_png", None)
        if image_png:
            return "png:" + hashlib.sha256(image_png).hexdigest()
        frame_hash = getattr(frame, "frame_hash", "") or ""
        if frame_hash.strip("0"):
            return "hash:" + frame_hash
        elements = getattr(frame, "elements", {}) or {}
        return "elements:" + json.dumps(
            {k: list(v) for k, v in sorted(elements.items())},
            sort_keys=True)

    def _element_delta(self, elements: dict) -> str:
        added = {k: v for k, v in elements.items()
                 if k not in self._last_elements}
        removed = [k for k in self._last_elements if k not in elements]
        moved = {k: v for k, v in elements.items()
                 if k in self._last_elements
                 and tuple(v) != tuple(self._last_elements[k])}
        parts = []
        if added:
            parts.append(f"appeared {added}")
        if moved:
            parts.append(f"moved {moved}")
        if removed:
            parts.append(f"removed {removed}")
        return "; ".join(parts) if parts else "no element changes"

    def build_payload(self, frame, instruction: Instruction) -> dict:
        elements = dict(getattr(frame, "elements", {}) or {})
        signature = self._frame_signature(frame)
        unchanged = signature == self._last_signature
        image_png = getattr(frame, "image_png", None)

        # Stable prefix first (cacheable), dynamic content last.
        content: list[dict] = []
        if self.prompt_cache_mode == "anthropic":
            content.append({"type": "text", "text": STABLE_CONTEXT,
                            "cache_control": self._cache_control()})
        else:
            content.append({"type": "text", "text": STABLE_CONTEXT})

        if image_png and not (unchanged and self.context_delta):
            b64 = base64.b64encode(image_png).decode()
            content.append({"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{b64}"}})
            self.screenshots_sent += 1
        elif image_png and unchanged and self.context_delta:
            self.screenshots_omitted_unchanged += 1
            content.append({"type": "text", "text":
                            "Screenshot unchanged since the previous "
                            f"call (frame v{getattr(frame, 'version', '?')}); "
                            "reuse prior grounding. Element delta: "
                            + self._element_delta(elements)})

        dynamic = (f"Instruction: {instruction.text}\n"
                   f"Target element: {instruction.target}")
        if not image_png:
            # Simulated frame: describe known elements textually so the
            # adapter still works end-to-end in tests / dry runs.
            dynamic += f"\nKnown elements (name: x,y): {elements}"
        content.append({"type": "text", "text": dynamic})

        if self.prompt_cache_mode == "anthropic":
            system = [{"type": "text", "text": SYSTEM_PROMPT,
                       "cache_control": self._cache_control()}]
        else:
            system = SYSTEM_PROMPT
        payload: dict = {
            "model": self.model,
            "stream": True,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
        }
        if self.prompt_cache_mode == "openai":
            payload["prompt_cache_key"] = self.prompt_cache_key
            retention = os.environ.get("SCOGO_PROMPT_CACHE_RETENTION")
            if retention:
                payload["prompt_cache_retention"] = retention
            payload["stream_options"] = {"include_usage": True}
        self._last_signature = signature
        self._last_elements = elements
        return payload

    @staticmethod
    def _cache_control() -> dict:
        control = {"type": "ephemeral"}
        ttl = os.environ.get("SCOGO_ANTHROPIC_CACHE_TTL")
        if ttl in ("5m", "1h"):
            control["ttl"] = ttl
        return control

    def _record_usage(self, usage: dict) -> None:
        self.usage_reports += 1
        self.last_usage = usage
        self.cache_prompt_tokens += usage["prompt_tokens"]
        self.cache_cached_tokens += usage["cached_tokens"]
        self.cache_creation_tokens += usage["cache_creation_tokens"]
        if usage["cached_tokens"] > 0:
            self.cache_hits += 1

    async def stream(self, frame, instruction: Instruction,
                     token: CancellationToken):
        self.calls += 1
        payload = self.build_payload(frame, instruction)
        headers = {"Content-Type": "application/json",
                   "Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url}/chat/completions"
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        stop = threading.Event()

        def produce():
            iterator = None
            try:
                iterator = iter(self.transport(url, headers, payload,
                                               self.timeout))
                for line in iterator:
                    if stop.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, ("line", line))
            except Exception as exc:  # surfaced to the consumer below
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
            finally:
                # Closing the transport generator releases/discards the
                # pooled connection promptly on early exit.
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()
                loop.call_soon_threadsafe(queue.put_nowait, ("end", None))

        thread = threading.Thread(target=produce, daemon=True)
        thread.start()
        buffer = ""
        action_sent = False
        try:
            while True:
                token.raise_if_cancelled()
                try:
                    kind, value = await asyncio.wait_for(
                        queue.get(), timeout=self.timeout)
                except asyncio.TimeoutError as exc:
                    raise ModelAdapterError(
                        f"model stream timed out after {self.timeout}s"
                    ) from exc
                if kind == "error":
                    raise ModelAdapterError(f"model transport failed: {value}")
                if kind == "end":
                    break
                usage = parse_sse_usage(value)
                if usage is not None:
                    self._record_usage(usage)
                    yield {"type": "usage", "usage": usage}
                    continue
                delta = parse_sse_delta(value)
                if delta is None:
                    continue
                buffer += delta
                self.chunks_emitted += 1
                if not action_sent:
                    obj = extract_action_json(buffer)
                    if obj is not None:
                        action_sent = True
                        yield {"type": "action", "action": Action(
                            target=str(obj["target"]), x=int(obj["x"]),
                            y=int(obj["y"]),
                            frame_version=getattr(frame, "version", 0),
                            generation=instruction.generation)}
                        continue
                yield {"type": "text", "text": delta}
            if not action_sent:
                raise ModelAdapterError(
                    f"model reply contained no action JSON: {buffer[:200]!r}")
            self.completed += 1
        except InferenceCancelled:
            self.cancelled += 1
            raise
        finally:
            stop.set()


def make_model(real: bool = False, **mock_kwargs):
    """Real adapter when requested AND a key is configured; otherwise
    the mock, so the demo never breaks for lack of a key."""
    if real and os.environ.get("OPENAI_API_KEY"):
        return OpenAICompatibleVisionModel()
    return MockMultimodalModel(**mock_kwargs)
