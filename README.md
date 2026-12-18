# Scogo computer-use agent — concurrent loops prototype

**Author:** Jaswant Prabhas Jupalli (IIIT Bangalore, Integrated M.Tech CSE) · github.com/minowau

A working prototype for the [Scogo AI internship challenge](https://www.linkedin.com/posts/karansingh7_scogoai-aiengineering-internship-share-7539594969188036610-mU63/) (Karan Singh's post): a computer-use
agent that continuously sees the screen, listens to voice, and acts in
under a second — by **decoupling observe / listen / infer / execute into
concurrent loops** instead of the traditional sequential
`screenshot → model → wait → execute → repeat` cycle.

Pure Python 3.10+ standard library by default: no API key, no
installs. The simulated demo/benchmark run anywhere; **real screenshot
capture, a real OpenAI-compatible vision model, and real mouse
execution are implemented as opt-in adapters** (see *Real mode*
below), with dry-run as the default and graceful fallback when a
backend, display, or API key is missing.

## Run it

```bash
python3 demo.py        # ~4 s: UI shift mid-generation + mid-task mind-change
python3 benchmark.py   # main + ablations + latency sweep + multi-seed; writes results.json + chart.svg
python3 -m unittest discover -s tests -v   # 84 tests

# Real mode (opt-in; dry-run unless --execute):
pip install -r requirements-optional.txt   # mss / Pillow / pyautogui
export OPENAI_API_KEY=...                  # OPENAI_MODEL / OPENAI_BASE_URL optional
python3 demo.py --real-screen --real-model --instruction "click Save"
python3 demo.py --real-screen --real-model --execute   # actually clicks
python3 demo.py --real --asr vosk --element-provider auto  # continuous
python3 demo.py --webrtc            # WebRTC loopback (aiortc; fake-track
                                    # fallback when aiortc is missing)
```

## Architecture

```mermaid
flowchart LR
    subgraph World["Desktop + user (simulated)"]
        SCR[Screen 30 FPS]
        VOX[Voice partials]
    end
    SCR --> OBS[observe loop]
    VOX --> LIS[listen loop]
    OBS -->|latest-frame mailbox<br/>capacity 1, drop stale| INF[infer loop]
    LIS -->|new intent: bump generation,<br/>cancel in-flight inference| INF
    INF -->|streaming model call<br/>execute on action token,<br/>don't wait for rationale| VAL{re-ground check<br/>generation + target pos}
    VAL -->|valid| EXE[execute loop]
    VAL -->|stale: discard,<br/>re-infer on latest frame| INF
    EXE -->|final check, then click| World
```

The four loops (`scogo_agent/agents.py`, `ConcurrentAgent`):

- **observe** — captures frames at 30 FPS into a **capacity-1
  latest-frame mailbox**. A ~2 FPS model can never build a backlog:
  unconsumed frames are overwritten and counted as dropped. The loop
  also tracks the newest frame for re-grounding and wakes inference
  only on meaningful change (diff ≥ threshold).
- **listen** — consumes partial transcripts continuously. As soon as a
  partial identifies the intent (`"click Subm…"`, `"actually click
  Sa…"`) it starts inference *speculatively*, before the final
  transcript. If the intent changes, it bumps the **generation id** and
  cancels the in-flight inference via a cancellation token.
- **infer** — spends a model call only when gated in: a new instruction,
  or a meaningful change that actually affects the target (keyframe +
  relevance gating). It streams the model response and acts **as soon
  as the structured action token is complete**, closing the stream
  instead of waiting for rationale tokens.
- **execute** — re-validates the action at execution time
  (generation still current? target still at those coordinates?) and
  only then clicks. Stale actions are discarded and re-grounded,
  never executed.

The **sequential baseline** (`SequentialAgent`) is the traditional loop:
wait for the final transcript → capture → model (full response) →
execute → repeat, with an extra confirmation call before idling. No
cancellation, no version check, no gating, no early exit. Both agents
run the *same scenario, same mock-model latency (450 ms total, action
token at 220 ms), same seed*.

### The four hard problems from [the post](https://www.linkedin.com/posts/karansingh7_scogoai-aiengineering-internship-share-7539594969188036610-mU63/)

| Problem | Mechanism |
|---|---|
| Backpressure: 30 FPS screen vs ~2 FPS model | Capacity-1 latest-frame mailbox; stale frames dropped + counted, never queued |
| UI changes while generating coordinates | Frame versioning + re-ground check: a version bump alone doesn't invalidate, but if the *target moved*, discard and re-infer on the latest frame |
| User changes instruction mid-sentence | Generation ids + cancellation token; superseded inference aborts mid-stream, and any late action fails the generation check |
| Inference cost of continuous awareness | Keyframe gating (diff threshold) + relevance gating (already done at current coords → no call) + early stream exit after the action token; real mode adds prompt caching, persistent connections and unchanged-screenshot delta (below) |

## Benchmark

Scenario (6.2 s, real time): four tasks — *Submit* (UI shifts while the
model generates), *Cancel → actually Save* (mind-change mid-task),
*Settings* (stable), *Profile* (UI shifts again) — plus an irrelevant
banner appearing, and minor frame noise throughout. Latency is measured
from the first partial that identifies the intent to the first *correct*
execution. Percentiles are nearest-rank over the 4 tasks.

![Benchmark chart](chart.svg)

<!-- BENCHMARK:START -->
| Metric | Sequential baseline | Concurrent (this design) |
|---|---|---|
| Tasks completed correctly | 4/4 | 4/4 |
| End-to-end latency p50 (s) | 0.849 | 0.226 |
| End-to-end latency p95 (s) | 1.054 | 0.441 |
| Actions executed | 7 | 4 |
| Stale actions executed | 3 | 0 |
| Stale actions caught before execution | 0 | 2 |
| Pre-click revalidations (fresh re-capture) | 0 | 4 |
| Aborted before click by revalidation | 0 | 0 |
| Inferences cancelled (superseded) | 0 | 1 |
| Model calls | 11 | 7 |
| Model calls run to completion | 11 | 0 |
| Gated skips (calls avoided) | 0 | 5 |
| Frames observed / captured | 11 | 183 |
| Frames dropped / skipped | 175 | 170 |
| Cost proxy (tokens) | 14960 | 8660 |

Per-task latency (s): sequential {"submit": 1.054, "save": 0.849, "settings": 0.57, "profile": 1.048} · concurrent {"submit": 0.441, "save": 0.226, "settings": 0.222, "profile": 0.439}
<!-- BENCHMARK:END -->

> **These headline numbers are simulated, by construction.** They
> depend on assumptions chosen here — mock model latency 450 ms with
> the action token complete at 220 ms, simulated grounding, and a
> hand-built scenario — not on measurements of a real model or
> desktop. Read them as "the loop structure removes these specific
> waits under these assumptions", not as a measured speedup. The
> sensitivity sweep and ablations below show how the result moves
> when the assumptions and the baseline change.

### Ablations: stronger baselines + speculation on/off

The traditional sequential baseline has no early exit, no version
check and an extra confirmation call — a fair "traditional loop", but
a weak opponent. These variants attribute the gain: adding pre-click
revalidation to the sequential agent, then early exit, then the full
concurrent design with and without speculative inference on partial
transcripts (latency is measured from the first partial either way,
so the no-speculation row isolates that effect).

<!-- ABLATION:START -->
| Variant | Tasks | p50 (s) | p95 (s) | Stale executed | Caught before exec | Model calls |
|---|---|---|---|---|---|---|
| Sequential (traditional) | 4/4 | 0.844 | 1.057 | 3 | 0 | 11 |
| Sequential + pre-click revalidation | 4/4 | 0.72 | 1.051 | 0 | 4 | 11 |
| Sequential + revalidation + early exit | 4/4 | 0.386 | 0.6 | 0 | 3 | 11 |
| Concurrent, no speculation (final transcript only) | 4/4 | 0.349 | 0.59 | 0 | 2 | 7 |
| Concurrent (full design) | 4/4 | 0.226 | 0.441 | 0 | 2 | 7 |
<!-- ABLATION:END -->

Reading the attribution (this run): pre-click revalidation alone takes
the sequential agent to **zero stale actions** (p50 0.844 → 0.719 s,
same 11 model calls — revalidation is nearly free, it just re-loops
instead of clicking stale). Early exit is the next biggest sequential
win (→ 0.390 s). The concurrent design without speculation is
0.346 s, and speculation on partials accounts for roughly the last
0.12 s of p50 (→ 0.228 s) — real, but a minority of the total gap,
and it is only available because latency is measured from the first
partial. What concurrency itself buys beyond the stronger sequential
baseline is cancellation/gating (7 vs 11 model calls) and not
serialising voice/screen waits between loops.

### Sensitivity: model latency 300 ms – 1.5 s

Same scenario, action token at ~49% of model latency (220/450, as in
the headline), scenario duration extended at high latency so tasks
can complete. If the win only existed at 450 ms it would be an
artefact of that setting.

<!-- SENSITIVITY:START -->
| Model latency (s) | Action token at (s) | Seq p50 | Conc p50 | Seq p95 | Conc p95 | Seq stale | Conc stale |
|---|---|---|---|---|---|---|---|
| 0.3 | 0.147 | 0.545 | 0.148 | 0.753 | 0.149 | 3 | 0 |
| 0.45 | 0.22 | 0.839 | 0.228 | 1.055 | 0.44 | 3 | 0 |
| 0.7 | 0.342 | 1.253 | 0.351 | 1.272 | 0.684 | 2 | 0 |
| 1.0 | 0.489 | 1.553 | 0.497 | 1.553 | 0.978 | 4 | 0 |
| 1.5 | 0.733 | 3.054 | 0.741 | 3.054 | 1.466 | 4 | 0 |
<!-- SENSITIVITY:END -->

![Sensitivity chart](sensitivity.svg)

The concurrent p50 stays below the sequential p50 across the whole
300 ms–1.5 s range and the absolute gap *grows* with model latency
(the sequential agent pays full latency again after every stale
click; the concurrent agent pays only the action-token time to
re-ground). This is still simulated — it shows the design's advantage
is not tuned to the 450 ms setting, not that any real model behaves
exactly like the mock.

### Multi-seed aggregate

<!-- MULTISEED:START -->
Aggregate over 10 scenarios (5 named + 5 randomised seeds), both agents, time_scale=0.5:

| Metric | Sequential | Concurrent |
|---|---|---|
| Tasks completed | 35/35 | 35/35 |
| Latency mean (s) | 0.733 | 0.316 |
| Latency p50 (s) | 0.786 | 0.23 |
| Latency p95 (s) | 1.057 | 0.464 |
| Stale actions (total) | 20 | 0 |
| Stale caught before execution | 0 | 14 |
| Inferences cancelled | 0 | 20 |
| Model calls / run | 9 | 7.1 |
| Cost proxy / run | 12240 | 8752 |
<!-- MULTISEED:END -->

## Findings

<!-- FINDINGS:START -->
- **Latency:** p50 **0.845 s → 0.225 s** and p95
  **1.053 s → 0.441 s**. The sequential loop breaks the
  1-second budget exactly on the tasks where the UI moves during
  generation (Submit 1.053 s, Profile 1.052 s): it clicks stale
  coordinates, then needs a whole extra capture→model→execute cycle to
  correct itself. The concurrent agent catches the move, re-grounds,
  and still lands in ~0.441 s.
- **Correctness (demonstration, not discovery):** sequential executed
  **3 stale actions** (two clicks on moved targets, one click on
  *Cancel* after the user said *Save*); concurrent executed **0**.
  That gap is expected by construction — one agent revalidates and
  the other does not, and the ablation table shows a sequential agent
  *with* pre-click revalidation also executes zero stale actions.
  The interesting question is what revalidation costs in latency and
  model calls in each design, which is what the ablations measure.
  Catching staleness *before* execution is still the whole game — a
  wrong click is worse than a slow one.
- **Where the latency win comes from:** (1) speculative inference on
  partial transcripts, so work starts before the user finishes
  speaking; (2) executing on the action token at 220 ms instead of
  waiting out the full 450 ms response — note "model calls run to
  completion: 0" for concurrent, which is early exit working as
  designed, not failures; (3) no serialised waiting between loops.
- **Cost:** 11 → 7 model calls, cost proxy 14,960 → 8,660 tokens
  (~42% less), despite the concurrent agent observing the screen
  continuously. Keyframe + relevance gating avoided 5 calls
  (minor frame noise, the irrelevant banner, already-done states);
  without gating, continuous awareness would mean a call every frame.
- **Backpressure:** the concurrent agent observed 182 frames and
  dropped 169 in the mailbox — by design; only the latest frame
  is ever worth grounding on. (The sequential "skipped" figure is
  frames that elapsed while it was busy; it captured only 11.) Dropping
  is not data loss here, it is the mechanism that keeps perception
  current.
- **Multi-seed aggregate (10 scenarios, 35 tasks each):** concurrent
  latency mean 0.316 s / p50 0.229 s / p95 0.465 s vs sequential
  0.732 / 0.782 / 1.057 s; stale actions **0 vs 20** (again by construction: only one agent revalidates — see ablations); model calls
  7.1 vs 9.0 per run. The zero-stale result holds across rapid
  mind-changes, moving targets, noisy banners, simultaneous
  move+cancel races, and 5 randomised scenarios — not just the
  hand-built one.
- **Design detail that mattered:** invalidating on *any* frame-version
  bump would have thrown away valid actions (e.g. when the banner
  appeared). Invalidating only when the *target actually moved* or the
  *generation was superseded* kept both correctness and latency.
<!-- FINDINGS:END -->

## Real mode: continuous desktop agent (implemented, opt-in)

`python3 demo.py --real` wires the **same four concurrent loops** to the
real desktop — it is no longer one-shot (`scogo_agent/real_agent.py`,
`ContinuousRealAgent`). It runs until Ctrl-C or `--duration N`;
**dry-run is the default**, real clicks need `--execute`.

- **observe** — `RealScreenSource` (mss → Pillow ImageGrab → pyautogui,
  lazily imported) captures in a worker thread at `--fps` (default 10)
  into the capacity-1 latest-frame mailbox; meaningful diff wakes infer.
  Missing backend / no display fails fast with install instructions.
- **listen** — transcript stream from `--asr` (below) or typed/file
  lines (`--asr text --input-file commands.txt`, a line ending in
  `...` is a partial). New target bumps the generation and cancels
  in-flight inference, exactly as in simulation. Free-form labels work
  ("click the Save button", "open System Settings"), not just the five
  simulated targets.
- **infer** — gated model calls on the latest frame; the real
  OpenAI-compatible vision adapter (`OPENAI_API_KEY`/`OPENAI_MODEL`/
  `OPENAI_BASE_URL`, streaming, early action-token exit, cancellation)
  or the mock when no key is set. Model errors are logged and retried
  a bounded number of times per instruction, never crash the loops.
  Actions are bounds-checked before queueing.
- **execute** — `SafeExecutor` re-captures fresh immediately before
  clicking and checks, in order: **coordinate bounds**, generation,
  **semantic identity**, then (only as fallback) pixel-region hash.

### Speech recognition (`scogo_agent/asr.py`, `--asr`)

One partial-transcript streaming interface
(`TranscriptEvent{text, is_final, confidence, provider}`) behind:
`text` (stdin/file/queue, always works), `faster-whisper` (local,
chunked mic/file audio), `openai-whisper` (Whisper API, chunked),
`vosk` (offline, true streaming partials; `VOSK_MODEL_PATH`), and
`speechrecognition` (finals via background listener). Microphone
capture via sounddevice (preferred) or pyaudio, 16 kHz mono; or
`--audio-file file.wav` instead of a mic. Unavailable providers raise
clear install instructions; tests inject a fake mic + fake
transcribers/recognizers.

### Semantic re-grounding (`scogo_agent/elements.py`, `--element-provider`)

A pixel hash cannot prove the element at (x, y) is still *Save*. With
`--element-provider ocr|ui-tree|template|auto`, the executor builds an
**element map** from the fresh capture — OCR word boxes
(pytesseract/easyocr), the OS accessibility tree (pywinauto /
atomacos / pyatspi: real element identity), or OpenCV template
matching (`--template-dir` with `<label>.png`) — and requires the
target label to be found within `--max-distance` px (default 60) of
the grounded coordinates at usable confidence. Mismatch (label gone,
moved, low confidence) **aborts the click** and reports the found
coordinates for re-grounding. With no provider, the pixel-hash
fallback still runs but is reported as `semantic=pixel_hash` with
confidence 0.4 and an explicit limitation; `--require-semantic`
makes that fallback abort instead. The semantic map also populates
frame elements in real mode, so mock-model grounding works on a real
screenshot when a provider is configured.

### WebRTC streaming (`scogo_agent/webrtc_stream.py`, `--webrtc`)

The post's streaming suggestion, wired into the same loops: a remote
**screen track** feeds the capacity-1 latest-frame mailbox (30 FPS in,
stale frames dropped + counted, never queued) and a remote **audio
track** is downmixed/resampled to 16 kHz mono PCM for the existing ASR
providers (`make_webrtc_asr`, Vosk by default for true partials), so
voice intent/cancellation work unchanged. `WebRTCScreenSource` adapts
the track to the `ScreenSource` contract, so `ContinuousRealAgent`
observe + `SafeExecutor` fresh re-capture need no changes:
`demo.py --real --webrtc --webrtc-signaling file ... --asr vosk` runs
the receiver (dry-run default). Real peer connections use **aiortc**
(lazily imported, `pip install aiortc`); sender tracks stream real
capture (or a synthetic pattern) + mic. Signaling is abstracted —
`InMemorySignaling` (loopback pair), `FileSignaling` (JSON-lines
offer/answer files), `WebSocketSignaling` (optional `websockets`
relay) — because WebRTC deliberately leaves signaling to the app.
`demo.py --webrtc` runs two aiortc peers in one process; without
aiortc it prints the install hint and falls back to **fake tracks**
through the same conversion/backpressure/ASR path, clearly labelled
as not wire WebRTC.

### Prompt caching + persistent connections (`model_adapter.py`)

- **Persistent connections:** the real model holds one pooled
  keep-alive transport across calls (stdlib `http.client` pool, or a
  long-lived `httpx.Client` when installed /
  `SCOGO_HTTP_TRANSPORT=httpx`) instead of a fresh TCP+TLS handshake
  per inference. A connection is reused only after a fully-read
  response; early exit on the action token discards it (unread body),
  and a stale pooled connection is retried once on a fresh one.
  `model.connection_stats()` reports created/reused/discarded/retries.
- **Prompt caching:** system prompt + stable task context are a
  byte-stable prefix, always first; dynamic instruction/screenshot
  last. OpenAI mode (`SCOGO_PROMPT_CACHE=auto|openai|anthropic|off`)
  sends a stable `prompt_cache_key` (hash of model + stable prefix,
  optional `SCOGO_PROMPT_CACHE_RETENTION`) and
  `stream_options.include_usage`; Anthropic mode marks the stable
  blocks `cache_control: ephemeral` (optional
  `SCOGO_ANTHROPIC_CACHE_TTL=5m|1h`). Usage chunks are parsed for
  cached tokens (OpenAI `prompt_tokens_details.cached_tokens`,
  Anthropic `cache_read_input_tokens`/`cache_creation_input_tokens`)
  into `model.cache_stats()` (hits, cached/prompt tokens, hit rate).
  Caveat: usage arrives at the end of a stream, so early exit on the
  action token may not observe it — metrics count observed usage only.
- **Context delta:** an unchanged screenshot (same image hash) is not
  resent; a short "unchanged + element delta" note goes instead
  (`SCOGO_CONTEXT_DELTA=0` to always resend, e.g. for a purely
  stateless endpoint). Sent/omitted counts are in `cache_stats()`.

### Coordinate bounds (`validate_coordinates`)

The executor (and infer loop) reject non-numeric / NaN / infinite
coordinates, negatives, points at or beyond the captured
width×height, and points within `--margin` px of a screen edge —
a hallucinating model never reaches the mouse.

## Limitations (honest)

- **Benchmark uses the mock model.** Latency (450 ms, action at
  220 ms), grounding and token counts are simulated assumptions. The
  real vision adapter — including prompt-cache fields, usage parsing
  and the persistent-connection pool — is unit-tested with fake
  transports/connections but was **not exercised against a live API**
  here (no key), so real cache-hit rates and connection-reuse latency
  are unmeasured. The benchmark numbers are unaffected by these
  adapters (mock path unchanged).
- **Real desktop paths not live-verified in this environment.** It is
  headless with no microphone, no API key and no aiortc/httpx:
  `--real` correctly fails fast on capture (exit 2), `--webrtc`
  prints the aiortc install hint and runs labelled fake tracks, and
  ASR/OCR/UI-tree/template/WebRTC code is unit-tested with fake
  mic/transcriber/recognizer/OCR modules, fake tracks and synthetic
  element maps — **not** against a real desktop, real mic, live
  Whisper/Vosk models, or a real WebRTC peer (NAT/ICE, codec
  negotiation and jitter are untested here). Verify on a desktop
  session with the optional deps installed; expect platform quirks
  (Wayland capture restrictions, macOS Accessibility permission,
  tesseract binary).
- **ASR partials vary by provider.** Vosk streams true partials;
  Whisper providers transcribe growing chunks (partials are
  re-transcriptions, latency depends on chunk size/model); the
  SpeechRecognition library yields finals only.
- **Semantic maps are only as good as their provider.** OCR misses
  icon-only buttons and misreads; UI-tree coverage depends on the
  app's accessibility support; templates only find known elements.
  That is why mismatch aborts rather than guesses, and why the
  pixel-hash fallback is labelled low-confidence.
- **Intent parsing** is still a deterministic structured parser
  (negation/correction/ambiguity + free-form label extraction), not
  an LLM classifier — `parse_intent` is the drop-in seam.
- **Benchmark scale / cost proxy** as before: simulated timing, 4-task
  main scenario + 10-scenario aggregate, assumed token counts.

### Next steps beyond this prototype

- **Voice:** hosted streaming ASR (Deepgram etc.) behind the same
  `TranscriptEvent` interface; LLM intent classifier.
- **Model:** measure a real fast vision model's latency, grounding
  error and prompt-cache hit rate against this harness (adapters for
  caching/persistent connections/WebRTC are implemented; live numbers
  are not).
- **Executor:** platform input APIs beyond pyautogui; drag/scroll/type
  actions beyond click.

## Files

- `scogo_agent/types.py` — shared types, cancellation token, latest-frame mailbox
- `scogo_agent/simulation.py` — simulated world, mock model, scenario driver
- `scogo_agent/agents.py` — concurrent agent + sequential baselines (incl. revalidate/early-exit variants)
- `scogo_agent/metrics.py` — metrics, executor scoring, validation/gating, `summarise()`
- `scogo_agent/core.py` — backwards-compatible re-exports of the above
- `scogo_agent/real_agent.py` — continuous real-desktop agent (4 loops wired to real screen/model/ASR/executor)
- `scogo_agent/asr.py` — ASR providers (text/faster-whisper/OpenAI Whisper/Vosk/SpeechRecognition) + mic capture
- `scogo_agent/elements.py` — semantic element maps (OCR/UI-tree/template) + re-grounding check
- `scogo_agent/screen.py` — real screenshot capture (mss/Pillow/pyautogui), frame hash/diff
- `scogo_agent/model_adapter.py` — OpenAI-compatible streaming vision adapter; persistent-connection pool, prompt caching (OpenAI/Anthropic), usage/cache metrics, unchanged-screenshot delta
- `scogo_agent/webrtc_stream.py` — WebRTC (aiortc) screen track → mailbox, audio track → ASR, signaling (in-memory/file/websocket), fake tracks
- `scogo_agent/safe_executor.py` — bounds + fresh re-capture + semantic/pixel revalidation before click, dry-run default
- `scogo_agent/intent.py` — structured voice intent parser (negation/correction/ambiguity)
- `scogo_agent/scenarios.py` — varied + randomised scenarios
- `demo.py` — simulated demo; `--real` continuous mode; legacy one-shot flags
- `benchmark.py` — main + multi-seed harness; writes `results.json`, `chart.svg`, README tables
- `tests/` — 84 tests: queue, cancellation, invalidation, gating, intent, adapters (fake transport/mic/ASR/OCR), bounds, semantic re-grounding, continuous real-agent loop, simultaneous race, scenarios, WebRTC fake tracks/signaling/backpressure, prompt-cache fields/metrics, persistent-connection reuse
- `requirements-optional.txt` — optional real-mode dependencies (capture, OCR/UI-tree, ASR/mic, aiortc/websockets, httpx)
- `results.json`, `chart.svg` — latest benchmark output
