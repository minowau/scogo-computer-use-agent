#!/usr/bin/env python3
"""Demo + continuous real-desktop mode.

    python3 demo.py                  # simulated scenario, ~4 s, stdlib
    python3 demo.py --real           # CONTINUOUS real desktop agent:
                                     # observe/listen/infer/execute loops
                                     # until Ctrl-C (dry-run default)
    python3 demo.py --real --duration 60 --execute
    python3 demo.py --real --asr vosk --element-provider auto
    python3 demo.py --real --asr text --input-file commands.txt
    python3 demo.py --real-screen --real-model --instruction "click Save"
                                     # legacy one-shot
    python3 demo.py --webrtc         # WebRTC loopback: two aiortc peers,
                                     # screen track -> mailbox, audio -> ASR
                                     # (fake tracks if aiortc missing)
    python3 demo.py --webrtc --webrtc-fake   # force fake tracks
    python3 demo.py --real --webrtc --webrtc-signaling file \
        --webrtc-send-file answer.jsonl --webrtc-recv-file offer.jsonl \
        --asr vosk                   # receiver: remote screen+voice drive
                                     # the 4 loops (dry-run default)

Real mode needs a screenshot backend (mss/Pillow/pyautogui) and,
for a real model, OPENAI_API_KEY; without a key the mock model is
used (grounding then needs --element-provider to locate labels).
ASR providers: text (default, type commands, '...' = partial),
faster-whisper, openai-whisper, vosk, speechrecognition.
Element providers: none (pixel-hash fallback), ocr, ui-tree,
template, auto.  See README / requirements-optional.txt.
"""
import argparse
import asyncio
import json
import sys

from scogo_agent import (ConcurrentAgent, MockMultimodalModel, World,
                         demo_scenario, summarise)
from scogo_agent.asr import ASRUnavailable, TextInputASR, make_asr
from scogo_agent.core import CancellationToken, Frame, Instruction
from scogo_agent.elements import (ElementProviderUnavailable,
                                  make_element_provider)
from scogo_agent.intent import parse_intent
from scogo_agent.model_adapter import make_model
from scogo_agent.real_agent import ContinuousRealAgent
from scogo_agent.safe_executor import SafeExecutor
from scogo_agent.screen import ScreenCaptureUnavailable, make_screen_source
from scogo_agent.webrtc_stream import (
    WebRTCPeer, WebRTCUnavailable, make_sender_tracks, make_signaling,
    run_fake_webrtc_demo, run_webrtc_loopback)


async def simulated_demo() -> None:
    scenario = demo_scenario()
    world = World()
    agent = ConcurrentAgent(world, MockMultimodalModel(), verbose=True)
    print("Scogo prototype demo — observe/listen/infer/execute concurrently")
    print("Scenario: 'click Submit' (UI shifts while model generates),")
    print("then 'click Cancel' -> 'actually click Save' mid-task.\n")
    await agent.run(scenario)
    print("\nSummary:")
    print(json.dumps(summarise(agent, scenario), indent=2))


def _build_real_parts(args):
    """(screen_source, model, element_provider) or raise with message."""
    source = make_screen_source(real=True)
    # Probe once so headless/no-display fails fast with a clear message
    # instead of spinning in the observe loop.
    cap = source.capture()
    print(f"Screen: {source.name} {cap.width}x{cap.height}")
    model = make_model(real=True)
    print(f"Model: {type(model).__name__}"
          + (" (no OPENAI_API_KEY; mock grounding needs "
             "--element-provider)" if isinstance(model, MockMultimodalModel)
             else f" (prompt cache: {model.prompt_cache_mode}, "
                  f"persistent connections, context delta: "
                  f"{model.context_delta})"))
    provider = make_element_provider(args.element_provider,
                                     template_dir=args.template_dir)
    print(f"Element provider: {args.element_provider}"
          + ("" if provider else " (pixel-hash fallback, low confidence)"))
    return source, model, provider


async def real_continuous(args) -> int:
    try:
        source, model, provider = _build_real_parts(args)
    except (ScreenCaptureUnavailable, ElementProviderUnavailable) as exc:
        print(exc)
        return 2
    try:
        if args.instruction and args.asr == "text" and not args.input_file:
            transcripts = TextInputASR(lines=[args.instruction])
        else:
            transcripts = make_asr(args.asr, audio_path=args.audio_file,
                                   input_path=args.input_file)
    except ASRUnavailable as exc:
        print(exc)
        return 2
    agent = ContinuousRealAgent(
        source, model, transcripts, fps=args.fps,
        element_provider=provider)
    agent.executor.execute = args.execute
    agent.executor.margin = args.margin
    agent.executor.max_semantic_distance = args.max_distance
    agent.executor.require_semantic = args.require_semantic
    if args.execute and agent.executor.mouse.name == "recording":
        from scogo_agent.safe_executor import PyAutoGuiMouse
        agent.executor.mouse = PyAutoGuiMouse()
    print(f"ASR: {transcripts.name} · execute: {args.execute} "
          f"(dry-run default) · fps: {args.fps} · "
          + (f"duration: {args.duration}s" if args.duration
             else "Ctrl-C to stop"))
    if args.asr == "text" and not args.input_file and not args.instruction:
        print("Type commands, one per line (end with '...' for a partial).")
    try:
        stats = await agent.run(duration=args.duration)
    except KeyboardInterrupt:
        stats = agent.stats
        print("\nStopped.")
    print("Stats:", json.dumps(stats, indent=2))
    return 0


async def real_one_shot(args) -> int:
    intent = parse_intent(args.instruction or "click Save")
    if intent.target is None:
        print(f"Could not parse a target from {args.instruction!r} "
              f"({intent.reason}); try e.g. --instruction 'click Save'")
        return 2
    try:
        source, model, provider = _build_real_parts(args)
    except (ScreenCaptureUnavailable, ElementProviderUnavailable) as exc:
        print(exc)
        return 2
    cap = source.capture()
    frame = Frame(cap.version, cap.timestamp, dict(cap.elements),
                  cap.diff_score, cap.image_png, cap.width, cap.height,
                  cap.frame_hash, cap.source)
    instruction = Instruction(1, intent.target, args.instruction, 0.0, True)
    action = None
    async for chunk in model.stream(frame, instruction, CancellationToken()):
        if chunk["type"] == "action":
            action = chunk["action"]
            break
    if action is None:
        print("Model returned no action.")
        return 1
    print(f"Grounded action: click {action.target} @ ({action.x},{action.y}) "
          f"on frame v{action.frame_version}")
    executor = SafeExecutor(screen_source=source, execute=args.execute,
                            current_generation=lambda: 1, log=print,
                            element_provider=provider, margin=args.margin,
                            max_semantic_distance=args.max_distance,
                            require_semantic=args.require_semantic)
    result = executor.execute_action(action, grounded_frame=frame)
    print(f"Result: {result.status} reasons={result.reasons} "
          f"bounds_checked={result.bounds_checked} "
          f"semantic={result.semantic_method}/{result.semantic_status} "
          f"conf={result.semantic_confidence:.2f}")
    if result.semantic_limitation:
        print(f"Semantic limitation: {result.semantic_limitation}")
    return 0 if result.status in ("dry_run", "executed") else 1


async def webrtc_demo(args) -> int:
    """Standalone WebRTC check: loopback peers (aiortc) or fake
    tracks through the same mailbox/ASR path when aiortc is absent."""
    duration = args.duration or 3.0
    if args.webrtc_fake:
        stats = await run_fake_webrtc_demo()
        print("WebRTC fake-track demo:", json.dumps(stats, indent=2))
        return 0
    if args.webrtc_signaling == "loopback":
        try:
            stats = await run_webrtc_loopback(duration=duration)
        except WebRTCUnavailable as exc:
            print(exc)
            print("Falling back to fake tracks (conversion + "
                  "backpressure only, not wire WebRTC):")
            stats = await run_fake_webrtc_demo()
        print("WebRTC loopback:", json.dumps(stats, indent=2))
        return 0
    # file/websocket signaling: one peer, offerer sends screen+mic,
    # answerer receives into mailbox/audio mic.
    try:
        signaling = make_signaling(
            args.webrtc_signaling, send_path=args.webrtc_send_file,
            recv_path=args.webrtc_recv_file,
            url=args.webrtc_websocket_url)
        peer = WebRTCPeer(signaling)
    except WebRTCUnavailable as exc:
        print(exc)
        return 2
    if args.webrtc_role == "offerer":
        try:
            source = make_screen_source(real=True)
            source.capture()
        except ScreenCaptureUnavailable:
            source = None       # synthetic test-pattern track
            print("No desktop capture; sending synthetic video track.")
        video, audio = make_sender_tracks(screen_source=source,
                                          fps=args.fps)
        peer.add_sender_tracks(video, audio)
    print(f"WebRTC {args.webrtc_role} via {args.webrtc_signaling} "
          f"signaling; negotiating...")
    try:
        await peer.negotiate(args.webrtc_role)
        await asyncio.sleep(duration)
        print("Video:", json.dumps(peer.screen_source.frames.stats))
        print("Audio chunks:", peer.audio_mic.chunks_received)
    finally:
        await peer.close()
    return 0


async def real_webrtc(args) -> int:
    """--real --webrtc: remote screen track is the observe source and
    remote audio track feeds ASR; infer/execute loops unchanged."""
    if args.webrtc_signaling == "loopback":
        print("--real --webrtc needs file or websocket signaling "
              "(loopback is the standalone --webrtc demo).")
        return 2
    try:
        signaling = make_signaling(
            args.webrtc_signaling, send_path=args.webrtc_send_file,
            recv_path=args.webrtc_recv_file,
            url=args.webrtc_websocket_url)
        peer = WebRTCPeer(signaling)
        provider = make_element_provider(args.element_provider,
                                         template_dir=args.template_dir)
    except (WebRTCUnavailable, ElementProviderUnavailable) as exc:
        print(exc)
        return 2
    model = make_model(real=True)
    asr_name = args.asr if args.asr != "text" else "vosk"
    try:
        transcripts = make_asr(asr_name, mic=peer.audio_mic)
    except ASRUnavailable as exc:
        print(exc)
        await peer.close()
        return 2
    agent = ContinuousRealAgent(peer.screen_source, model, transcripts,
                                fps=args.fps, element_provider=provider)
    agent.executor.execute = args.execute
    agent.executor.margin = args.margin
    agent.executor.max_semantic_distance = args.max_distance
    agent.executor.require_semantic = args.require_semantic
    if args.execute and agent.executor.mouse.name == "recording":
        from scogo_agent.safe_executor import PyAutoGuiMouse
        agent.executor.mouse = PyAutoGuiMouse()
    print(f"WebRTC receiver via {args.webrtc_signaling}; ASR {asr_name}; "
          f"execute: {args.execute} (dry-run default). Negotiating...")
    try:
        await peer.negotiate("answerer")
        stats = await agent.run(duration=args.duration)
    except KeyboardInterrupt:
        stats = agent.stats
        print("\nStopped.")
    finally:
        await peer.close()
    print("Stats:", json.dumps(stats, indent=2))
    if hasattr(model, "cache_stats"):
        print("Prompt cache:", json.dumps(model.cache_stats()))
        print("Connections:", json.dumps(model.connection_stats()))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true",
                        help="continuous real-desktop agent (4 loops) "
                             "until Ctrl-C or --duration")
    parser.add_argument("--duration", type=float, default=None,
                        help="seconds to run --real mode (default: until "
                             "Ctrl-C / input EOF)")
    parser.add_argument("--fps", type=float, default=10.0,
                        help="observe-loop capture rate in --real mode")
    parser.add_argument("--asr", default="text",
                        choices=["text", "faster-whisper", "openai-whisper",
                                 "vosk", "speechrecognition"],
                        help="speech recognition provider (default text)")
    parser.add_argument("--input-file", default=None,
                        help="text commands file for --asr text ('-'=stdin)")
    parser.add_argument("--audio-file", default=None,
                        help="WAV file to transcribe instead of microphone")
    parser.add_argument("--element-provider", default="none",
                        choices=["none", "ocr", "ui-tree", "template", "auto"],
                        help="semantic re-grounding provider")
    parser.add_argument("--template-dir", default=None,
                        help="directory of <label>.png templates")
    parser.add_argument("--margin", type=int, default=0,
                        help="reject clicks within this many px of screen edge")
    parser.add_argument("--max-distance", type=float, default=60.0,
                        help="max px between grounded and semantic coords")
    parser.add_argument("--require-semantic", action="store_true",
                        help="abort if semantic identity cannot be verified "
                             "(no pixel-hash fallback)")
    parser.add_argument("--real-screen", action="store_true",
                        help="legacy one-shot: real screenshot capture")
    parser.add_argument("--real-model", action="store_true",
                        help="legacy one-shot: OpenAI-compatible vision API")
    parser.add_argument("--execute", action="store_true",
                        help="actually click the mouse (default: dry-run)")
    parser.add_argument("--instruction", default=None,
                        help="single instruction (one-shot, or seeded into "
                             "--real text mode)")
    parser.add_argument("--webrtc", action="store_true",
                        help="WebRTC streaming: standalone loopback demo, "
                             "or with --real, remote screen/audio tracks "
                             "drive the agent (needs aiortc)")
    parser.add_argument("--webrtc-fake", action="store_true",
                        help="force fake tracks (no aiortc; conversion + "
                             "backpressure only)")
    parser.add_argument("--webrtc-signaling", default="loopback",
                        choices=["loopback", "file", "websocket"],
                        help="SDP signaling channel (default loopback)")
    parser.add_argument("--webrtc-role", default="answerer",
                        choices=["offerer", "answerer"],
                        help="peer role for file/websocket signaling")
    parser.add_argument("--webrtc-send-file", default=None,
                        help="file signaling: JSON-lines file to write")
    parser.add_argument("--webrtc-recv-file", default=None,
                        help="file signaling: peer's JSON-lines file")
    parser.add_argument("--webrtc-websocket-url", default=None,
                        help="websocket signaling relay URL")
    args = parser.parse_args()
    try:
        if args.webrtc and args.real:
            return asyncio.run(real_webrtc(args))
        if args.webrtc:
            return asyncio.run(webrtc_demo(args))
        if args.real:
            return asyncio.run(real_continuous(args))
        if args.real_screen or args.real_model or args.execute:
            return asyncio.run(real_one_shot(args))
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    asyncio.run(simulated_demo())
    return 0


if __name__ == "__main__":
    sys.exit(main())
