"""Structured voice-intent parsing (stdlib only).

This is deliberately more than keyword matching: it understands
negation ("not submit"), corrections ("no, click save not submit",
"actually save instead"), partial transcripts ("click subm"),
verb extraction, confidence, and ambiguity (two positively-mentioned
targets with no correction marker -> ask/clarify, don't guess).

It is still a deterministic parser over a known target vocabulary, not
an ASR/LLM intent classifier; ``parse_intent`` is the seam where such a
classifier can be dropped in, returning the same ``Intent`` shape.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

KNOWN_TARGETS = ("submit", "cancel", "save", "settings", "profile")
VERBS = ("click", "tap", "press", "open", "select", "choose", "hit", "go")
NEGATORS = {"not", "no", "never", "dont", "don't", "do", "stop", "avoid"}
CORRECTION_MARKERS = ("actually", "instead", "rather", "wait", "no,", "sorry",
                      "i meant", "change that", "scratch that")


@dataclass(frozen=True)
class Intent:
    target: str | None
    verb: str | None = None
    negated_targets: tuple = ()
    confidence: float = 0.0
    ambiguous: bool = False
    alternatives: tuple = ()
    is_correction: bool = False
    is_partial: bool = False
    reason: str = ""
    raw_text: str = ""


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def _mentions(tokens: list[str], targets) -> list[tuple[int, str, bool]]:
    """(token_index, target, negated) for each full target mention.

    A mention is negated when a negator appears within the two tokens
    before it ("not submit", "don't click submit", "no submit").
    """
    out = []
    for i, tok in enumerate(tokens):
        if tok in targets:
            window = tokens[max(0, i - 2):i]
            negated = any(w in NEGATORS for w in window) or (
                "do" in window and "not" in tokens[max(0, i - 3):i])
            # "click save not submit": 'not' directly precedes submit.
            # "no, click save": 'no' is a correction marker, not negation
            # of save, because a verb intervenes.
            if negated and i >= 2 and tokens[i - 1] in VERBS \
                    and tokens[i - 2] in ("no", "wait", "actually"):
                negated = False
            out.append((i, tok, negated))
    return out


def parse_intent(text: str, targets=KNOWN_TARGETS) -> Intent:
    tokens = _tokens(text)
    lowered = text.lower()
    verb = next((t for t in tokens if t in VERBS), None)
    is_correction = any(m in lowered for m in CORRECTION_MARKERS)
    mentions = _mentions(tokens, targets)
    positive = [m for m in mentions if not m[2]]
    negated = tuple(dict.fromkeys(m[1] for m in mentions if m[2]))

    if positive:
        distinct = list(dict.fromkeys(m[1] for m in positive))
        if len(distinct) == 1:
            conf = 0.95 if verb else 0.8
            if negated:
                conf = 0.97  # explicit contrast pins the intent down
            return Intent(distinct[0], verb, negated, conf,
                          is_correction=is_correction,
                          reason="single positive target"
                          + (" with negated alternative" if negated else ""),
                          raw_text=text)
        # Several positive targets: a correction marker means the last
        # one wins ("click cancel, actually save"); otherwise ambiguous.
        if is_correction:
            return Intent(positive[-1][1], verb, negated, 0.9,
                          alternatives=tuple(distinct[:-1]),
                          is_correction=True,
                          reason="correction: last positive target wins",
                          raw_text=text)
        return Intent(None, verb, negated, 0.4, ambiguous=True,
                      alternatives=tuple(distinct),
                      reason="multiple positive targets, no correction marker",
                      raw_text=text)

    if negated:
        # "not submit" alone tells us what NOT to do, not what to do.
        return Intent(None, verb, negated, 0.3, ambiguous=True,
                      reason="only negated target(s); intent unknown",
                      raw_text=text)

    # Partial transcript: trailing unambiguous prefix ("click subm",
    # "actually click sa"). Speculative inference can start on this.
    if tokens and len(tokens[-1]) >= 2 and tokens[-1] not in VERBS:
        candidates = [t for t in targets if t.startswith(tokens[-1])]
        if len(candidates) == 1:
            return Intent(candidates[0], verb, negated, 0.65,
                          is_correction=is_correction, is_partial=True,
                          reason="unambiguous partial prefix",
                          raw_text=text)
        if len(candidates) > 1:
            return Intent(None, verb, negated, 0.35, ambiguous=True,
                          alternatives=tuple(candidates), is_partial=True,
                          reason="partial prefix matches several targets",
                          raw_text=text)

    return Intent(None, verb, negated, 0.0, reason="no target found",
                  raw_text=text)


def parse_target(text: str, targets=KNOWN_TARGETS) -> str | None:
    """Back-compatible helper: target only when unambiguous."""
    intent = parse_intent(text, targets)
    return None if intent.ambiguous else intent.target
