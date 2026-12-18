"""Decide which parts of a recording to keep. The rule: never cut a word."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

import numpy as np

from kairos.sound import STEP, Span, spans
from kairos.types import Word


def busy(words: list[Word], loud: np.ndarray, drop: Sequence[Span] = ()) -> np.ndarray:
    """For every 10 ms, whether something is there: a word, or a sound that isn't a click.

    The rest is a pause. Both the silence cutter and `kairos stats` use this, so what one cuts is
    what the other counts.
    """
    there = np.zeros(len(loud), bool)
    for start, end in spans(loud, join=0.03):
        if end - start >= 0.05:  # shorter than that is a click, not speech
            there[round(start / STEP) : round(end / STEP)] = True
    for start, end in drop:
        there[round(start / STEP) : round(end / STEP)] = False
    for w in words:
        there[math.floor(w.start / STEP) : math.ceil(w.end / STEP)] = True
    return there


def keep(
    words: list[Word],
    loud: np.ndarray,
    longest_pause: float = 0.5,
    pad: float = 0.15,
    drop: Sequence[Span] = (),
) -> list[Span]:
    """The parts to keep, in seconds.

    Something is cut only when two separate checks agree: no word is there, and it's quiet. A word
    too soft to hear is safe because the transcript has it. A word Whisper missed is safe because
    it makes sound. `pad` seconds of quiet stay on both sides of every cut.

    `drop` holds stretches to cut even though they make sound (fillers, if asked for). Words still
    win over it.
    """
    kept: list[Span] = []
    total = len(loud) * STEP
    for start, end in spans(busy(words, loud, drop), join=longest_pause):
        start, end = max(start - pad, 0.0), min(end + pad, total)
        kept.append((start, end))
    return kept


def to_frames(kept: list[Span], fps: Fraction, frames: int) -> list[tuple[int, int]]:
    """The same parts in whole video frames: (first frame, one past the last).

    Rounds outwards, so a cut can only ever keep a little more, and joins parts that then touch.
    """
    out: list[tuple[int, int]] = []
    for start, end in kept:
        first, stop = math.floor(start * fps), min(math.ceil(end * fps), frames)
        if out and first <= out[-1][1]:
            out[-1] = (out[-1][0], stop)
        elif stop > first:
            out.append((first, stop))
    return out
