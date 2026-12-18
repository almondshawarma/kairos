"""How a stretch of speech is paced: words per minute, pauses, fillers, and the longest run.

Written by Claude on 2026-12-18 so `kairos stats` works now; Aman rewrites it himself later
(Todoist: Projects > Kairos). A pause uses the silence cutter's rule (`cut.busy`): no word there,
and quiet. So an "um", or a word Whisper missed, is never counted as a pause.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass

import numpy as np

from kairos.cut import busy
from kairos.sound import STEP, Span, is_filler, spans
from kairos.types import Word

SHORTEST_PAUSE = 0.25  # seconds of nothing that count as a pause (shorter is between sounds)
LONG_PAUSE = 1.0  # a pause this long is a deliberate stop, not a breath


@dataclass(frozen=True)
class Stats:
    start: float  # seconds: the first word's start, or the span's
    end: float  # the last word's end, or the span's
    words: int  # not counting fillers Whisper wrote down
    words_per_minute: float
    pauses: list[Span]  # every stretch of nothing at least SHORTEST_PAUSE long
    long_pauses: int  # how many of those are at least LONG_PAUSE
    median_pause: float | None
    longest_pause: Span | None
    fillers: list[Span]
    fillers_per_minute: float
    longest_run: Span  # the longest stretch of speech with no pause in it
    longest_run_words: int


def parse_span(text: str) -> Span:
    """'1:30-2:00', '90-120' or '1:02:03-1:02:30' -> seconds."""
    m = re.fullmatch(r"\s*([\d:.]+)\s*-\s*([\d:.]+)\s*", text)
    if not m:
        raise ValueError(f"a span looks like 1:30-2:00 or 90-120, not {text!r}")

    def seconds(t: str) -> float:
        total = 0.0
        for part in t.split(":"):
            total = total * 60 + float(part)
        return total

    start, end = seconds(m[1]), seconds(m[2])
    if end <= start:
        raise ValueError(f"the span {text!r} ends before it starts")
    return start, end


def measure(
    words: list[Word],
    loud: np.ndarray,
    fillers: list[Span],
    span: Span | None = None,
    shortest_pause: float = SHORTEST_PAUSE,
    long_pause: float = LONG_PAUSE,
) -> Stats:
    """The pacing of `words` (all of them, or those starting inside `span`).

    `loud` is `sound.is_sound` for the whole file and `fillers` is `sound.fillers`. The clock runs
    from the first word to the last (or over the whole span, if one is given), so silence before
    the first word and after the last doesn't count against the pace.
    """
    inside = [w for w in words if span is None or span[0] <= w.start < span[1]]
    if not inside:
        raise LookupError("no words there")
    start = span[0] if span else inside[0].start
    end = span[1] if span else inside[-1].end
    minutes = (end - start) / 60
    spoken = [w for w in inside if not is_filler(w)]

    there = busy(words, loud)[round(start / STEP) : round(end / STEP)]
    gaps = [(a + start, b + start) for a, b in spans(~there)]
    first, last = inside[0].start, inside[-1].end  # leading and trailing quiet isn't a pause
    pauses = [
        (round(a, 2), round(b, 2))
        for a, b in gaps
        if b - a >= shortest_pause and a >= first - 1e-6 and b <= last + 1e-6
    ]
    lengths = [b - a for a, b in pauses]

    runs = [(a + start, b + start) for a, b in spans(there, join=shortest_pause - 1e-6)]
    run = max(runs, key=lambda r: r[1] - r[0], default=(start, start))
    run_words = sum(1 for w in spoken if run[0] - 1e-6 <= w.start < run[1])
    found = [f for f in fillers if start <= f[0] < end]

    return Stats(
        start=round(start, 2),
        end=round(end, 2),
        words=len(spoken),
        words_per_minute=round(len(spoken) / minutes, 1) if minutes else 0.0,
        pauses=pauses,
        long_pauses=sum(1 for x in lengths if x >= long_pause),
        median_pause=round(statistics.median(lengths), 2) if lengths else None,
        longest_pause=max(pauses, key=lambda p: p[1] - p[0]) if pauses else None,
        fillers=found,
        fillers_per_minute=round(len(found) / minutes, 1) if minutes else 0.0,
        longest_run=(round(run[0], 2), round(run[1], 2)),
        longest_run_words=run_words,
    )
