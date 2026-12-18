"""Turn timed words into captions (an .srt file), for a whole recording or for a cut of it."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from kairos.types import Word

LINE = 42  # characters in one line, as many as reads easily on a phone
LONGEST = 6.0  # seconds one caption may stay up
SHORTEST = 1.0  # and how long it should, if the next one leaves room
PAUSE = 0.7  # a gap this long starts a new caption


@dataclass(frozen=True)
class Caption:
    start: float  # seconds
    end: float
    text: str  # one or two lines


def captions(words: list[Word]) -> list[Caption]:
    """Group words into captions. A new one starts after a sentence, a pause, or two full lines."""
    groups: list[list[Word]] = []
    for w in words:
        group = groups[-1] if groups else []
        if (
            not group
            or w.start - group[-1].end > PAUSE
            or group[-1].text.rstrip("\"'\u201d\u2019)").endswith((".", "?", "!"))
            or len(" ".join(x.text for x in [*group, w])) > 2 * LINE
            or w.end - group[0].start > LONGEST
        ):
            groups.append([w])
        else:
            group.append(w)

    out = []
    for i, group in enumerate(groups):
        start, end = group[0].start, group[-1].end
        room = groups[i + 1][0].start if i + 1 < len(groups) else end + SHORTEST
        out.append(Caption(start, max(end, min(start + SHORTEST, room)), two_lines(group)))
    return out


def two_lines(words: list[Word]) -> str:
    """The words as one line, or as two of about the same length."""
    text = [w.text for w in words]
    whole = " ".join(text)
    if len(whole) <= LINE or len(text) == 1:
        return whole
    splits = [(" ".join(text[:i]), " ".join(text[i:])) for i in range(1, len(text))]
    return "\n".join(min(splits, key=lambda s: max(map(len, s))))


def after_the_cut(words: list[Word], kept: list[tuple[int, int]], fps: Fraction) -> list[Word]:
    """The words that are still there, at the times they have in the cut. `kept` is in frames."""
    out, at = [], 0
    for first, stop in kept:
        begin, end = float(first / fps), float(stop / fps)
        shift = float(at / fps) - begin
        out += [
            replace(w, start=round(w.start + shift, 3), end=round(min(w.end, end) + shift, 3))
            for w in words
            if begin <= w.start < end
        ]
        at += stop - first
    return out


def srt(found: list[Caption]) -> str:
    blocks = [
        f"{i}\n{clock(c.start)} --> {clock(c.end)}\n{c.text}\n" for i, c in enumerate(found, 1)
    ]
    return "\n".join(blocks)


def clock(seconds: float) -> str:
    """83.456 -> 00:01:23,456"""
    ms = round(seconds * 1000)
    return f"{ms // 3_600_000:02}:{ms // 60_000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
