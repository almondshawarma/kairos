"""Find where something was said, or where something was on screen."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kairos.store import all_media, get_frames, get_words
from kairos.types import Word


@dataclass(frozen=True)
class Hit:
    """One place in one file."""

    path: str
    start: float  # seconds
    end: float
    text: str  # the words around it, or "" for a picture
    score: float | None = None  # how well a picture matches; only useful for ranking

    @property
    def link(self) -> str:
        """A link that opens the file, or the YouTube video it came from, at this moment."""
        youtube = re.search(r"\[([\w-]{11})\]$", Path(self.path).stem)  # yt-dlp's naming
        if youtube:
            return f"https://youtu.be/{youtube[1]}?t={int(self.start)}"
        return f"{Path(self.path).absolute().as_uri()}#t={self.start:.2f}"


def key(text: str) -> str:
    """A word as it's compared: lower case, letters and digits only. `Gauss's,` -> `gausss`."""
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def find_in(words: list[Word], phrase: str) -> list[tuple[int, int]]:
    """Where a phrase is said: (first word, one past the last word) for each place.

    It compares whole words in a row, so "um" never matches "umbrella".
    """
    wanted = [k for k in map(key, re.split(r"[\s-]+", phrase)) if k]
    if not wanted:
        return []
    # A hyphenated word counts as its parts, so "real-time" and "real time" find each other.
    said = [(k, i) for i, w in enumerate(words) for k in map(key, w.text.split("-")) if k]
    keys = [k for k, _ in said]
    n = len(wanted)
    return [
        (said[i][1], said[i + n - 1][1] + 1)
        for i in range(len(keys) - n + 1)
        if keys[i : i + n] == wanted
    ]


def find(conn: sqlite3.Connection, phrase: str, around: int = 5) -> list[Hit]:
    """Every place a phrase was said, in every indexed file."""
    hits = []
    for media_id, media in all_media(conn):
        words = get_words(conn, media_id)
        for first, stop in find_in(words, phrase):
            context = " ".join(w.text for w in words[max(first - around, 0) : stop + around])
            hits.append(Hit(media.path, words[first].start, words[stop - 1].end, context))
    return hits


def moment(
    conn: sqlite3.Connection, query: np.ndarray, top: int = 5, apart: float = 6.0
) -> list[Hit]:
    """The sampled frames whose vectors point most nearly the same way as `query`.

    Results from one file are at least `apart` seconds from each other. Otherwise one long shot
    would fill the whole list.
    """
    found = []
    for media_id, media in all_media(conn):
        times, vectors = get_frames(conn, media_id)
        if times:
            found += [
                Hit(media.path, t, t, "", float(s))
                for t, s in zip(times, vectors @ query, strict=True)
            ]
    best: list[Hit] = []
    for hit in sorted(found, key=lambda h: -h.score):
        if len(best) == top:
            break
        if all(hit.path != b.path or abs(hit.start - b.start) >= apart for b in best):
            best.append(hit)
    return best
