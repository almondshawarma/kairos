"""The shapes of data that move between the parts of Kairos.

The models produce these, the store saves them, and everything else reads them
back. Times are always seconds from the start of the file, as floats.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Media:
    """One audio or video file. Its identity is the hash, not where it sits on disk."""

    sha256: str
    path: str
    duration: float  # seconds
    fps: float | None  # None for audio with no picture


@dataclass(frozen=True)
class Word:
    """One spoken word and when it was said."""

    text: str  # as transcribed, e.g. "Gauss's"
    start: float  # seconds
    end: float  # seconds
    confidence: float | None  # 0 to 1; None when the aligner couldn't score it
    speaker: str | None = None
