"""Listen to the sound itself: how loud it is, where it's quiet, and where the fillers are.

Whisper leaves out almost every "um", and sometimes real words too. So a gap in the transcript
isn't proof of silence, and these functions check the audio instead of trusting the words.
"""

from __future__ import annotations

import re
import tempfile
import wave
from pathlib import Path

import numpy as np

from kairos.media import SAMPLE_RATE, extract_audio
from kairos.types import Word

FILLER = re.compile(r"(u+h*m*|e+r+m*|h+m+|m+)\W*", re.IGNORECASE)  # um, uhh, er, hmm
STEP = 0.01  # seconds per loudness reading
Span = tuple[float, float]


def read_audio(path: Path) -> np.ndarray:
    """A file's sound as 16 kHz mono samples between -1 and 1."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        extract_audio(path, wav)
        with wave.open(str(wav)) as w:
            samples = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return samples.astype(np.float32) / 32768


def loudness(audio: np.ndarray) -> np.ndarray:
    """Level in dB for every 10 ms."""
    size = round(STEP * SAMPLE_RATE)
    frames = audio[: len(audio) // size * size].reshape(-1, size)
    return 20 * np.log10(np.sqrt((frames**2).mean(axis=1)) + 1e-5)


def is_sound(level: np.ndarray, above: float = 10.0, window: float = 20.0) -> np.ndarray:
    """For every 10 ms, whether it's clearly louder than the room.

    "The room" is the quietest tenth of the surrounding 20 s, because a fan or a car can start
    partway through a recording.
    """
    loud = np.zeros(len(level), bool)
    half, block = round(window / 2 / STEP), round(1 / STEP)
    for i in range(0, len(level), block):
        room = np.percentile(level[max(i - half, 0) : i + block + half], 10)
        loud[i : i + block] = level[i : i + block] > room + above
    return loud


def spans(mask: np.ndarray, join: float = 0.0) -> list[Span]:
    """The stretches where `mask` is true, in seconds. Ones closer than `join` become one."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(int)))
    found: list[Span] = []
    for a, b in zip(edges[::2] * STEP, edges[1::2] * STEP, strict=True):
        if found and a - found[-1][1] <= join:
            found[-1] = (found[-1][0], float(b))
        else:
            found.append((float(a), float(b)))
    return found


def extend_ends(words: list[Word], loud: np.ndarray, most: float = 0.3) -> list[Word]:
    """Move each word's end to where its sound stops.

    The aligner marks the last letter it recognises, which can be well before a word has finished
    ringing out. Never passes the next word, and never moves more than `most` seconds.
    """
    out = []
    for i, w in enumerate(words):
        limit = min(w.end + most, words[i + 1].start if i + 1 < len(words) else len(loud) * STEP)
        k = round(w.end / STEP)
        while k < len(loud) and loud[k] and (k + 1) * STEP <= limit:
            k += 1
        out.append(Word(w.text, w.start, max(w.end, round(k * STEP, 3)), w.confidence, w.speaker))
    return out


def start_at_sound(words: list[Word], loud: np.ndarray, late: float = 0.05) -> list[Word]:
    """Move each word's start past the quiet before it. For times that came from Whisper itself.

    Whisper tends to start a word while the pause before it is still going. It also runs about
    50 ms early everywhere: that was the median against the English aligner on five recordings.
    """
    out = []
    for w in words:
        k, stop = round(w.start / STEP), round(w.end / STEP) - 5
        begin = next((i for i in range(k, stop) if loud[i : i + 3].all()), k)  # 3: not a click
        start = min(round(begin * STEP + late, 3), round(max(w.end - 0.02, w.start), 3))
        out.append(Word(w.text, start, w.end, w.confidence, w.speaker))
    return out


def voiced(audio: np.ndarray, start: float, end: float) -> float:
    """How much of a stretch is voiced, 0 to 1: vocal cords humming, not breath or a click.

    A voiced sound repeats itself 75 to 400 times a second. So slide a 40 ms piece along itself
    and see whether it lines up again after one such period (autocorrelation).
    """
    size = round(0.04 * SAMPLE_RATE)
    low, high = SAMPLE_RATE // 400, SAMPLE_RATE // 75
    hits = []
    for i in range(round(start * SAMPLE_RATE), round(end * SAMPLE_RATE) - size, size // 2):
        piece = audio[i : i + size] - audio[i : i + size].mean()
        spectrum = np.fft.rfft(piece, 2 * size)
        match = np.fft.irfft(np.abs(spectrum) ** 2)[:high]
        if match[0] > 0:
            # Later shifts overlap less, so scale them back up before comparing.
            match = match / match[0] * size / (size - np.arange(high))
            hits.append(match[low:].max() > 0.6)
    return float(np.mean(hits)) if hits else 0.0


def is_filler(word: Word) -> bool:
    """Whether Whisper wrote this word down as a filler. It usually leaves them out."""
    return FILLER.fullmatch(word.text) is not None


def fillers(
    audio: np.ndarray, words: list[Word], loud: np.ndarray, shortest: float = 0.25
) -> list[Span]:
    """Where an "um" or "uh" probably is.

    Either Whisper wrote one down, or there's a voiced sound of 0.25 to 1.2 s that no word covers.
    It can't tell "um" from a hum, or from a short word Whisper missed. It counts; it doesn't
    decide what to cut.
    """
    edges = [0.0, *(t for w in words for t in (w.start, w.end)), len(loud) * STEP]
    found = [(round(w.start, 2), round(w.end, 2)) for w in words if is_filler(w)]
    for gap_start, gap_end in zip(edges[::2], edges[1::2], strict=True):
        a, b = round(gap_start / STEP), round(gap_end / STEP)
        for s, e in spans(loud[a:b], join=0.06):
            s, e = s + a * STEP, e + a * STEP
            if shortest <= e - s <= 1.2 and voiced(audio, s, e) >= 0.5:
                found.append((round(s, 2), round(e, 2)))
    return sorted(found)
