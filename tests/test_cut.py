"""The silence cutter and filler counter, on made-up sound where the right answer is known."""

from fractions import Fraction

import numpy as np
import pytest

from kairos.cut import keep, to_frames
from kairos.sound import (
    extend_ends,
    fillers,
    is_filler,
    is_sound,
    loudness,
    spans,
    start_at_sound,
)
from kairos.types import Word

RATE = 16_000


def room(seconds: float, level: float = 0.001) -> np.ndarray:
    return np.random.default_rng(0).normal(0, level, round(seconds * RATE)).astype(np.float32)


def add(audio, start, end, kind="voice", level=0.1):
    """Put a sound in: a 110 Hz buzz with harmonics, like a voice, or a breath (plain noise)."""
    t = np.arange(round(start * RATE), round(end * RATE))
    if kind == "voice":
        audio[t] += level * sum(np.sin(2 * np.pi * 110 * k * t / RATE) / k for k in range(1, 8))
    else:
        audio[t] += np.random.default_rng(1).normal(0, level, len(t))


def hear(audio):
    return is_sound(loudness(audio))


def covered(kept, start, end):
    return any(a <= start + 1e-6 and end <= b + 1e-6 for a, b in kept)


def test_a_long_pause_is_cut_and_the_words_stay_whole():
    audio = room(10)
    add(audio, 1, 2)
    add(audio, 5, 6)
    kept = keep([Word("one", 1, 2, 0.9), Word("two", 5, 6, 0.9)], hear(audio))
    assert kept == [pytest.approx((0.85, 2.15), abs=0.02), pytest.approx((4.85, 6.15), abs=0.02)]


def test_a_short_pause_is_left_alone():
    audio = room(6)
    add(audio, 1, 2)
    add(audio, 2.4, 3)
    assert len(keep([], hear(audio))) == 1


def test_a_word_too_quiet_to_hear_is_kept():
    audio = room(10)
    add(audio, 1, 2)
    kept = keep([Word("loud", 1, 2, 0.9), Word("soft", 6, 6.4, 0.2)], hear(audio))
    assert covered(kept, 6, 6.4)


def test_speech_the_transcript_missed_is_kept():
    audio = room(10)
    add(audio, 1, 2)
    add(audio, 5, 5.6)
    assert covered(keep([Word("one", 1, 2, 0.9)], hear(audio)), 5.02, 5.58)


def test_a_noisy_room_still_counts_as_quiet():
    audio = room(60)
    audio[30 * RATE :] += room(30, level=0.01)  # a fan comes on
    add(audio, 5, 6)
    add(audio, 50, 51)
    kept = keep([], hear(audio))
    assert not covered(kept, 44, 45) and covered(kept, 50.02, 50.98)


def test_dropping_a_filler_never_takes_a_word_with_it():
    audio = room(10)
    add(audio, 2, 4)
    kept = keep([Word("so", 3.5, 4, 0.9)], hear(audio), drop=[(2, 3.7)])
    assert covered(kept, 3.5, 4) and not covered(kept, 2.2, 2.8)


def test_frames_round_outwards_and_never_overlap():
    fps = Fraction(30000, 1001)
    frames = to_frames([(0.5, 1.01), (1.02, 2.0), (5.0, 99.0)], fps, frames=200)
    assert frames == [(14, 60), (149, 200)]
    for start, stop in frames:
        assert start < stop


def test_an_um_is_counted_and_a_breath_or_click_is_not():
    audio = room(12)
    add(audio, 1, 2)
    add(audio, 3, 3.4)  # um
    add(audio, 5, 5.4, kind="breath")
    add(audio, 7, 7.05)  # a click
    add(audio, 9, 10)
    words = [Word("one", 1, 2, 0.9), Word("umbrella", 9, 10, 0.9)]
    [(start, end)] = fillers(audio, words, hear(audio))
    assert (start, end) == pytest.approx((3, 3.4), abs=0.03)


def test_an_um_whisper_wrote_down_counts_once_too():
    audio = room(6)
    add(audio, 1, 1.4)
    add(audio, 3, 3.4)
    words = [Word("Um,", 1, 1.4, 0.9), Word("umbrella", 3, 3.4, 0.9)]
    assert fillers(audio, words, hear(audio)) == [(1, 1.4)]


@pytest.mark.parametrize("text", ["um", "Uh,", "uhm", "er", "erm", "hmm."])
def test_filler_words(text):
    assert is_filler(Word(text, 0, 1, 0.9))


@pytest.mark.parametrize("text", ["umbrella", "hummingbird", "her", "a", "me", "", "I'm"])
def test_not_filler_words(text):
    assert not is_filler(Word(text, 0, 1, 0.9))


def test_word_ends_follow_the_sound_but_stop_at_the_next_word():
    audio = room(6)
    add(audio, 1, 1.5)
    add(audio, 3, 4)
    words = [Word("a", 1, 1.3, 0.9), Word("b", 3, 3.4, 0.9), Word("c", 3.5, 3.6, 0.9)]
    ends = [w.end for w in extend_ends(words, hear(audio))]
    assert ends == pytest.approx([1.5, 3.5, 3.9], abs=0.02)


def test_a_word_that_starts_in_a_pause_moves_to_its_sound():
    audio = room(6)
    add(audio, 1, 2)
    add(audio, 3, 4)
    words = [Word("a", 1, 2, 0.9), Word("b", 2, 4, 0.9), Word("soft", 4.5, 5, 0.9)]
    starts = [w.start for w in start_at_sound(words, hear(audio))]
    assert starts == pytest.approx([1.05, 3.05, 4.55], abs=0.02)


def test_spans_join_when_close():
    mask = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1], bool)
    assert spans(mask) == [pytest.approx(s) for s in [(0.01, 0.03), (0.04, 0.05), (0.08, 0.09)]]
    assert spans(mask, join=0.015) == [pytest.approx(s) for s in [(0.01, 0.05), (0.08, 0.09)]]
