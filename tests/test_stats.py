"""`kairos stats` on made-up words and sound where the right answer is known."""

import numpy as np
import pytest

from kairos.sound import STEP
from kairos.stats import measure, parse_span
from kairos.types import Word

# one two .......... three um four five ... six   (a 2 s pause, then a 0.3 s one)
WORDS = [
    Word("one", 1.0, 1.4, 0.9),
    Word("two", 1.5, 1.9, 0.9),
    Word("three", 3.9, 4.3, 0.9),
    Word("um", 4.5, 4.8, 0.9),
    Word("four", 5.0, 5.4, 0.9),
    Word("five", 5.45, 6.0, 0.9),
    Word("six", 6.3, 6.8, 0.9),
]
FILLERS = [(4.5, 4.8)]


def sound_of(words, seconds=10.0, extra=()):
    """Loud wherever a word is, plus any `extra` (start, end) stretches."""
    loud = np.zeros(round(seconds / STEP), bool)
    for a, b in [(w.start, w.end) for w in words] + list(extra):
        loud[round(a / STEP) : round(b / STEP)] = True
    return loud


def test_pace_pauses_and_fillers():
    s = measure(WORDS, sound_of(WORDS), FILLERS)
    assert (s.start, s.end) == (1.0, 6.8)
    assert s.words == 6  # the "um" Whisper wrote down isn't a word
    assert s.words_per_minute == pytest.approx(6 / 5.8 * 60, abs=0.1)
    assert s.pauses == [pytest.approx((1.9, 3.9), abs=0.02), pytest.approx((6.0, 6.3), abs=0.02)]
    assert s.long_pauses == 1
    assert s.median_pause == pytest.approx(1.15, abs=0.02)
    assert s.longest_pause == pytest.approx((1.9, 3.9), abs=0.02)
    assert s.fillers_per_minute == pytest.approx(1 / 5.8 * 60, abs=0.1)


def test_gaps_shorter_than_a_quarter_second_dont_break_a_run():
    s = measure(WORDS, sound_of(WORDS), FILLERS)
    assert s.longest_run == pytest.approx((3.9, 6.0), abs=0.02)  # through the um and two 0.2 s gaps
    assert s.longest_run_words == 3  # three, four, five


def test_a_sound_no_word_covers_is_not_a_pause():
    """Whisper can miss a word. The sound is still there, so the 2 s gap is two shorter pauses."""
    s = measure(WORDS, sound_of(WORDS, extra=[(2.8, 3.0)]), FILLERS)
    two = [pytest.approx((1.9, 2.8), abs=0.02), pytest.approx((3.0, 3.9), abs=0.02)]
    assert s.pauses[:2] == two
    assert s.long_pauses == 0


def test_quiet_before_the_first_word_and_after_the_last_isnt_a_pause():
    s = measure(WORDS, sound_of(WORDS), FILLERS, span=(3.5, 7.5))
    assert (s.start, s.end) == (3.5, 7.5)
    assert s.words == 4  # three, four, five, six
    assert s.words_per_minute == pytest.approx(4 / 4.0 * 60, abs=0.1)
    assert s.pauses == [pytest.approx((6.0, 6.3), abs=0.02)]


def test_no_words_in_the_span():
    with pytest.raises(LookupError):
        measure(WORDS, sound_of(WORDS), FILLERS, span=(8.0, 9.0))


@pytest.mark.parametrize(
    ("text", "span"),
    [("1:30-2:00", (90, 120)), ("90-120", (90, 120)), ("1:02:03-1:02:30.5", (3723, 3750.5))],
)
def test_parse_span(text, span):
    assert parse_span(text) == span


@pytest.mark.parametrize("text", ["2:00-1:30", "soon", "1:30"])
def test_parse_span_refuses(text):
    with pytest.raises(ValueError):
        parse_span(text)
