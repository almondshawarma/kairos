"""Captions: nothing lost, nothing overlapping, and still in step after a cut."""

import itertools
import re
from fractions import Fraction

from kairos.captions import Caption, after_the_cut, captions, clock, srt, two_lines
from kairos.types import Word


def say(text: str, start: float = 0.0, each: float = 0.3) -> list[Word]:
    return [
        Word(w, round(start + i * each, 3), round(start + i * each + each * 0.9, 3), 0.9)
        for i, w in enumerate(text.split())
    ]


TALK = "Today I want to talk about Gauss's law. " + "It holds for any closed surface at all " * 6


def test_every_word_is_shown_once_and_in_order():
    shown = " ".join(c.text.replace("\n", " ") for c in captions(say(TALK)))
    assert shown.split() == TALK.split()


def test_captions_fit_on_screen_and_never_overlap():
    found = captions(say(TALK))
    for c in found:
        assert len(c.text.split("\n")) <= 2 and len(c.text.replace("\n", " ")) <= 84
        assert 0 < c.end - c.start <= 6
    for a, b in itertools.pairwise(found):
        assert a.end <= b.start


def test_a_sentence_or_a_pause_starts_a_new_caption():
    words = say("One idea. Another") + say("after a pause", start=5)
    assert [c.text for c in captions(words)] == ["One idea.", "Another", "after a pause"]


def test_a_short_caption_stays_up_only_if_theres_room():
    alone, crowded = say("Yes."), say("Yes. No.")
    assert captions(alone)[0].end == 1.0
    assert captions(crowded)[0].end == crowded[1].start


def test_two_lines_are_about_the_same_length():
    text = "the total flux through that surface depends only on the charge"
    assert two_lines(say(text)) == "the total flux through that\nsurface depends only on the charge"


def test_words_keep_their_place_in_a_cut():
    fps = Fraction(30000, 1001)
    words = [Word("a", 1.0, 1.5, 0.9), Word("um", 4.0, 4.4, 0.9), Word("b", 9.0, 9.5, 0.9)]
    kept = [(20, 60), (260, 300)]  # 0.67 to 2.00 s, and 8.68 to 10.01 s
    a, b = after_the_cut(words, kept, fps)
    assert (a.text, b.text) == ("a", "b")  # the um was cut, so it has no caption
    assert abs(a.start - (1.0 - 20 / fps)) < 0.001
    assert abs(b.start - (9.0 - 260 / fps + 40 / fps)) < 0.001
    assert abs((b.end - b.start) - 0.5) < 0.002


def test_the_file_is_what_an_editor_expects():
    text = srt([Caption(0, 1.5, "one"), Caption(3661.0005, 3662, "two\nlines")])
    assert text.split("\n\n")[0] == "1\n00:00:00,000 --> 00:00:01,500\none"
    assert re.search(r"^2\n01:01:01,00[01] --> 01:01:02,000\ntwo\nlines$", text, re.M)
    assert clock(83.456) == "00:01:23,456" and clock(59.9996) == "00:01:00,000"
