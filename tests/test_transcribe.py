"""The parts of the speech code that need no models."""

from kairos.transcribe import spell, to_words
from kairos.types import Word

LETTERS = {c: i for i, c in enumerate("-|ABCDEFGHIJKLMNOPQRSTUVWXYZ'")}


def test_a_word_without_times_fills_the_gap():
    raw = [("is", (1.0, 1.2), 0.9), ("8.85", None, None), ("times", (1.9, 2.2), 0.8)]
    assert to_words(raw, duration=3)[1] == Word("8.85", 1.2, 1.9, None)


def test_two_words_in_a_row_without_times():
    raw = [("is", (1.0, 1.2), 0.9), ("8", None, None), ("85", None, None)]
    assert to_words(raw, duration=2) == [
        Word("is", 1.0, 1.2, 0.9),
        Word("8", 1.2, 2, None),
        Word("85", 2, 2, None),
    ]


def test_spelling_keeps_track_of_which_word_each_letter_is_from():
    tokens, owner = spell(["8.85", "Gauss\u2019s", "λ", "law,"], LETTERS)
    letters = "".join("-|ABCDEFGHIJKLMNOPQRSTUVWXYZ'"[t] for t in tokens)
    assert letters == "GAUSS'S|LAW"
    assert owner == [1] * 7 + [None] + [3] * 3
