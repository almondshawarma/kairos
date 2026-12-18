"""The parts of the speech code that need no models."""

from kairos.transcribe import invented, join_marks, letters_of, spell, to_words, whole_words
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


def test_pieces_of_a_word_are_joined():
    pieces = [(" C'", 0.0, 0.1, 0.9), ("est", 0.1, 0.3, 0.6), (" tout.", 0.4, 0.8, 0.8)]
    assert whole_words(pieces) == [Word("C'est", 0.0, 0.3, 0.6), Word("tout.", 0.4, 0.8, 0.8)]


def test_a_language_without_spaces_keeps_its_pieces():
    pieces = [("你", 0.0, 0.1, 0.9), ("好", 0.1, 0.3, 0.6)]
    assert [w.text for w in whole_words(pieces, spaced=False)] == ["你", "好"]


def test_french_punctuation_goes_with_its_word():
    said = ["Il", "dit", "«", "Venez", "vite", "!", "»", "—", "Où", "?"]
    words = join_marks([Word(t, 0, 0, None) for t in said])
    assert [w.text for w in words] == ["Il", "dit", "«Venez", "vite!»", "—Où?"]


def test_a_joined_mark_keeps_the_words_times_and_doubt():
    words = [Word("vite", 1.0, 1.3, 0.9), Word("!", 1.3, 1.5, 0.4), Word("Oui", 2.0, 2.2, 0.8)]
    assert join_marks(words) == [Word("vite!", 1.0, 1.5, 0.4), Word("Oui", 2.0, 2.2, 0.8)]


def test_a_mark_with_no_word_after_it_stays():
    words = [Word("Fin", 0, 0, None), Word("«", 0, 0, None)]
    assert [w.text for w in join_marks(words)] == ["Fin «"]
    assert [w.text for w in join_marks([Word("?", 0, 0, None)])] == ["?"]


def test_a_hugging_face_aligners_letters_read_like_torchaudios():
    letters = letters_of({"<pad>": 0, "|": 1, "é": 2, "e": 3, "'": 4, "<unk>": 5})
    assert letters == {"|": 1, "É": 2, "E": 3, "'": 4}
    assert spell(["Été", "l'eau"], letters)[0] == [2, 2, 1, 4, 3]  # t, l, a, u aren't in it


def test_made_up_text_has_no_sound_under_it():
    assert invented(" Thank you.", 0.55, 0.11)
    assert invented(" for.", 0.55, 0.11)  # one stray word over a click
    assert invented(" Bye." * 18, 0.55, 1.2)
    assert not invented(" before you start.", 0.82, 0.69)  # real, though Whisper doubted it
    assert not invented(" They land on the curve.", 0.0, 0.4)  # quiet, and Whisper was sure
