"""Indexing with the models left out, and putting corrected words in."""

import json
from dataclasses import asdict

import pytest

from kairos import transcribe
from kairos.index import index_file, load_words, words_for
from kairos.media import run
from kairos.store import connect
from kairos.types import Word

WORDS = [Word("Cairo's", 0.2, 0.6, 0.9), Word("listens.", 0.7, 1.2, 0.8)]


@pytest.fixture
def db(tmp_path):
    conn = connect(tmp_path / "test.db")
    yield conn
    conn.close()


@pytest.fixture
def take(tmp_path):
    wav = tmp_path / "take.wav"
    run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=2", str(wav))
    return wav


@pytest.fixture
def heard(monkeypatch):
    """What the models were asked for, with a stand-in for what they'd say."""
    asked = []

    def fake(path, names="", language="en", script="", ears=None):
        asked.append((language, script))
        return [Word(w, i / 2, i / 2 + 0.4, 0.9) for i, w in enumerate(script.split())] or WORDS

    monkeypatch.setattr(transcribe, "transcribe", fake)
    return asked


def test_a_script_replaces_what_was_heard(db, take, heard):
    index_file(db, take)
    index_file(db, take)  # already done, so nothing is heard again
    index_file(db, take, script="Kairos listens.")
    assert heard == [("en", ""), ("en", "Kairos listens.")]
    assert [w.text for w in words_for(db, take)] == ["Kairos", "listens."]


def test_corrected_words_take_over(db, take, heard, tmp_path):
    index_file(db, take)
    fixed = [Word("Kairos", 0.25, 0.55, None), WORDS[1]]
    file = tmp_path / "fixed.words.json"
    file.write_text(json.dumps([asdict(w) for w in fixed]), encoding="utf-8")
    assert load_words(db, take, file) == 2
    assert words_for(db, take) == fixed


def test_corrections_can_come_before_indexing(db, take, tmp_path):
    file = tmp_path / "fixed.words.json"
    file.write_text('[{"text": "hi", "start": 0.1, "end": 0.3}]', encoding="utf-8")
    load_words(db, take, file)
    assert words_for(db, take) == [Word("hi", 0.1, 0.3, None)]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [("a", 0.5, 0.4)],  # backwards
        [("a", 0.5, 0.9), ("b", 0.1, 0.2)],  # out of order
        [("a", 0.5, 9.0)],  # past the end
        [("a", float("nan"), 0.9)],
    ],
)
def test_bad_corrections_change_nothing(db, take, heard, tmp_path, rows):
    index_file(db, take)
    file = tmp_path / "bad.words.json"
    file.write_text(json.dumps([dict(zip(("text", "start", "end"), r, strict=True)) for r in rows]))
    with pytest.raises(ValueError, match="Nothing was changed"):
        load_words(db, take, file)
    assert words_for(db, take) == WORDS
