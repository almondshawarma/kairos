"""What kairos/store.py has to do. These only call the functions, so column names are up to you."""

import dataclasses
import sqlite3

import pytest

from kairos.store import add_media, add_words, connect, get_words
from kairos.types import Media, Word

VIDEO = Media(sha256="a" * 64, path="C:/footage/take1.mov", duration=95.5, fps=29.97)
VOICE = Media(sha256="b" * 64, path="C:/footage/voice.wav", duration=12.0, fps=None)
WORDS = [
    Word("Gauss's", 1.234567, 1.61, 0.98),
    Word("law", 1.65, 1.9, None),
    Word("very,", 2.0, 2.2, 0.9, speaker="SPEAKER_00"),
    Word("very", 2.25, 2.5, 0.9, speaker="SPEAKER_00"),
]


@pytest.fixture
def db(tmp_path):
    conn = connect(tmp_path / "test.db")
    yield conn
    conn.close()


def test_words_come_back_exactly_as_saved(db):
    media_id = add_media(db, VIDEO)
    add_words(db, media_id, WORDS)
    assert get_words(db, media_id) == WORDS


def test_words_come_back_in_spoken_order(db):
    media_id = add_media(db, VIDEO)
    add_words(db, media_id, list(reversed(WORDS)))
    assert get_words(db, media_id) == WORDS


def test_two_words_may_start_at_the_same_time(db):
    media_id = add_media(db, VIDEO)
    words = [Word("uh", 1.0, 1.0, None), Word("eight", 1.0, 1.4, 0.8)]
    add_words(db, media_id, words)
    assert get_words(db, media_id) == words


def test_each_file_keeps_its_own_words(db):
    video, voice = add_media(db, VIDEO), add_media(db, VOICE)
    add_words(db, video, WORDS)
    add_words(db, voice, WORDS[:1])
    assert video != voice
    assert get_words(db, video) == WORDS
    assert get_words(db, voice) == WORDS[:1]


def test_a_moved_file_keeps_its_id_and_words(db):
    media_id = add_media(db, VIDEO)
    add_words(db, media_id, WORDS)
    moved = dataclasses.replace(VIDEO, path="D:/archive/take1.mov")
    assert add_media(db, moved) == media_id
    assert get_words(db, media_id) == WORDS
    everything = "\n".join(db.iterdump())  # the whole database, written out as SQL
    assert "D:/archive/take1.mov" in everything
    assert "C:/footage/take1.mov" not in everything


def test_saving_again_replaces_the_old_words(db):
    media_id = add_media(db, VIDEO)
    add_words(db, media_id, WORDS)
    add_words(db, media_id, WORDS[:2])
    assert get_words(db, media_id) == WORDS[:2]


def test_a_failed_save_leaves_the_old_words_alone(db):
    media_id = add_media(db, VIDEO)
    add_words(db, media_id, WORDS)
    with pytest.raises(Exception):  # noqa: B017  any error will do
        add_words(db, media_id, [WORDS[0], "not a Word"])
    assert get_words(db, media_id) == WORDS


def test_words_need_a_real_file(db):
    with pytest.raises(sqlite3.IntegrityError):
        add_words(db, 999, WORDS)


def test_everything_is_still_there_after_reopening(tmp_path):
    path = tmp_path / "test.db"
    conn = connect(path)
    media_id = add_media(conn, VIDEO)
    add_words(conn, media_id, WORDS)
    conn.close()

    conn = connect(path)
    assert get_words(conn, media_id) == WORDS
    assert add_media(conn, VIDEO) == media_id
    conn.close()


def test_add_media_is_saved_on_its_own(tmp_path):
    path = tmp_path / "test.db"
    conn = connect(path)
    media_id = add_media(conn, VIDEO)
    conn.close()

    conn = connect(path)
    assert VIDEO.sha256 in "\n".join(conn.iterdump())
    assert add_media(conn, VOICE) != media_id
    conn.close()
