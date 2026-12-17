import numpy as np
import pytest

from kairos.search import Hit, find, find_in, key, moment
from kairos.store import add_frames, add_media, add_words, connect
from kairos.types import Media, Word


def said(text: str) -> list[Word]:
    return [Word(w, i, i + 0.5, 0.9) for i, w in enumerate(text.split())]


@pytest.fixture
def db(tmp_path):
    conn = connect(tmp_path / "test.db")
    yield conn
    conn.close()


def test_a_phrase_is_found_across_words_whatever_the_punctuation():
    words = said("about Gauss's law. Then GAUSS\u2019S LAW, again")
    assert find_in(words, "gauss's law") == [(1, 3), (4, 6)]


def test_whole_words_only():
    words = said("a hummingbird under an umbrella said um")
    assert find_in(words, "um") == [(6, 7)]


def test_a_repeat_is_found_each_time():
    assert find_in(said("gets very very soft"), "very") == [(1, 2), (2, 3)]


def test_hyphens_do_not_matter():
    assert find_in(said("a real-time estimate"), "real time estimate") == [(1, 3)]
    assert find_in(said("in real time"), "real-time") == [(1, 3)]


def test_an_empty_phrase_finds_nothing():
    assert find_in(said("some words"), " ?! ") == []


def test_greek_and_accents_survive():
    assert key("λ₀,") == "λ0" and key("Poincaré") == "poincaré"


def test_find_gives_times_context_and_stays_inside_a_file(db):
    for name, text in (("a", "one two three"), ("b", "three four")):
        media_id = add_media(db, Media(name * 64, f"C:/{name}.mp4", 9, 30))
        add_words(db, media_id, said(text))
    [hit] = find(db, "two three", around=1)
    assert (hit.path, hit.start, hit.end, hit.text) == ("C:/a.mp4", 1, 2.5, "one two three")
    assert find(db, "three three") == []  # the end of one file never joins the next


def test_a_link_opens_at_the_moment():
    assert Hit("C:/My Clips/a.mp4", 83.456, 84, "").link.endswith("/My%20Clips/a.mp4#t=83.46")
    youtube = Hit("C:/v/A talk [JJp_g5d-KEQ].mp4", 83.9, 84, "")
    assert youtube.link == "https://youtu.be/JJp_g5d-KEQ?t=83"


def test_moment_ranks_by_direction_and_spreads_out(db):
    media_id = add_media(db, Media("a" * 64, "C:/a.mp4", 60, 30))
    angle = np.radians([50, 10, 0, 80, 20])  # how far each frame points from the query
    vectors = np.stack([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)
    add_frames(db, media_id, [0.0, 2.0, 4.0, 20.0, 40.0], vectors)
    hits = moment(db, np.array([1, 0], np.float32), top=3)
    assert [h.start for h in hits] == [4.0, 40.0, 20.0]  # 0 and 2 s are the same shot as 4 s


def test_saving_frames_again_replaces_them(db):
    media_id = add_media(db, Media("a" * 64, "C:/a.mp4", 60, 30))
    add_frames(db, media_id, [0.0, 2.0], np.eye(2, dtype=np.float32))
    add_frames(db, media_id, [0.0], np.eye(1, 2, dtype=np.float32))
    assert len(moment(db, np.array([1, 0], np.float32))) == 1
