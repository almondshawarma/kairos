import io
import json

import numpy as np

from kairos import sound, transcribe, worker
from kairos.types import Word


def talk(*lines):
    out = io.StringIO()
    worker.work([line + "\n" for line in lines], out, ears=None)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_it_answers_each_question_on_one_line(monkeypatch):
    asked = []

    def fake(path, names="", language="en", script="", ears=None):
        asked.append((path.name, language, script))
        return [Word("tu\u0301", 0.1, 0.5, 0.9)]

    monkeypatch.setattr(transcribe, "transcribe", fake)
    monkeypatch.setattr(sound, "read_audio", lambda path: np.zeros(16_000, np.float32))
    ask = json.dumps({"do": "time", "file": "a.wav", "text": "tu", "language": "fr"})
    [first, second] = talk(ask, ask)
    assert first == second
    assert first["words"][0]["text"] == "tu\u0301" and first["words"][0]["start"] == 0.1
    assert asked == [("a.wav", "fr", "tu")] * 2


def test_a_bad_question_gets_an_error_and_the_next_one_still_works(monkeypatch):
    monkeypatch.setattr(transcribe, "which", lambda *_: {"tu": -1.0})
    replies = talk(
        "not json", '{"do": "dance", "file": "a.wav"}', '{"do": "which"}',
        '{"do": "which", "file": "a.wav", "choices": ["tu"], "language": "fr"}',
    )  # fmt: skip
    assert ["error" in r for r in replies] == [True, True, True, False]
    assert replies[3] == {"scores": {"tu": -1.0}}
