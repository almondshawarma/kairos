"""Keep the speech models loaded and answer another program's questions.

Loading them takes about ten seconds, which is too long to wait after every sentence you say. So a
program such as Calliope starts `kairos worker` once and talks to it. One line of JSON goes in, and
one line comes back. It stops when the other program closes the pipe.

    {"do": "ready"}
    {"do": "time", "file": "a.wav", "text": "we choose to go", "language": "en"}
    {"do": "write", "file": "a.wav", "language": "en"}
    {"do": "which", "file": "a.wav", "choices": ["tu", "tout"], "language": "fr"}
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

from kairos import sound, transcribe


def answer(ask: dict, ears) -> dict:
    if ask["do"] == "ready":  # load everything now, so the first real question is quick
        return {"ready": bool(ears.whisper)}
    path, language = Path(ask["file"]), ask.get("language", "en")
    if ask["do"] == "which":
        return {"scores": transcribe.which(path, ask["choices"], language, ears)}
    if ask["do"] not in ("time", "write"):
        raise ValueError(f"I don't know how to {ask['do']!r}")
    script = ask["text"] if ask["do"] == "time" else ""
    words = transcribe.transcribe(path, language=language, script=script, ears=ears)
    audio = sound.read_audio(path)
    ums = sound.fillers(audio, words, sound.is_sound(sound.loudness(audio)))
    return {"words": [asdict(w) for w in words], "fillers": ums}


def work(lines: Iterable[str], out: TextIO, ears) -> None:
    for line in lines:
        try:
            reply = answer(json.loads(line), ears)
        except Exception as e:  # one bad question shouldn't stop the next one being answered
            reply = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps(reply), file=out, flush=True)


def main() -> None:
    # Some libraries print as they load. Only answers may go to the real output.
    out, sys.stdout = sys.stdout, sys.stderr
    sys.stdin.reconfigure(encoding="utf-8")
    work(sys.stdin, out, transcribe.Ears())
