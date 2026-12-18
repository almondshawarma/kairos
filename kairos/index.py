"""Put a file in the index: what it is, its words, and what its pictures show."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from kairos.media import has_sound, probe
from kairos.store import add_frames, add_media, add_words, get_frames, get_words
from kairos.types import Word


def database() -> Path:
    """Where the index lives. Outside OneDrive, which can corrupt a database while syncing it."""
    path = Path(os.environ.get("KAIROS_DB") or Path.home() / ".kairos" / "kairos.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def index_file(
    conn: sqlite3.Connection,
    path: Path,
    names: str = "",
    again: bool = False,
    language: str = "en",
    script: str = "",
) -> dict[str, int]:
    """Index one file and say how many words and frames it has.

    Work that's already saved is skipped, so running this on a whole folder twice is quick.
    `again` redoes it. A `script` (the exact words said) always replaces the words.
    """
    from kairos.see import see_frames  # these two load the models
    from kairos.transcribe import transcribe

    media = probe(path.resolve())
    media_id = add_media(conn, media)
    if has_sound(path) and (again or script or not get_words(conn, media_id)):
        add_words(conn, media_id, transcribe(path, names, language, script))
    if media.fps and (again or not get_frames(conn, media_id)[0]):
        add_frames(conn, media_id, *see_frames(path))
    return {
        "words": len(get_words(conn, media_id)),
        "frames": len(get_frames(conn, media_id)[0]),
    }


def words_for(conn: sqlite3.Connection, path: Path):
    """An indexed file's words. Raises if it isn't indexed yet."""
    from kairos.media import sha256

    row = conn.execute("SELECT id FROM media WHERE sha256 = ?", (sha256(path),)).fetchone()
    words = get_words(conn, row[0]) if row else []
    if not words:
        raise LookupError(f'{path.name} isn\'t indexed yet. Run: kairos index "{path}"')
    return words


def load_words(conn: sqlite3.Connection, path: Path, words_file: Path) -> int:
    """Use corrected words in place of a file's own, and say how many there are.

    The file is what `kairos words` writes, after something (like Calliope) has fixed its times.
    It's checked first, because a cut made from bad times could lose a word.
    """
    media = probe(path.resolve())
    words: list[Word] = []
    for row in json.loads(words_file.read_text(encoding="utf-8")):
        w = Word(
            str(row["text"]), float(row["start"]), float(row["end"]),
            row.get("confidence"), row.get("speaker"),
        )  # fmt: skip
        if not (words[-1].start if words else 0) <= w.start <= w.end <= media.duration + 0.1:
            raise ValueError(
                f"{w.text!r} can't run from {w.start} to {w.end} s: that's out of order, or past "
                f"the end at {media.duration:.2f} s. Nothing was changed"
            )
        words.append(w)
    if not words:
        raise ValueError(f"{words_file.name} has no words in it. Nothing was changed")
    add_words(conn, add_media(conn, media), words)
    return len(words)
