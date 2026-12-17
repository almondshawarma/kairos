"""Put a file in the index: what it is, its words, and what its pictures show."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from kairos.media import has_sound, probe
from kairos.store import add_frames, add_media, add_words, get_frames, get_words


def database() -> Path:
    """Where the index lives. Outside OneDrive, which can corrupt a database while syncing it."""
    path = Path(os.environ.get("KAIROS_DB") or Path.home() / ".kairos" / "kairos.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def index_file(
    conn: sqlite3.Connection, path: Path, names: str = "", again: bool = False
) -> dict[str, int]:
    """Index one file and say how many words and frames it has.

    Work that's already saved is skipped, so running this on a whole folder twice is quick.
    `again` redoes it.
    """
    from kairos.see import see_frames  # these two load the models
    from kairos.transcribe import transcribe

    media = probe(path.resolve())
    media_id = add_media(conn, media)
    if has_sound(path) and (again or not get_words(conn, media_id)):
        add_words(conn, media_id, transcribe(path, names))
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
