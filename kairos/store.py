"""Save words in a SQLite file and get them back.

Start with docs/01-schema.md. It covers all the SQL this file needs.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from kairos.types import Media, Word

SCHEMA = """
CREATE TABLE IF NOT EXISTS media (
    id       INTEGER PRIMARY KEY,   -- a short number for words to point at
    sha256   TEXT NOT NULL UNIQUE,  -- what the file is: same contents, same row
    path     TEXT NOT NULL,         -- where it was last seen; this can change
    duration REAL NOT NULL,         -- seconds
    fps      REAL                   -- empty for audio with no picture
);

CREATE TABLE IF NOT EXISTS words (
    id         INTEGER PRIMARY KEY,
    media_id   INTEGER NOT NULL REFERENCES media(id),
    text       TEXT NOT NULL,
    start_s    REAL NOT NULL,       -- seconds from the start of the file
    end_s      REAL NOT NULL,
    confidence REAL,                -- empty when the aligner couldn't time the word
    speaker    TEXT                 -- empty until something tells speakers apart
);
CREATE INDEX IF NOT EXISTS words_by_file ON words (media_id, start_s);

CREATE TABLE IF NOT EXISTS frames (
    media_id INTEGER NOT NULL REFERENCES media(id),
    time_s   REAL NOT NULL,
    vector   BLOB NOT NULL,         -- what the picture shows, as float16 numbers
    PRIMARY KEY (media_id, time_s)
);
"""


def connect(path: Path | str) -> sqlite3.Connection:
    """Open the database, creating the tables if they aren't there yet.

    Opening the same file twice must not fail or erase anything.
    """
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")  # SQLite ignores REFERENCES without this
    conn.executescript(SCHEMA)
    return conn


def add_media(conn: sqlite3.Connection, media: Media) -> int:
    """Save a file's facts and return its id.

    The same contents (same sha256) are one file, wherever it sits. If it's already saved,
    keep its id, and update the path in case the file moved.
    """
    with conn:
        row = conn.execute(
            "INSERT INTO media (sha256, path, duration, fps) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (sha256) DO UPDATE SET path = excluded.path "
            "RETURNING id",
            (media.sha256, media.path, media.duration, media.fps),
        ).fetchone()
    return row[0]


def add_words(conn: sqlite3.Connection, media_id: int, words: list[Word]) -> None:
    """Save a file's words, replacing any it already had.

    All or nothing: if anything goes wrong partway, the old words must still be there.
    """
    rows = [(media_id, w.text, w.start, w.end, w.confidence, w.speaker) for w in words]
    with conn:
        conn.execute("DELETE FROM words WHERE media_id = ?", (media_id,))
        conn.executemany(
            "INSERT INTO words (media_id, text, start_s, end_s, confidence, speaker) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )


def get_words(conn: sqlite3.Connection, media_id: int) -> list[Word]:
    """All of one file's words, in the order they were said."""
    rows = conn.execute(
        "SELECT text, start_s, end_s, confidence, speaker FROM words "
        "WHERE media_id = ? ORDER BY start_s, id",  # id settles ties: the order they were saved
        (media_id,),
    )
    return [Word(*row) for row in rows]


def all_media(conn: sqlite3.Connection) -> list[tuple[int, Media]]:
    """Every indexed file with its id, oldest first."""
    rows = conn.execute("SELECT id, sha256, path, duration, fps FROM media ORDER BY id")
    return [(row[0], Media(*row[1:])) for row in rows]


def add_frames(
    conn: sqlite3.Connection, media_id: int, times: list[float], vectors: np.ndarray
) -> None:
    """Save one vector per sampled frame, replacing any the file already had."""
    blobs = [v.astype(np.float16).tobytes() for v in vectors]
    with conn:
        conn.execute("DELETE FROM frames WHERE media_id = ?", (media_id,))
        conn.executemany(
            "INSERT INTO frames (media_id, time_s, vector) VALUES (?, ?, ?)",
            [(media_id, t, blob) for t, blob in zip(times, blobs, strict=True)],
        )


def get_frames(conn: sqlite3.Connection, media_id: int) -> tuple[list[float], np.ndarray]:
    """One file's frame times and their vectors, one row per frame."""
    rows = conn.execute(
        "SELECT time_s, vector FROM frames WHERE media_id = ? ORDER BY time_s", (media_id,)
    ).fetchall()
    if not rows:
        return [], np.empty((0, 0), np.float32)
    vectors = np.stack([np.frombuffer(blob, np.float16) for _, blob in rows])
    return [t for t, _ in rows], vectors.astype(np.float32)
