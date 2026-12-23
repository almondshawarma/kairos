"""Let Claude search the index: three tools over MCP. Start it with `kairos-mcp`."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

# NumPy's OpenBLAS reserves about 32 MB per CPU thread when it loads: 600 MB for every idle server
# on a 20-thread laptop. One thread is plenty here. Set it before anything imports NumPy.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from mcp.server.fastmcp import FastMCP

from kairos import search
from kairos.index import database
from kairos.media import clip as save_clip
from kairos.store import all_media, connect

server = FastMCP("kairos")


def _show(hits: list[search.Hit]) -> list[dict]:
    return [{**asdict(h), "link": h.link} for h in hits]


@server.tool()
def find(phrase: str) -> list[dict]:
    """Every place a phrase was said in the indexed recordings, with start and end in seconds."""
    conn = connect(database())
    try:
        return _show(search.find(conn, phrase))
    finally:
        conn.close()


@server.tool()
def moment(description: str, top: int = 5) -> list[dict]:
    """The moments whose picture best matches a description, best first.

    It always returns something, even if nothing matches. `score` only ranks; it isn't a chance
    of being right.
    """
    from kairos.see import see_text  # slow the first time: it loads the model

    conn = connect(database())
    try:
        return _show(search.moment(conn, see_text(description), top))
    finally:
        conn.close()


@server.tool()
def clip(path: str, start: float, end: float, kind: str = "mp4") -> str:
    """Cut a piece out of an indexed file (seconds) and return where it was saved.

    `kind` is mp4, gif or wav. The original is never changed.
    """
    if kind not in ("mp4", "gif", "wav"):
        raise ValueError("kind must be mp4, gif or wav")
    if "://" in path:
        raise ValueError(f"{path} was indexed from the web and its file wasn't kept: open its link")
    conn = connect(database())
    try:
        known = {Path(m.path) for _, m in all_media(conn)}
    finally:
        conn.close()
    if Path(path) not in known:
        raise ValueError("that file isn't in the index")
    folder = database().parent / "clips"
    folder.mkdir(exist_ok=True)
    out = folder / f"{Path(path).stem} {start:.2f}-{end:.2f}.{kind}"
    save_clip(Path(path), start, end, out)
    return str(out)


def main() -> None:
    server.run()


if __name__ == "__main__":
    main()
