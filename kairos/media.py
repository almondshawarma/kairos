"""Read facts and sound out of a media file with ffmpeg."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np

from kairos.types import Media

SAMPLE_RATE = 16_000  # what every speech model here expects


def run(*args: str) -> str:
    """Run a command and return what it printed. Raises with its message if it fails."""
    # No stdin: ffmpeg listens to it for keypresses, and would swallow the messages Claude sends
    # to the MCP server and then wait forever.
    result = subprocess.run(
        args, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8"
    )
    if result.returncode != 0:
        raise RuntimeError(f"{args[0]} failed: {result.stderr.strip()[-500:]}")
    return result.stdout


def sha256(path: Path) -> str:
    """Hash of the file's contents, read in pieces so a 20 GB video is fine."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def probe(path: Path) -> Media:
    """Hash, duration and average frame rate of a file."""
    out = run(
        "ffprobe", "-v", "error", "-of", "json",
        "-show_entries", "format=duration:stream=codec_type,avg_frame_rate"
        ":stream_disposition=attached_pic",
        str(path),
    )  # fmt: skip
    info = json.loads(out)
    fps = None
    for stream in info["streams"]:
        # Cover art in a music file is stored as a one-picture video stream. Skip it.
        is_cover = stream.get("disposition", {}).get("attached_pic") == 1
        if stream["codec_type"] == "video" and not is_cover:
            fps = float(Fraction(stream["avg_frame_rate"]))
            break
    return Media(sha256(path), str(path), float(info["format"]["duration"]), fps)


def has_sound(path: Path) -> bool:
    """Whether a file has an audio track at all. A rendered animation often doesn't."""
    shown = run(
        "ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
        "-of", "csv=p=0", str(path),
    )  # fmt: skip
    return bool(shown.strip())


def extract_audio(path: Path, wav: Path) -> None:
    """Write the sound as 16 kHz mono WAV, starting at the file's time zero.

    `aresample=async=1:first_pts=0` fills gaps with silence. Without it, a phone
    video whose sound starts late would give word times that are all slightly early.
    """
    run(
        "ffmpeg", "-v", "error", "-y", "-i", str(path),
        "-map", "0:a:0", "-ac", "1", "-af", f"aresample={SAMPLE_RATE}:async=1:first_pts=0",
        "-c:a", "pcm_s16le", str(wav),
    )  # fmt: skip


def sample_frames(path: Path, every: float, size: int, batch: int = 64) -> Iterator[np.ndarray]:
    """The picture showing at 0 s, `every` s, 2 x `every` s and so on, squeezed to a square.

    Comes in batches shaped (pictures, size, size, 3), so a long video never fills the memory.
    """
    command = [
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
        # round=up gives each tick the last picture that started at or before it
        "-vf", f"fps=1/{every}:start_time=0:round=up,scale={size}:{size}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]  # fmt: skip
    one = size * size * 3
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as ffmpeg:
        while chunk := ffmpeg.stdout.read(one * batch):
            yield np.frombuffer(chunk, np.uint8).reshape(-1, size, size, 3)
    if ffmpeg.returncode != 0:
        raise RuntimeError(f"ffmpeg could not read frames from {path}")


def clip(path: Path, start: float, end: float, out: Path) -> None:
    """Save one piece of a file as its own video, GIF or sound file, going by `out`'s ending.

    It re-encodes. Copying the stream would be instant, but could only start on a keyframe, which
    may be seconds away from the moment you asked for.
    """
    if not 0 <= start < end:
        raise ValueError(f"a clip needs 0 <= start < end, not {start} to {end}")
    if out.resolve() == path.resolve():
        raise ValueError("that would overwrite the original")
    how = {
        ".gif": ["-vf", "fps=15,scale=640:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse"],
        ".mp4": ["-map", "0:v:0?", "-map", "0:a:0?", "-c:v", "libx264", "-crf", "18",
                 "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart"],
    }.get(out.suffix.lower(), ["-map", "0:a:0"])  # fmt: skip
    run(
        "ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(path),
        "-t", f"{end - start:.3f}", *how, str(out),
    )  # fmt: skip
