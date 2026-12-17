"""Write an edit as a timeline file that DaVinci Resolve can import (FCPXML 1.9).

FCPXML counts time in fractions of a second that are whole frames, never decimals. At 29.97 frames
per second one frame is exactly 1001/30000 s, and rounding that would drift over a long edit.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from kairos.media import run


@dataclass(frozen=True)
class Footage:
    """What a timeline needs to know about a video file."""

    path: Path
    fps: Fraction  # the rate an editor will call it, like 30 or 30000/1001
    frames: int
    width: int
    height: int
    first: int = 0  # the file's own timecode at frame 0, counted in frames
    channels: int = 2
    drift: float = 0.0  # seconds the picture's clock ends up off from a steady frame rate


def look_at(path: Path) -> Footage:
    """Read those facts from a file."""
    out = run(
        "ffprobe", "-v", "error", "-of", "json", "-show_streams", "-show_format", str(path)
    )  # fmt: skip
    info = json.loads(out)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise ValueError(f"{path.name} has no picture, so there is no timeline to make")
    sound = next((s for s in info["streams"] if s["codec_type"] == "audio"), {})
    fps = Fraction(video["r_frame_rate"])
    length = float(video.get("duration") or info["format"]["duration"])
    frames = int(video.get("nb_frames") or round(length * fps))
    width, height = video["width"], video["height"]
    turned = next((d["rotation"] for d in video.get("side_data_list", []) if "rotation" in d), 0)
    if turned % 180:
        width, height = height, width
    codes = [s.get("tags", {}).get("timecode") for s in [video, *info["streams"]]]
    code = next((c for c in codes if c), None)
    return Footage(
        path, fps, frames, width, height,
        first=timecode_frames(code, fps) if code else 0,
        channels=sound.get("channels", 2),
        drift=length - float(frames / fps),
    )  # fmt: skip


def timecode_frames(code: str, fps: Fraction) -> int:
    """A timecode like 01:02:03;04 as a count of frames.

    A semicolon means drop-frame: at 29.97, the numbers 0 and 1 are skipped every minute except
    each tenth, so the code keeps up with the clock. No picture is dropped, only numbers.
    """
    h, m, s, f = map(int, re.split("[:;.]", code))
    rate = round(fps)
    count = ((h * 60 + m) * 60 + s) * rate + f
    if ";" in code:
        minutes = h * 60 + m
        count -= rate // 15 * (minutes - minutes // 10)
    return count


def fcpxml(footage: Footage, kept: list[tuple[int, int]], name: str) -> str:
    """The timeline: the kept parts of one file, end to end, starting at 01:00:00:00."""
    if not kept:
        raise ValueError("nothing to keep")

    def t(frames: int) -> str:
        seconds = frames / footage.fps
        return f"{seconds.numerator}/{seconds.denominator}s" if frames else "0s"

    root = ET.Element("fcpxml", version="1.9")
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources, "format", id="r1", frameDuration=t(1),
        width=str(footage.width), height=str(footage.height),
    )  # fmt: skip
    asset = ET.SubElement(
        resources, "asset", id="r2", name=footage.path.name, format="r1",
        start=t(footage.first), duration=t(footage.frames),
        hasVideo="1", videoSources="1", hasAudio="1", audioSources="1",
        audioChannels=str(footage.channels), audioRate="48000",
    )  # fmt: skip
    ET.SubElement(asset, "media-rep", kind="original-media", src=footage.path.resolve().as_uri())
    event = ET.SubElement(ET.SubElement(root, "library"), "event", name=name)
    sequence = ET.SubElement(
        ET.SubElement(event, "project", name=name), "sequence", format="r1", tcFormat="NDF",
        tcStart=t(3600 * round(footage.fps)), duration=t(sum(b - a for a, b in kept)),
        audioLayout="stereo", audioRate="48k",
    )  # fmt: skip
    spine = ET.SubElement(sequence, "spine")
    at = 3600 * round(footage.fps)
    for first, stop in kept:
        ET.SubElement(
            spine, "asset-clip", ref="r2", name=footage.path.stem, format="r1", tcFormat="NDF",
            offset=t(at), start=t(footage.first + first), duration=t(stop - first),
        )  # fmt: skip
        at += stop - first
    ET.indent(root)
    body = ET.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n{body}\n'
