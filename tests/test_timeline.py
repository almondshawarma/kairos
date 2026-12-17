import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import pytest

from kairos.media import run
from kairos.timeline import Footage, fcpxml, look_at, timecode_frames

NTSC = Fraction(30000, 1001)


def seconds(text: str) -> Fraction:
    return Fraction(text.removesuffix("s"))


def test_clips_sit_end_to_end_on_whole_frames():
    footage = Footage(Path("C:/My Clips/take 1.mov"), NTSC, 3000, 1920, 1080, first=100)
    root = ET.fromstring(fcpxml(footage, [(10, 40), (90, 100), (500, 501)], "take 1"))
    clips = [
        [seconds(c.get(k)) * NTSC for k in ("offset", "start", "duration")]
        for c in root.iter("asset-clip")
    ]
    start = 3600 * 30  # 01:00:00:00 counted in frames
    assert clips == [[start, 110, 30], [start + 30, 190, 10], [start + 40, 600, 1]]
    sequence = root.find(".//sequence")
    assert seconds(sequence.get("tcStart")) * NTSC == start
    assert seconds(sequence.get("duration")) * NTSC == 41
    assert seconds(root.find(".//asset").get("start")) * NTSC == 100
    assert root.find(".//media-rep").get("src") == "file:///C:/My%20Clips/take%201.mov"


def test_nothing_to_keep_is_an_error():
    with pytest.raises(ValueError):
        fcpxml(Footage(Path("a.mov"), Fraction(30), 10, 100, 100), [], "a")


@pytest.mark.parametrize(
    ("code", "fps", "frames"),
    [
        ("00:00:01:05", Fraction(30), 35),
        ("01:00:00:00", NTSC, 108000),
        ("00:01:00;02", NTSC, 1800),  # the first code after a minute: 00 and 01 were skipped
        ("00:10:00;00", NTSC, 17982),
        ("00:01:00;04", Fraction(60000, 1001), 3600),
    ],
)
def test_timecode(code, fps, frames):
    assert timecode_frames(code, fps) == frames


def test_facts_come_from_the_file(tmp_path):
    video = tmp_path / "v.mov"
    run(
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x48:r=30000/1001:d=2",
        "-f", "lavfi", "-i", "sine=d=2", "-timecode", "00:00:10:00", str(video),
    )  # fmt: skip
    footage = look_at(video)
    assert (footage.fps, footage.frames, footage.width, footage.height) == (NTSC, 60, 64, 48)
    assert (footage.first, footage.channels) == (300, 1)
    assert abs(footage.drift) < 0.04


def test_sound_alone_is_refused(tmp_path):
    wav = tmp_path / "a.wav"
    run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", str(wav))
    with pytest.raises(ValueError, match="no picture"):
        look_at(wav)
