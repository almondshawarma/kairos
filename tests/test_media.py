"""The ffmpeg code, checked on files made on the spot. Needs ffmpeg, but no GPU and no models."""

import subprocess
import sys
import wave

import pytest

from kairos.media import clip, extract_audio, has_sound, probe, sample_frames


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


@pytest.fixture
def late_sound(tmp_path):
    """A 2 s, 30 fps video whose sound (a steady tone) only starts 0.5 s in."""
    path = tmp_path / "clip.mkv"
    ffmpeg(
        "-f", "lavfi", "-i", "testsrc=size=64x64:rate=30:duration=2",
        "-itsoffset", "0.5", "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
        "-c:v", "mpeg4", "-c:a", "pcm_s16le", path,
    )  # fmt: skip
    return path


def test_probe(late_sound):
    media = probe(late_sound)
    assert media.fps == 30
    assert media.duration == pytest.approx(2, abs=0.05)
    assert len(media.sha256) == 64


def test_probe_sound_only(tmp_path):
    path = tmp_path / "tone.wav"
    ffmpeg("-f", "lavfi", "-i", "sine=duration=1", path)
    assert probe(path).fps is None


def test_audio_keeps_the_video_clock(late_sound, tmp_path):
    wav = tmp_path / "out.wav"
    extract_audio(late_sound, wav)
    with wave.open(str(wav)) as f:
        assert (f.getframerate(), f.getnchannels()) == (16_000, 1)
        samples = memoryview(f.readframes(f.getnframes())).cast("h")
    first_sound = next(i for i, s in enumerate(samples) if abs(s) > 500) / 16_000
    assert first_sound == pytest.approx(0.5, abs=0.01)


@pytest.fixture
def greys(tmp_path):
    """Seven silent seconds at 29.97 fps, stepping brighter 0.1 s before each whole second."""
    path = tmp_path / "greys.mp4"
    picture = (
        "color=black:size=64x64:rate=30000/1001:duration=7,geq=lum='30*floor(T+0.1)':cb=128:cr=128"
    )
    ffmpeg("-f", "lavfi", "-i", picture, "-c:v", "libx264", "-color_range", "pc", path)
    return path


def grey_levels(path, every):
    batches = sample_frames(path, every, size=8, batch=2)
    return [round(float(picture.mean()) / 30) for batch in batches for picture in batch]


def test_frames_are_sampled_at_the_times_they_claim(greys):
    assert grey_levels(greys, 2)[:4] == [0, 2, 4, 6]


def test_a_clip_starts_and_ends_where_asked(greys, tmp_path):
    out = tmp_path / "out.mp4"
    clip(greys, 3.0, 5.0, out)
    assert probe(out).duration == pytest.approx(2, abs=0.05)
    assert grey_levels(out, 1)[:2] == [3, 4]


def test_a_clip_never_overwrites_the_original(greys):
    with pytest.raises(ValueError, match="overwrite"):
        clip(greys, 0, 1, greys)


def test_a_silent_video_is_noticed(greys, late_sound):
    assert has_sound(late_sound) and not has_sound(greys)


def test_commands_never_read_our_input():
    """An MCP server's input is how Claude talks to it. A command that reads it hangs the server."""
    code = "from kairos.media import run; import sys; run(sys.executable, '-c', 'input()')"
    done = subprocess.run(
        [sys.executable, "-c", code], input="a message\n", capture_output=True, text=True
    )
    assert "EOFError" in done.stderr
