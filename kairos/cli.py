"""The `kairos` command."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from kairos import captions, cut, search, sound, stats, timeline
from kairos.index import database, index_file, load_words, words_for
from kairos.media import clip
from kairos.store import all_media, connect


def clock(seconds: float) -> str:
    """83.456 -> 1:23.46"""
    hundredths = round(seconds * 100)
    minutes, rest = divmod(hundredths, 6000)
    return f"{minutes}:{rest / 100:05.2f}"


def do_index(conn, args) -> None:
    script = args.script.read_text(encoding="utf-8-sig") if args.script else ""
    if script and len(args.files) > 1:
        raise ValueError("a script goes with one recording, so index that one by itself")
    for path in args.files:
        print(f"{path.name}: working...", flush=True)
        done = index_file(conn, path, args.names, args.again, args.language, script)
        print(f"{path.name}: {done['words']} words, {done['frames']} frames")
        if script:
            report_doubtful(words_for(conn, path))


def report_doubtful(words: list, below: float = 0.3) -> None:
    """Script words that don't fit the sound, where something else may have been said.

    With 43 words of real scripts swapped for others, 0.3 caught 42. It also doubts 6% of right
    ones, mostly short ones like "and".
    """
    doubtful = [w for w in words if w.confidence is None or w.confidence < below]
    if doubtful:
        print(f"{len(doubtful)} of {len(words)} words may not be what was said:")
    for w in doubtful[:20]:
        print(f"{clock(w.start):>9}  {w.text}")


def do_list(conn, args) -> None:
    for _, media in all_media(conn):
        missing = "" if Path(media.path).exists() else "  (file not found; index it again)"
        print(f"{clock(media.duration):>9}  {media.path}{missing}")


def do_find(conn, args) -> None:
    hits = search.find(conn, args.phrase)
    for h in hits:
        print(f"{clock(h.start):>9} to {clock(h.end)}  {Path(h.path).name}\n{'':11}{h.text}")
        print(f"{'':11}{h.link}")
    print(f"{len(hits)} found")


def do_moment(conn, args) -> None:
    from kairos.see import see_text

    for h in search.moment(conn, see_text(args.description), args.top):
        print(f"{clock(h.start):>9}  {h.score:.3f}  {Path(h.path).name}\n{'':11}{h.link}")


def do_clip(conn, args) -> None:
    out = args.output or args.file.with_name(
        f"{args.file.stem} {args.start:.2f}-{args.end:.2f}.mp4"
    )
    clip(args.file, args.start, args.end, out)
    print(out)


def do_words(conn, args) -> None:
    if args.load:
        count = load_words(conn, args.file, args.load)
        print(f"{args.file.name} now uses the {count} words in {args.load.name}")
        return
    out = args.output or args.file.with_suffix(".words.json")
    words = words_for(conn, args.file)
    out.write_text(json.dumps([asdict(w) for w in words], indent=1), encoding="utf-8")
    print(f"{len(words)} words -> {out}")


def do_captions(conn, args) -> None:
    out = args.output or args.file.with_suffix(".srt")
    found = captions.captions(words_for(conn, args.file))
    out.write_text(captions.srt(found), encoding="utf-8")
    print(f"{len(found)} captions -> {out}")


def do_worker(conn, args) -> None:
    from kairos.worker import main as work

    work()


def do_fillers(conn, args) -> None:
    words = words_for(conn, args.file)
    audio = sound.read_audio(args.file)
    found = sound.fillers(audio, words, sound.is_sound(sound.loudness(audio)))
    for start, end in found:
        before = [w.text for w in words if w.start < start][-3:]
        after = [w.text for w in words if w.start >= start][:3]
        print(f"{clock(start):>9}  {end - start:.2f} s  {' '.join([*before, '[um]', *after])}")
    minutes = len(audio) / 16_000 / 60
    print(f"{len(found)} probable fillers, {len(found) / minutes:.1f} per minute")


def do_stats(conn, args) -> None:
    words = words_for(conn, args.file)
    audio = sound.read_audio(args.file)
    loud = sound.is_sound(sound.loudness(audio))
    span = stats.parse_span(args.span) if args.span else None
    s = stats.measure(words, loud, sound.fillers(audio, words, loud), span)
    if args.json:
        print(json.dumps(asdict(s), indent=1))
        return
    length = s.end - s.start
    print(f"{clock(s.start)} to {clock(s.end)} ({length:.1f} s)")
    print(f"{s.words} words, {s.words_per_minute:.0f} per minute")
    if s.pauses:
        a, b = s.longest_pause
        print(
            f"{len(s.pauses)} pauses of {stats.SHORTEST_PAUSE} s or more "
            f"({s.long_pauses} of {stats.LONG_PAUSE:g} s or more): median {s.median_pause:.2f} s, "
            f"longest {b - a:.2f} s at {clock(a)}"
        )
    else:
        print("no pauses")
    print(f"{len(s.fillers)} probable fillers, {s.fillers_per_minute:.1f} per minute")
    a, b = s.longest_run
    print(f"longest run without a pause: {b - a:.1f} s, {s.longest_run_words} words, at {clock(a)}")


def do_cut(conn, args) -> None:
    words = words_for(conn, args.file)
    audio = sound.read_audio(args.file)
    loud = sound.is_sound(sound.loudness(audio))
    drop = sound.fillers(audio, words, loud) if args.fillers else []
    footage = timeline.look_at(args.file)
    if args.fillers:
        words = [w for w in words if not sound.is_filler(w)]
    kept = cut.keep(words, loud, args.pause, drop=drop)
    frames = cut.to_frames(kept, footage.fps, footage.frames)
    out = args.output or args.file.with_suffix(".fcpxml")
    out.write_text(timeline.fcpxml(footage, frames, args.file.stem), encoding="utf-8")
    before = footage.frames / footage.fps
    after = sum(b - a for a, b in frames) / footage.fps
    print(f"{clock(float(before))} -> {clock(float(after))} in {len(frames)} pieces\n{out}")
    if args.captions:
        found = captions.captions(captions.after_the_cut(words, frames, footage.fps))
        text = out.with_suffix(".srt")
        text.write_text(captions.srt(found), encoding="utf-8")
        print(f"{text}")
    if abs(footage.drift) > 0.04:
        print(
            f"Check the lip sync near the end: this video's frames aren't evenly spaced, and "
            f"sound and picture could be {abs(footage.drift):.2f} s apart by then."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="kairos", description="Find any word or picture in your recordings, and cut silence."
    )
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(name: str, run, help: str) -> argparse.ArgumentParser:
        p = commands.add_parser(name, help=help, description=help)
        p.set_defaults(run=run)
        return p

    p = command("index", do_index, "Listen to and look at files, and remember them.")
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--names", default="", help='words it would misspell, like "Kairos, Manim"')
    p.add_argument("--language", default="en", help="what's spoken, like fr or es (en)")
    p.add_argument("--script", type=Path, help="a text file of exactly what was said, if you know")
    p.add_argument("--again", action="store_true", help="redo files that are already indexed")
    command("list", do_list, "Show what's indexed.")
    p = command("find", do_find, "Find every place a phrase was said.")
    p.add_argument("phrase")
    p = command("moment", do_moment, "Find what was on screen from a description.")
    p.add_argument("description")
    p.add_argument("--top", type=int, default=5)
    p = command("clip", do_clip, "Save a piece of a file (.mp4, .gif or .wav).")
    p.add_argument("file", type=Path)
    p.add_argument("start", type=float, help="seconds")
    p.add_argument("end", type=float, help="seconds")
    p.add_argument("-o", "--output", type=Path)
    p = command("fillers", do_fillers, 'Count the "um"s and "uh"s.')
    p.add_argument("file", type=Path)
    p = command("stats", do_stats, "How it's paced: words a minute, pauses, fillers, longest run.")
    p.add_argument("file", type=Path)
    p.add_argument("--span", help="only this stretch, like 1:30-2:00 or 90-120")
    p.add_argument("--json", action="store_true", help="print it as JSON")
    p = command("cut", do_cut, "Write a Resolve timeline with the silence taken out.")
    p.add_argument("file", type=Path)
    p.add_argument("-o", "--output", type=Path)
    p.add_argument("--pause", type=float, default=0.5, help="longest pause to leave (0.5 s)")
    p.add_argument("--fillers", action="store_true", help="cut probable fillers too")
    p.add_argument("--captions", action="store_true", help="write captions that fit the cut too")
    p = command("captions", do_captions, "Write captions (.srt) for the whole recording.")
    p.add_argument("file", type=Path)
    p.add_argument("-o", "--output", type=Path)
    p = command("words", do_words, "Save a file's timed words as JSON, for amanim and Calliope.")
    p.add_argument("file", type=Path)
    p.add_argument("-o", "--output", type=Path)
    p.add_argument("--load", type=Path, help="use these corrected words instead of writing any")
    command("worker", do_worker, "Answer another program's questions, one line of JSON each.")

    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # so a λ in a transcript can't crash the printing
    given = [getattr(args, name, None) for name in ("file", "script", "load")]
    for path in [*getattr(args, "files", []), *filter(None, given)]:
        if not path.is_file():
            parser.exit(1, f"No such file: {path}\n")
    conn = connect(database())
    try:
        args.run(conn, args)
    except (LookupError, ValueError, RuntimeError) as problem:
        parser.exit(1, f"{problem}\n")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
