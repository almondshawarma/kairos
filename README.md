<!-- Mirrored from Aman's notes (Main Notes/Projects/Kairos/kairos README.md) — edit in Obsidian, changes here will be overwritten -->

# Kairos

Kairos finds the exact moment something was said in a recording, down to the word and the video frame.

## Motivation

When I edit a video or go back through a lecture, I usually remember what was said but not where. Captions get you within a passage, and some videos don't have them. Kairos listens to the recording itself and writes down when every word starts and ends, so a phrase can be searched, linked to, or cut.

## Try it

[setup.md](setup.md) installs it. Then:

```
kairos index talk.mp4
kairos find "Gauss's law"
kairos moment "a ring with an arrow"
kairos cut talk.mp4
```

The last one writes a timeline for DaVinci Resolve with the silence taken out. `kairos fillers talk.mp4` counts how often I say "um".

## How it works

One model writes down the words, and a second one lines them up with the sound to find when each was said. They go in one SQLite file, so searching is quick. A cut is only made where there's no word *and* it's quiet, because losing a word is worse than leaving a pause. [How Kairos works](docs/02-how-it-works.md) follows one word all the way through.

## What isn't working yet

- I've only tested it on one recording of me talking, so I don't know how it does with other voices or a noisy room.
- It mishears unusual names. It writes "Kairos" as "Cairo's".
- I haven't checked the timeline in Resolve yet.

## See also

[faster-whisper](https://github.com/SYSTRAN/faster-whisper) writes down the words, and [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) does the picture search.

**Code:** https://github.com/almondshawarma/kairos · **Notes:** project page
