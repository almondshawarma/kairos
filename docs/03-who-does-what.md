# Who does what: Kairos and the tools around it

Five tools look at video and speech. Each owns one question, and borrows the others instead of growing its own
copy. Agreed 2026-12-18 (handoff "Video analysis stack", picked up in Claude Code).

| Tool | Owns | Borrows |
|---|---|---|
| **Kairos** (this repo) | The words and frames of any media: index, `find`, `moment`, `clip`, `cut`, captions, word stats, and shot measurements (`kairos/shots.py`: cuts, holds and moves, color, composition) | nothing |
| **mnemosyne's watcher** | The study layer on YouTube: chapters, contact sheets, `mnemosyne_video_study`, cards. It stays the cloud-facing side | Kairos for transcripts when captions fail or word timing is asked for, and `kairos.shots` for study mode |
| **Calliope** | How speech sounds: pace, pauses, pitch, loudness, and comparing two takes | Kairos's words through `kairos worker` (never imports it) |
| **Pulse** (Hyperion wing E) | How videos and channels perform over time | nothing |
| **Hyperion** | Memory and the graph (creators, teardowns), and investigations | Pulse rows and teardowns link to its creator entities |

## Decisions

- **2026-12-18, shot measurements live in Kairos.** mnemosyne's `services/watch/study.py` moved here unchanged
  as `kairos/shots.py` (same code; only docstrings and comments rewrapped to this repo's 100 columns). mnemosyne's
  watcher image installs Kairos from a pinned commit, without the `models` extra, so it stays numpy only.
  Why: Kairos needs cuts for the A/B-cam footage, and one copy can't drift. Its 18 tests came back with it as
  `tests/test_shots.py`: mnemosyne had lost them on 2026-12-12, when the study zone reused `tests/test_study.py`.
  What would reverse it: Kairos needing a heavy import at package level, which would bloat the sandboxed watcher.
- **Who writes what.** Kairos is Aman's Python learning project: he writes the schema, indexer, query and
  exporters, so `kairos stats` is his. At his request Claude wrote a working v0 on 2026-12-18 (`kairos/stats.py`), which he will rewrite himself with Claude tutoring. Claude writes glue (the YouTube fetch path around the indexer, the Helios
  job), tests, and Calliope's `delivery` (Calliope is Claude-written for now). The shot measurements were moved
  by Claude at his request; they were already written.
- **Open:** whether Calliope's delivery runs on the Obelisk (install the Praat CLI there) or stays on the laptop.

## Need and acceptance check

Approved by Aman on 2026-12-18 (drafted by Claude in chat, reviewed in Claude Code; his choice: "take my review
fixes").

**Need.** When I study a video, a creator or my own takes, I need what was said, shown and how it was delivered,
timed to the word and comparable across videos, from chat as well as the laptop, without keeping anyone's video,
because today chat gets captions and contact sheets only and the word-level tools are stranded on the laptop.

| | Check |
|---|---|
| A | From a claude.ai chat: `kairos_index_request("bLPJPKEBu58")`, then `kairos_find("attention log")` returns the moment near 15:4x, with a start within **200 ms** of the word heard by ear (the same bar as Kairos v1). No audio or video file for it remains on the Obelisk afterwards |
| A2 | When YouTube blocks the fetch (bot wall, 429, sign-in), the request fails with an error that names the cause, and leaves no partial media and no half-indexed words |
| B | The mnemosyne watcher produces a transcript for `JJp_g5d-KEQ` (captions failed) through Kairos |
| C | `kairos stats` on the scripted test recording matches the known pauses (8 planted) and fillers (10 planted) within the tolerances in Kairos's existing checks |
| D | `calliope delivery` names three of the four deliberate changes from Calliope check H (slower, flatter, added pause) and gives no notes on a copy that's only quieter or resampled (check I) |
| E | `pulse_report(profile="amansharmanuclear")` lists Odysseas's uploads, each with its views divided by **Odysseas's own median** (the outlier ratio), next to the same ratio for Aman's uploads |
| F | `hyperion_investigate(kind="person", "Odysseas @odysseas__")` returns a brief with at least 3 sources, including his own site or newsletter |
| G | Every repo's tests pass. Nothing reaches the cloud MCP before Aman reviews it |

Tier 1 for the repo work; tier 2 for the cloud MCP tools (a production system chat depends on). Deploying them is
Aman's step.
