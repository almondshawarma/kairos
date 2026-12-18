# Setup

You need [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/) on your PATH.

## The `kairos` command

PyTorch takes several GB, so this environment lives outside the repo (which may be synced by
OneDrive). In a new terminal, in this folder:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$HOME\.venvs\kairos-models"
uv sync --extra models
& "$HOME\.venvs\kairos-models\Scripts\kairos.exe" --help
```

To type just `kairos`, add that `Scripts` folder to your PATH, or put a `kairos.cmd` that runs it
somewhere already on your PATH. The first `kairos index` downloads the models. It uses an NVIDIA GPU
if there is one, and the CPU (slowly) if not.

## Using it

```powershell
kairos index talk.mp4                   # listen to it and look at it, once
kairos find "Gauss's law"               # every place it was said
kairos moment "a ring with an arrow"    # what was on screen
kairos clip talk.mp4 47.0 49.5          # save that piece
kairos cut talk.mp4                     # talk.fcpxml: a timeline without the silence
kairos cut talk.mp4 --captions          # and captions that fit the cut
kairos captions talk.mp4                # talk.srt: captions for the whole recording
kairos fillers talk.mp4                 # count the "um"s
```

In DaVinci Resolve: File > Import > Timeline, and pick the `.fcpxml`.

`kairos index --names "Kairos, Manim"` helps with spelling, but in testing it also made Whisper skip
a word, so use it only when a name matters. The index is one file, `.kairos\kairos.db` in your home
folder. Set `KAIROS_DB` to keep it somewhere else.

**If you read from a script,** give it to Kairos: `kairos index take.mp4 --script script.txt`. It then
only has to time the words, so names and symbols are spelled your way in captions and searches. It
lists any word that doesn't fit the sound, in case you said something else. The script has to be
what you really said, without headings.

**Other languages:** `kairos index film.mp4 --language fr`. English and French have their own
aligner, and the first French recording downloads it (1.2 GB). In any other language the word times
are rougher, so check them before cutting anything. [How Kairos works](docs/02-how-it-works.md) says
by how much.

**Fixing word times:** `kairos words talk.mp4` writes them to a file. After fixing them, with
[Calliope](https://github.com/almondshawarma/calliope) or by hand, put them back with
`kairos words talk.mp4 --load fixed.words.json`. Searches, cuts and captions all use them from then
on. `kairos index --again` listens afresh and replaces them, so keep the fixed file.

## Letting Claude search it

`kairos-mcp.exe`, in the same `Scripts` folder, is an MCP server with three tools: `find`, `moment`
and `clip`. For Claude Code:

```powershell
claude mcp add --scope user kairos -- "$HOME\.venvs\kairos-models\Scripts\kairos-mcp.exe"
```

## Working on the code

```powershell
uv sync
uv run pytest
```

This needs no GPU and downloads no models.
