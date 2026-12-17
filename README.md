<!-- Mirrored from Aman's notes (Main Notes/Projects/Kairos/kairos README.md) — edit in Obsidian, changes here will be overwritten -->

# Kairos

**Kairos finds the exact moment something was said in a recording, down to the word.**

When I edit a video or go back through a lecture, I usually remember what was said but not where. Captions get you close, and some videos don't have any. So Kairos listens to the recording and writes down when every word starts and ends. Then you can search for a phrase, jump to it, or cut out the silence around it.

![A sound wave with each word appearing under it as it's said. Then someone searches for "half of what's left", and those four words light up with their times.](docs/pictures/find.gif)

*This is me reading a script, with the times Kairos found for each word.*

## Try it

[Setup](setup.md) takes a few steps, since it downloads the models that do the listening (several GB). It's quickest with an NVIDIA graphics card, and slow without one. Then, with any recording you have:

```
kairos index talk.mp4
kairos find "Gauss's law"
```

There's more it can do once a recording is indexed:

| Command | What it does |
|---|---|
| `kairos moment "a ring with an arrow"` | Finds what was on screen |
| `kairos clip talk.mp4 47 49.5` | Saves that piece |
| `kairos cut talk.mp4` | Makes a timeline for DaVinci Resolve with the silence taken out |
| `kairos fillers talk.mp4` | Counts how many times I said "um" |
| `kairos words talk.mp4` | Saves the time of every word, for [amanim](https://github.com/almondshawarma/amanim) to fit an animation to |

It all runs on your own computer, so your recordings stay there.

## How it works

Say I'm looking for the word "hummingbird."

1. A speech model writes down what I said. It's good at words, but not at saying when they happened.
2. A second model listens for each letter, and lines the words up with the sound. "Hummingbird" lands at 47.08 seconds.
3. Every word goes into one small database, so searching doesn't have to listen again.

Cutting silence is more careful. Kairos only cuts where there's no word *and* it's quiet, because I'd much rather leave in a pause than lose a word. [How Kairos works](docs/02-how-it-works.md) follows that hummingbird the rest of the way.

## What isn't working yet

- I've only really tried it on my own voice, so I don't know how it does with an accent, two people talking, or a noisy room.
- It mishears unusual names. It writes "Kairos" as "Cairo's," so you can't find it by its own name.
- It misses some of my "um"s. In a minute of me just talking, it found 7, and I counted 11.
- I haven't opened a Kairos timeline in Resolve yet, only checked the file.

## Where to go next

| If you want to | Start with |
|---|---|
| Install it | [Setup](setup.md) |
| See how each step works, with the code open | [How Kairos works](docs/02-how-it-works.md) |
| Let Claude search your recordings | [Setup, at the end](setup.md#letting-claude-search-it) |
| Animate something to your voice | [amanim](https://github.com/almondshawarma/amanim) |

## Thanks

[faster-whisper](https://github.com/SYSTRAN/faster-whisper) writes down the words, [torchaudio](https://github.com/pytorch/audio) lines them up, and [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) finds the pictures. Claude wrote most of this first version, and I've been going back through it to learn how each part works.

## License

[MIT](LICENSE)
