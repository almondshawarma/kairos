"""Turn speech into timed words. Needs the models environment.

Two models run one after the other. Whisper writes down what was said, with rough times.
Then a wav2vec2 model, which scores speech sounds every 20 ms, lines that text up with the
audio ("forced alignment"). That second step is where the word times come from.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from kairos.sound import extend_ends, is_sound, loudness, read_audio
from kairos.types import Word

TICK = 320  # samples per aligner score: 20 ms
WINDOW = 1000 * TICK  # 20 s at a time, so a long file fits on the GPU
CONTEXT = 50 * TICK  # 1 s of overlap, so no window starts cold in the middle of a word


def transcribe(path: Path, names: str = "", model_name: str = "large-v2") -> list[Word]:
    """Every word in the file, in order, with start and end times in seconds.

    `names` are words Whisper wouldn't guess, like "Kairos, Manim".
    """
    audio = read_audio(path)
    text = write_down(audio, names, model_name)
    words = align(audio, text)
    return extend_ends(words, is_sound(loudness(audio)))


def write_down(audio: np.ndarray, names: str, model_name: str) -> list[str]:
    """What was said, as a list of words."""
    import torch  # imported here so the rest of Kairos never loads PyTorch
    from faster_whisper import WhisperModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    whisper = WhisperModel(
        model_name,
        device=device,
        compute_type="int8_float16" if device == "cuda" else "int8",
    )
    # The aligner has no sound for "8", so stop Whisper from writing digits: it says "eight".
    digits = [
        i
        for token, i in whisper.hf_tokenizer.get_vocab().items()
        if set(token) & set("0123456789%$£")
    ]
    segments, _ = whisper.transcribe(
        audio,
        language="en",
        vad_filter=True,  # skip stretches with no voice, where Whisper tends to invent text
        condition_on_previous_text=False,  # feeding back its own output made it repeat itself
        suppress_tokens=[-1, *digits],
        hotwords=names or None,
    )
    return " ".join(s.text for s in segments).split()


def align(audio: np.ndarray, text: list[str]) -> list[Word]:
    """Give each word of `text` its place in the audio.

    The whole recording is lined up at once. Doing it segment by segment went wrong wherever
    Whisper's rough segment times cut through a word or a pause.
    """
    import torch
    import torchaudio
    from torchaudio.functional import forced_align, merge_tokens

    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    letters = {c: i for i, c in enumerate(bundle.get_labels())}
    tokens, owner = spell(text, letters)
    if not tokens:
        return []

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = bundle.get_model().to(device).eval()
    pieces = []
    for start in range(0, len(audio), WINDOW):
        first = max(start - CONTEXT, 0)
        piece = audio[first : start + WINDOW + CONTEXT + 80]  # 80: the model's last partial tick
        piece = np.pad(piece, (0, max(400 - len(piece), 0)))  # its shortest allowed input
        with torch.inference_mode():
            scores = model(torch.from_numpy(piece)[None].to(device))[0][0].log_softmax(-1).cpu()
        skip = (start - first) // TICK
        last = start + WINDOW >= len(audio)
        pieces.append(scores[skip : None if last else skip + WINDOW // TICK])
    scores = torch.cat(pieces)

    with warnings.catch_warnings():  # it may leave torchaudio after 2.8, the version pinned here
        warnings.simplefilter("ignore")
        path, confidence = forced_align(scores[None], torch.tensor([tokens], dtype=torch.int32))
    timed: dict[int, list] = {}
    for span, word in zip(merge_tokens(path[0], confidence[0].exp()), owner, strict=True):
        if word is not None:
            timed.setdefault(word, []).append(span)
    tick = TICK / 16_000
    raw = [
        (
            word,
            (timed[i][0].start * tick, timed[i][-1].end * tick) if i in timed else None,
            float(np.mean([s.score for s in timed[i]])) if i in timed else None,
        )
        for i, word in enumerate(text)
    ]
    return to_words(raw, len(audio) / 16_000)


def spell(text: list[str], letters: dict[str, int]) -> tuple[list[int], list[int | None]]:
    """The words as the aligner's letter numbers, and which word each letter came from.

    A word with no letters the aligner knows is left out. `|` is its sign for a space.
    """
    tokens: list[int] = []
    owner: list[int | None] = []
    for i, word in enumerate(text):
        spelled = [
            letters[c]
            for c in word.upper().replace("\u2019", "'")
            if c in letters and c not in "-|"
        ]
        if not spelled:
            continue
        if tokens:
            tokens.append(letters["|"])
            owner.append(None)
        tokens += spelled
        owner += [i] * len(spelled)
    return tokens, owner


def to_words(
    raw: list[tuple[str, tuple[float, float] | None, float | None]], duration: float
) -> list[Word]:
    """Make Words out of (text, times, confidence).

    A word the aligner couldn't place gets the gap between its timed neighbours and a confidence
    of None, so it can still be found but never looks exact.
    """
    words: list[Word] = []
    for i, (text, times, confidence) in enumerate(raw):
        if times is None:
            start = words[-1].end if words else 0.0
            later = (t[0] for _, t, _ in raw[i + 1 :] if t is not None)
            times, confidence = (start, max(start, next(later, duration))), None
        words.append(Word(text, round(times[0], 3), round(times[1], 3), confidence))
    return words
