"""Turn speech into timed words. Needs the models environment.

Two models run one after the other. Whisper writes down what was said, with rough times.
Then a wav2vec2 model, which scores speech sounds every 20 ms, lines that text up with the
audio ("forced alignment"). That second step is where the word times come from.

The second model knows one language, so there's one per language in ALIGNERS. In any other language
Whisper's own times are used, moved to where the sound starts. They're rougher. Where a word follows
a pause, its true start is where the sound comes back. On 390 English words like that, the aligner
was more than 0.2 s off for 3% and Whisper's times for 8%. On 366 French words, 4% and 8%.
"""

from __future__ import annotations

import math
import warnings
from functools import cached_property
from pathlib import Path

import numpy as np

from kairos.sound import extend_ends, is_sound, loudness, read_audio, start_at_sound
from kairos.types import Word

TICK = 320  # samples per aligner score: 20 ms
WINDOW = 1000 * TICK  # 20 s at a time, so a long file fits on the GPU
CONTEXT = 50 * TICK  # 1 s of overlap, so no window starts cold in the middle of a word
LONGEST = 30.0  # seconds Whisper can hear at once
NO_SPACES = {"zh", "ja", "th", "lo", "my", "yue"}  # languages written without spaces
OPENING = "«“\u2018([¿¡—\u2013"  # marks that belong to the word after them
# A speech-sound model for each language that has one. Its licence has to allow paid videos.
ALIGNERS = {
    "en": "WAV2VEC2_ASR_BASE_960H",  # torchaudio's own, 360 MB
    "fr": "jonatasgrosman/wav2vec2-large-xlsr-53-french",  # Apache-2.0, 1.2 GB
}


class Ears:
    """The speech models. Each is loaded the first time it's needed, and kept while this is."""

    def __init__(self, model_name: str = "large-v2"):
        self.model_name = model_name
        self._aligners: dict[str, tuple] = {}

    @cached_property
    def device(self) -> str:
        import torch  # imported here so the rest of Kairos never loads PyTorch

        return "cuda" if torch.cuda.is_available() else "cpu"

    @cached_property
    def whisper(self):
        device = self.device  # loads PyTorch first, which brings the GPU library Whisper needs
        from faster_whisper import WhisperModel

        compute = "int8_float16" if device == "cuda" else "int8"
        return WhisperModel(self.model_name, device=device, compute_type=compute)

    def aligner(self, language: str = "en"):
        """A language's speech-sound model, and its number for each capital letter."""
        if language not in self._aligners:
            self._aligners[language] = self._load_aligner(ALIGNERS[language])
        return self._aligners[language]

    def _load_aligner(self, name: str):
        import torch
        import torchaudio

        if "/" not in name:  # one that comes with torchaudio
            bundle = getattr(torchaudio.pipelines, name)
            letters = {c: i for i, c in enumerate(bundle.get_labels())}
            return bundle.get_model().to(self.device).eval(), letters

        from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2ForCTC

        # Without use_safetensors=False, transformers downloads a second 1.2 GB copy of the weights.
        model = Wav2Vec2ForCTC.from_pretrained(name, use_safetensors=False).to(self.device).eval()

        class Scores(torch.nn.Module):
            """Answers like torchaudio's models do, so `align` can use either."""

            def forward(self, sound):
                # It learned on sound scaled like this.
                sound = (sound - sound.mean()) / (sound.std() + 1e-7)
                return (model(sound).logits,)

        return Scores(), letters_of(Wav2Vec2CTCTokenizer.from_pretrained(name).get_vocab())


def transcribe(
    path: Path, names: str = "", language: str = "en", script: str = "", ears: Ears | None = None
) -> list[Word]:
    """Every word in the file, in order, with start and end times in seconds.

    `names` are words Whisper wouldn't guess, like "Kairos, Manim". `script` is the exact words, if
    you know them. Then nothing has to be guessed, only timed.
    """
    audio = read_audio(path)
    ears = ears or Ears()
    if language in ALIGNERS:
        text = script.split() or [w.text for w in write_down(audio, names, language, ears)]
        words = align(audio, text, ears, language)
    elif script:
        words = align_with_whisper(audio, script.split(), language, ears)
    else:
        words = write_down(audio, names, language, ears)
    loud = is_sound(loudness(audio))
    if language not in ALIGNERS:
        words = start_at_sound(words, loud)
    return extend_ends(words, loud)


def write_down(audio: np.ndarray, names: str, language: str, ears: Ears) -> list[Word]:
    """What was said, with Whisper's rough times, or none where `align` has better ones."""
    aligned = language in ALIGNERS
    suppress = [-1]
    if aligned:
        # The aligner has no sound for "8", so stop Whisper writing digits: it says "eight".
        suppress += [
            i
            for token, i in ears.whisper.hf_tokenizer.get_vocab().items()
            if set(token) & set("0123456789%$£€")
        ]
    segments, _ = ears.whisper.transcribe(
        audio,
        language=language,
        vad_filter=True,  # skip stretches with no voice, where Whisper tends to invent text
        condition_on_previous_text=False,  # feeding back its own output made it repeat itself
        suppress_tokens=suppress,
        hotwords=names or None,
        word_timestamps=not aligned,
    )
    loud = is_sound(loudness(audio))  # every 10 ms

    def seconds_of_sound(s) -> float:
        return loud[int(s.start * 100) : int(s.end * 100)].sum() / 100

    segments = [s for s in segments if not invented(s.text, s.no_speech_prob, seconds_of_sound(s))]
    if aligned:
        said = " ".join(s.text for s in segments).split()
        return join_marks([Word(text, 0, 0, None) for text in said])
    pieces = [(w.word, w.start, w.end, w.probability) for s in segments for w in s.words]
    spaced = language not in NO_SPACES
    words = whole_words(pieces, spaced)
    return join_marks(words) if spaced else words


def invented(text: str, no_speech: float, seconds: float) -> bool:
    """Whether Whisper made this piece up, as it does in a silence ("Thank you for watching.").

    Nobody says 40 letters in a second. In 215 pieces of real speech the quickest was 30, counting
    only the seconds that had sound. Made-up text has almost no sound under it: "Thank you." came
    with a tenth of a second. So a piece is made up if it's too quick to say, or has less than 0.2 s
    of sound. Whisper also has to doubt that anyone is speaking, so quiet words aren't lost.
    """
    too_fast = len("".join(text.split())) > 40 * seconds
    return no_speech > 0.4 and (too_fast or seconds < 0.2)


def whole_words(pieces: list[tuple[str, float, float, float]], spaced: bool = True) -> list[Word]:
    """Join Whisper's pieces into words. A piece that starts a word starts with a space."""
    words: list[Word] = []
    for text, start, end, probability in pieces:
        if spaced and words and not text.startswith(" "):
            last = words.pop()
            text, start = last.text + text, last.start
            probability = min(last.confidence, probability)
        words.append(Word(text.strip(), round(start, 3), round(end, 3), float(probability)))
    return [w for w in words if w.text]


def join_marks(words: list[Word]) -> list[Word]:
    """Put a word that's only punctuation with the word it belongs to.

    French leaves a space before ? ! : ; and inside « », so Whisper writes them as words of their
    own, and then a "?" was searched, captioned and timed like a word. An opening mark («) goes
    with the next word, any other with the last.
    """
    out: list[Word] = []
    held: list[Word] = []  # opening marks waiting for their word
    for w in words:
        if any(c.isalnum() for c in w.text):
            for mark in reversed(held):
                w = _joined(mark, w, "")
            held = []
            out.append(w)
        elif w.text[0] in OPENING:
            held.append(w)
        elif out:
            out[-1] = _joined(out[-1], w, "")
        else:
            held.append(w)
    if held and out:
        for mark in held:
            out[-1] = _joined(out[-1], mark, " ")
    return out or held


def _joined(first: Word, second: Word, gap: str) -> Word:
    sure = [c for c in (first.confidence, second.confidence) if c is not None]
    timed = [w for w in (first, second) if w.end > 0]  # a mark with no time yet takes the word's
    return Word(
        first.text + gap + second.text,
        min((w.start for w in timed), default=0),
        max((w.end for w in timed), default=0),
        min(sure) if len(sure) == 2 else None,
        first.speaker,
    )


def align(audio: np.ndarray, text: list[str], ears: Ears, language: str = "en") -> list[Word]:
    """Give each word of `text` its place in the audio, with `language`'s own aligner.

    The whole recording is lined up at once. Doing it segment by segment went wrong wherever
    Whisper's rough segment times cut through a word or a pause.
    """
    import torch
    from torchaudio.functional import forced_align, merge_tokens

    model, letters = ears.aligner(language)
    tokens, owner = spell(text, letters)
    if not tokens:
        return []

    pieces = []
    for start in range(0, len(audio), WINDOW):
        first = max(start - CONTEXT, 0)
        piece = audio[first : start + WINDOW + CONTEXT + 80]  # 80: the model's last partial tick
        piece = np.pad(piece, (0, max(400 - len(piece), 0)))  # its shortest allowed input
        sound = torch.from_numpy(piece)[None].to(ears.device)
        with torch.inference_mode():
            scores = model(sound)[0][0].log_softmax(-1).cpu()
        skip = (start - first) // TICK
        last = start + WINDOW >= len(audio)
        pieces.append(scores[skip : None if last else skip + WINDOW // TICK])
    scores = torch.cat(pieces)
    if len(tokens) > len(scores):
        raise ValueError(f"{len(text)} words don't fit in {len(audio) / 16_000:.1f} s of sound")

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


def align_with_whisper(audio: np.ndarray, text: list[str], language: str, ears: Ears) -> list[Word]:
    """Give each word of `text` its place, in any language Whisper knows.

    Whisper pays attention to some part of the sound as it writes each piece of a word. The time
    is where that attention is when the word begins.
    """
    heard, frames, spelling = _hear(audio, language, ears)
    pieces = [spelling.encode(" " + word) for word in text]  # a space starts a word in Whisper
    ids = [i for piece in pieces for i in piece]
    if not ids:
        return []
    found = ears.whisper.model.align(heard, spelling.sot_sequence, [ids], [frames])[0]
    begins: dict[int, int] = {}
    for token, tick in found.alignments:
        begins.setdefault(token, tick)
    words, at = [], 0
    for word, piece in zip(text, pieces, strict=True):
        stop = at + len(piece)
        start, end = begins[at] * 0.02, begins.get(stop, frames // 2) * 0.02
        sure = float(np.mean(found.text_token_probs[at:stop]))
        words.append(Word(word, round(start, 3), round(max(end, start), 3), sure))
        at = stop
    return words


def which(path: Path, choices: list[str], language: str, ears: Ears) -> dict[str, float]:
    """How well each of `choices` explains the sound. Higher is better, and only the gaps matter.

    Asked to write down one short word, Whisper guesses something sensible. Asked which of two
    spellings fits, it has to go by the sound. The number is a log probability, so a gap of 1 means
    e (2.7) times more likely.
    """
    heard, frames, spelling = _hear(read_audio(path), language, ears)

    def score(text: str) -> float:
        ids = spelling.encode(" " + text)
        found = ears.whisper.model.align(heard, spelling.sot_sequence, [ids], [frames])[0]
        return sum(math.log(max(p, 1e-12)) for p in found.text_token_probs)

    # Whisper writes a lone word either way, so take whichever it likes better.
    return {c: max(score(c), score(f"{c[:1].upper()}{c[1:]}.")) for c in choices}


def _hear(audio: np.ndarray, language: str, ears: Ears):
    """The sound as Whisper takes it in, how many 10 ms frames it lasts, and how it spells."""
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer

    seconds = len(audio) / 16_000
    if not 0.1 <= seconds <= LONGEST:
        raise ValueError(f"this needs 0.1 to {LONGEST:.0f} s of sound, and got {seconds:.1f} s")
    whisper = ears.whisper
    size = whisper.feature_extractor.nb_max_frames
    heard = whisper.encode(pad_or_trim(whisper.feature_extractor(audio, padding=True), size))
    spelling = Tokenizer(whisper.hf_tokenizer, True, task="transcribe", language=language)
    return heard, min(size, len(audio) // 160), spelling


def letters_of(vocab: dict[str, int]) -> dict[str, int]:
    """A Hugging Face aligner's letters, as capitals like torchaudio's, so `spell` reads both.

    Its other entries (<pad>, <s>, ...) aren't letters, and `|` stays its sign for a space.
    """
    return {c.upper(): i for c, i in vocab.items() if len(c) == 1}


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
