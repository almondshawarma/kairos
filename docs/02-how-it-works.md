# How Kairos works

Follow one word, "hummingbird", from the microphone to a cut in Resolve. Each step names the file
it happens in, so read this with the code open.

## 1. What was said: `transcribe.py`, `write_down`

Whisper turns sound into text: `A hummingbird could carry the charge around`. It's good at words and
poor at times. It also tidies up: in the test recording it left out all ten "um"s.

## 2. When it was said: `transcribe.py`, `align`

A second model scores every letter for every 20 ms of sound. Now it's a puzzle: the text is known, so
find the best way to lay its letters along those scores, in order. This is **forced alignment**.
`hummingbird` lands at 47.08 s.

The first version did this one Whisper segment at a time. One segment ended in the middle of a
phrase, and "or a cube or as big" got squeezed into 0.7 s, up to 1.4 s too early. The clue was the
confidence: those words scored near zero while their neighbours scored 0.9. Now the whole recording is
lined up at once, so there are no edges to get wrong.

## 3. Saving it: `store.py`

One row per word, pointing at one row per file. The file's identity is its sha256, so moving it
doesn't lose anything. `add_words` deletes the old words and adds the new ones inside a single
`with conn:`. If it crashes halfway, the old words are still there.

## 4. Finding it: `search.py`

SQLite has a text search called FTS5, but it matches a phrase inside **one row**. With one row per
word, "Gauss's law" is two rows, so it would never match. `find_in` slides along the words instead and
compares several in a row. It strips case and punctuation first, so `law.` matches `law`. It compares
whole words, so "um" doesn't match "**um**brella".

This reads every word each time. It takes about 2 seconds for 100 hours of speech. If that gets slow, let SQL
find the first word, then check only those places.

## 5. Finding a picture: `see.py`, then `moment` in `search.py`

SigLIP turns a picture into 768 numbers, and a sentence into 768 numbers. It was trained so that a
picture and its caption point in nearly the same direction. All the numbers are scaled to length 1,
so a dot product is the cosine of the angle between them, and the biggest one wins.

It always returns its best five, even when the thing isn't there. The scores only rank.

## 6. Hearing the "um"s: `sound.py`

A filler is a sound in a gap between words. But so are breaths and claps. The difference is that
"um" is **voiced**: your vocal cords repeat about 100 times a second. `voiced` slides a 40 ms piece of
sound along itself and checks whether it lines up again one period later. An "um" does. A breath is
random, so it doesn't.

It can't tell "um" from a hum, or from a short word Whisper missed.

## 7. Cutting: `cut.py`, then `timeline.py`

A missing word is the worst mistake, so a cut needs **two checks that fail differently** to agree:

| | Words say something's there | Words say nothing's there |
|---|---|---|
| **It's loud** | keep | keep (Whisper may have missed a word) |
| **It's quiet** | keep (a soft word) | cut |

Frames then round outwards, so rounding can only keep more. The timeline stores times as fractions,
because one frame at 29.97 fps is exactly 1001/30000 s, and a rounded decimal would drift.

## Things to try

Change one line, guess what happens, then run `uv run pytest`.

1. In `cut.py`, delete the line that marks the words as busy. Which test fails, and which row of the
   table did you break?
2. In `fillers`, change `>= 0.5` to `>= 0`. What gets counted now?
3. `find "Kairos"` finds nothing in the test recording, because Whisper wrote "Cairo's". How could
   `find_in` forgive a near miss, without "um" matching "umbrella" again?
