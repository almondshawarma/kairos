"""Turn pictures, and descriptions of pictures, into vectors. Needs the models environment.

SigLIP was trained on pictures with their captions. It gives a picture and a sentence about it
vectors that point the same way, so searching means finding the frames nearest to the sentence.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

from kairos.media import sample_frames

MODEL = "google/siglip2-base-patch16-224"
SIZE = 224  # the picture size the model was trained on
EVERY = 2.0  # seconds between sampled frames


@cache
def _load():
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return AutoModel.from_pretrained(MODEL).to(device).eval(), AutoTokenizer.from_pretrained(MODEL)


def _unit(vectors) -> np.ndarray:
    """Scale every vector to length 1, so a dot product compares direction only."""
    return (vectors / vectors.norm(dim=-1, keepdim=True)).float().cpu().numpy()


def see_frames(path: Path) -> tuple[list[float], np.ndarray]:
    """A vector for the frame at 0 s, 2 s, 4 s and so on."""
    import torch

    model, _ = _load()
    vectors = []
    for pictures in sample_frames(path, EVERY, SIZE):
        x = torch.from_numpy(pictures.copy()).to(model.device).permute(0, 3, 1, 2)
        with torch.inference_mode():
            vectors.append(_unit(model.get_image_features(pixel_values=x / 127.5 - 1)))  # -1 to 1
    stacked = np.concatenate(vectors)
    return [i * EVERY for i in range(len(stacked))], stacked


def see_text(description: str) -> np.ndarray:
    """The vector for a description, to compare with frames."""
    import torch

    model, tokenizer = _load()
    # It was trained on lower-case text padded to 64 tokens, and does worse on anything else.
    tokens = tokenizer(
        [description.lower()], padding="max_length", max_length=64, truncation=True,
        return_tensors="pt",
    ).to(model.device)  # fmt: skip
    with torch.inference_mode():
        return _unit(model.get_text_features(input_ids=tokens["input_ids"]))[0]
