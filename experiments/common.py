"""Shared paths and preprocessing for the handwriting experiments.

Importing this module puts `src/` on the import path, so experiment files can
`import experiments.common` first and then import the template modules.

Preprocessing steps (README names):
    (가) prep_raw    resize the photo crop to 28x28, nothing else
    (나) prep_invert  ink becomes bright, paper becomes 0, then resize
    (다) prep_mnist   (나) + MNIST-style framing: 20 px box, centered by mass
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

EXP = ROOT / "experiments"
PHOTOS = EXP / "photos"
DATA = EXP / "data"
RESULTS = EXP / "results"
FIGURES = EXP / "figures"
CACHE = EXP / ".cache"

PAPERS = ["lined", "yellow", "a4", "ipad", "crumpled"]
WRITERS = ["hyeonuk", "jonggeon", "jingeun"]  # text rows 1-3, 4-6, 7-9
PREPS = ["raw", "invert", "mnist"]
PREP_NAMES = {"raw": "(가)", "invert": "(나)", "mnist": "(다)"}


def resize(a, size, resample=Image.BILINEAR):
    """Resize a float array to size=(width, height) with Pillow."""
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize(size, resample))


def crop_glyph(gray, box):
    """Crop box=(y0, x0, y1, x1) from gray [0,1], padded by 25% of the longer side."""
    y0, x0, y1, x1 = box
    pad = round(0.25 * max(y1 - y0, x1 - x0))
    h, w = gray.shape
    return gray[max(y0 - pad, 0) : min(y1 + pad, h), max(x0 - pad, 0) : min(x1 + pad, w)]


def _invert_full(crop):
    """Ink -> bright, paper -> 0, scaled to [0,1], at the crop's own resolution."""
    a = 1.0 - crop
    a = a - np.median(a)
    a = a / max(a.max(), 1e-6)
    return np.clip(a, 0.0, 1.0)


def prep_raw(crop):
    """(가) Resize to 28x28 only. Paper stays bright, ink stays dark."""
    return np.clip(resize(crop, (28, 28)), 0.0, 1.0)


def prep_invert(crop):
    """(나) Invert and normalize, then resize to 28x28."""
    return np.clip(resize(_invert_full(crop), (28, 28)), 0.0, 1.0)


def max_filter3(a):
    """3x3 max filter with numpy shifts (thickens strokes by one pixel)."""
    p = np.pad(a, 1)
    h, w = a.shape
    return np.max([p[dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3)], axis=0)


def prep_mnist(crop, thicken=0):
    """(다) (나) plus MNIST framing: longer side 20 px, centered by center of mass."""
    a = _invert_full(crop)
    ys, xs = np.nonzero(a > 0.2)
    if len(ys) == 0:
        return np.zeros((28, 28))
    a = a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = a.shape
    scale = 20 / max(h, w)
    nh, nw = max(round(h * scale), 1), max(round(w * scale), 1)
    small = np.clip(resize(a, (nw, nh), Image.LANCZOS), 0.0, 1.0)
    out = np.zeros((28, 28))
    top, left = (28 - nh) // 2, (28 - nw) // 2
    out[top : top + nh, left : left + nw] = small
    total = out.sum()
    if total > 0:
        cy = (out.sum(axis=1) * np.arange(28)).sum() / total
        cx = (out.sum(axis=0) * np.arange(28)).sum() / total
        out = np.roll(out, (round(14 - cy), round(14 - cx)), axis=(0, 1))
    if thicken:
        out = max_filter3(out)
    return out


def all_preps(crop):
    """Every preprocessing variant of one crop, keyed like the npz arrays."""
    return {
        "raw": prep_raw(crop),
        "invert": prep_invert(crop),
        "mnist0": prep_mnist(crop, 0),
        "mnist1": prep_mnist(crop, 1),
    }


def to_uint8(images):
    """(N, 28, 28) floats in [0,1] -> (N, 784) uint8."""
    return np.round(np.asarray(images).reshape(len(images), 784) * 255).astype(np.uint8)


def from_uint8(a):
    """(N, 784) uint8 -> float64 in [0,1], the model's input format."""
    return a.astype(np.float64) / 255.0


def probs(model, x):
    """Softmax probabilities of the model's logits (max-shifted for stability)."""
    logits = model.forward(x, train=False)
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
