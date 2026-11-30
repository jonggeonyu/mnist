"""Build the external non-digit test set from public hand-drawn datasets.

Run: python -m experiments.build_external   (downloads about 10 MB into experiments/.cache/)

These images are used only as test inputs for Exp 1 and the confidence filter.
No model is trained on them.

Sources (fixed before any result; never redrawn)
    Quick, Draw!  7 categories, 30 drawings each, sampled from the first 1 MiB
                  (about 1,300 drawings) of each numpy_bitmap file.
                  Google, CC BY 4.0, https://github.com/googlecreativelab/quickdraw-dataset
    Omniglot      30 Korean jamo drawings from images_background/Korean.
                  Brenden Lake, MIT, https://github.com/brendenlake/omniglot

Writes
    experiments/data/external_nondigits.npz    same variants and `kind` as nondigits.npz
    experiments/figures/external_nondigits.png  every image after (다), one row per kind
"""

import io
import urllib.parse
import urllib.request
import zipfile

import numpy as np
from PIL import Image

from experiments.build_dataset import VARIANTS, stack
from experiments.common import CACHE, DATA, FIGURES

QUICKDRAW_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
QUICKDRAW = ["circle", "line", "zigzag", "star", "smiley face", "house", "cat"]
QUICKDRAW_BYTES = 1 << 20
OMNIGLOT_URL = (
    "https://raw.githubusercontent.com/brendenlake/omniglot/"
    "057f034baf2ecb8530bc5710e5a23584d2a519cc/python/images_background.zip"
)
PER_KIND = 30
SEED = 0


def fetch(url, path, nbytes=None):
    """Download url (only the first nbytes if given) to path once; return the bytes."""
    if not path.exists():
        headers = {"Range": f"bytes=0-{nbytes - 1}"} if nbytes else {}
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r:
            path.write_bytes(r.read())
    return path.read_bytes()


def quickdraw(category, rng):
    """PER_KIND drawings as grayscale [0,1] crops: dark ink on bright paper, like a photo."""
    url = QUICKDRAW_URL.format(urllib.parse.quote(category))
    buf = io.BytesIO(fetch(url, CACHE / f"quickdraw-{category}.part", QUICKDRAW_BYTES))
    np.lib.format.read_magic(buf)
    shape, _, dtype = np.lib.format.read_array_header_1_0(buf)
    assert shape[1:] == (784,) and dtype == np.uint8, (category, shape, dtype)
    body = buf.read()
    n = len(body) // 784  # the range cuts the file mid-drawing; keep whole drawings only
    drawings = np.frombuffer(body[: n * 784], dtype=np.uint8).reshape(n, 28, 28)
    # Quick, Draw! is white strokes on black; flip it so (가)(나)(다) see what a photo gives.
    return [1.0 - drawings[i] / 255.0 for i in rng.choice(n, PER_KIND, replace=False)]


def omniglot_korean(rng):
    """PER_KIND Korean jamo drawings (105x105, black strokes on white) as [0,1] crops."""
    archive = zipfile.ZipFile(io.BytesIO(fetch(OMNIGLOT_URL, CACHE / "omniglot-background.zip")))
    names = sorted(n for n in archive.namelist() if "/Korean/" in n and n.endswith(".png"))
    return [
        np.asarray(Image.open(archive.open(names[i])).convert("L"), dtype=np.float64) / 255.0
        for i in rng.choice(len(names), PER_KIND, replace=False)
    ]


def draw_sheet(images, path, scale=2):
    """One row per kind (PER_KIND images), MNIST colors: bright strokes on black."""
    tiles = images.reshape(-1, PER_KIND, 28, 28)
    sheet = np.vstack([np.hstack(list(row)) for row in tiles])
    h, w = sheet.shape
    Image.fromarray(sheet).resize((w * scale, h * scale), Image.NEAREST).save(path)


def main():
    CACHE.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    crops, kinds = [], []
    for category in QUICKDRAW:
        crops += quickdraw(category, rng)
        kinds += [f"qd-{category}"] * PER_KIND
    crops += omniglot_korean(rng)
    kinds += ["omniglot-korean"] * PER_KIND

    arrays = stack(crops)
    assert set(arrays) == set(VARIANTS)
    np.savez_compressed(DATA / "external_nondigits.npz", **arrays, kind=np.array(kinds))
    draw_sheet(arrays["mnist0"], FIGURES / "external_nondigits.png")
    counts = {k: kinds.count(k) for k in dict.fromkeys(kinds)}
    print(f"external_nondigits.npz  N={len(kinds)}  {counts}")


if __name__ == "__main__":
    main()
