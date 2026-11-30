"""Build the team handwriting and non-digit datasets from the photos.

Run: python -m experiments.build_dataset   (needs experiments/photos/, not committed)

Writes
    experiments/data/team_digits.npz  450 digits (minus approved exclusions)
    experiments/data/nondigits.npz    inputs that are not digits
    experiments/figures/boxes-<photo>.png, team_digits_grid.png  contact sheets

Teammates without the photos can skip this step: both npz files are committed.
"""

import sys

import numpy as np
from PIL import Image, ImageDraw

from experiments.common import (
    DATA,
    FIGURES,
    PAPERS,
    PHOTOS,
    WRITERS,
    all_preps,
    crop_glyph,
    to_uint8,
)
from experiments.segment import (
    load_overrides,
    paper_region,
    row_failures,
    segment_digits,
    segment_letters,
)

SPLIT_SEED = 20261130  # fixed before any result; never redrawn
PATCH_SEED = 0
PATCHES_PER_PHOTO = 40
VARIANTS = ["raw", "invert", "mnist0", "mnist1"]


def test_rows():
    """{paper: set of test row indices}: one of each writer's 3 rows per paper."""
    rng = np.random.default_rng(SPLIT_SEED)
    out = {}
    for paper in PAPERS:
        out[paper] = set()
        for w in range(len(WRITERS)):
            out[paper].add(3 * w + int(rng.integers(0, 3)))
    return out


def stack(crops):
    """{variant: (N, 784) uint8} from a list of grayscale [0,1] crops."""
    preps = [all_preps(c) for c in crops]
    return {v: to_uint8([p[v] for p in preps]) for v in VARIANTS}


def collect_digits(overrides):
    test = test_rows()
    excluded = {tuple(e) for e in overrides.get("exclude", [])}
    crops, meta, rows_by_paper, grays = [], [], {}, {}
    for paper in PAPERS:
        gray, rows = segment_digits(paper, overrides)
        failures = row_failures(paper, rows)
        if failures:
            sys.exit("segmentation failed; fix params or overrides.json:\n" + "\n".join(failures))
        g = gray / 255.0
        grays[paper], rows_by_paper[paper] = gray, rows
        for r, row in enumerate(rows):
            for c, box in enumerate(row):
                if (paper, r, c) in excluded:
                    continue
                crops.append(crop_glyph(g, box))
                meta.append(
                    {
                        "label": c,
                        "writer": WRITERS[r // 3],
                        "paper": paper,
                        "row": r,
                        "split": "test" if r in test[paper] else "train",
                        "box": box,
                    }
                )
    return crops, meta, rows_by_paper, grays, test


def paper_patches(paper, gray, rows, rng):
    """Square patches of empty paper that overlap no glyph box."""
    boxes = [b for row in rows for b in row]
    side = round(1.5 * np.median([b[2] - b[0] for b in boxes]))
    y0, y1, x0, x1 = paper_region(paper, gray.shape)
    g = gray / 255.0
    out = []
    while len(out) < PATCHES_PER_PHOTO:
        py = int(rng.integers(y0, y1 - side))
        px = int(rng.integers(x0, x1 - side))
        hit = any(py < b[2] and b[0] < py + side and px < b[3] and b[1] < px + side for b in boxes)
        if not hit:
            out.append(g[py : py + side, px : px + side])
    return out


def load_doraemon():
    """Doraemon PNG composited on white, grayscale [0,1]."""
    img = Image.open(DATA / "doraemon.png").convert("RGBA")
    white = Image.new("RGBA", img.size, (255, 255, 255, 255))
    gray = Image.alpha_composite(white, img).convert("L")
    return np.asarray(gray, dtype=np.float64) / 255.0


def collect_nondigits(rows_by_paper, grays):
    crops, kinds = [], []

    def add(crop, kind):
        crops.append(crop)
        kinds.append(kind)

    add(np.ones((280, 280)), "white-synthetic")
    blank = np.asarray(Image.open(PHOTOS / "blank-crumpled.jpg").convert("L"), dtype=np.float64)
    add(blank / 255.0, "blank-crumpled")
    add(load_doraemon(), "doraemon")
    letters_gray, tagged = segment_letters()
    for box, tag in tagged:
        add(crop_glyph(letters_gray / 255.0, box), tag)
    rng = np.random.default_rng(PATCH_SEED)
    for paper in PAPERS:
        for patch in paper_patches(paper, grays[paper], rows_by_paper[paper], rng):
            add(patch, "paper-patch")
    return crops, kinds, letters_gray, tagged


def draw_split_sheets(rows_by_paper, grays, test, excluded):
    colors = {"train": (0, 120, 220), "test": (220, 0, 0), "excluded": (128, 128, 128)}
    for paper in PAPERS:
        sheet = Image.fromarray(grays[paper].astype(np.uint8)).convert("RGB")
        d = ImageDraw.Draw(sheet)
        for r, row in enumerate(rows_by_paper[paper]):
            for c, (y0, x0, y1, x1) in enumerate(row):
                kind = "test" if r in test[paper] else "train"
                if (paper, r, c) in excluded:
                    kind = "excluded"
                d.rectangle([x0, y0, x1, y1], outline=colors[kind], width=2)
                d.text((x0, y0 - 11), f"{r}.{c}", fill=colors[kind])
        d.text((8, 8), "blue = train, red = test, gray = excluded", fill=(0, 0, 0))
        sheet.save(FIGURES / f"boxes-{paper}.png")


def draw_letters_sheet(gray, tagged):
    sheet = Image.fromarray(gray.astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(sheet)
    for (y0, x0, y1, x1), tag in tagged:
        color = (220, 0, 0) if tag == "scribble" else (0, 120, 220)
        d.rectangle([x0, y0, x1, y1], outline=color, width=2)
        d.text((x0, y0 - 11), tag, fill=color)
    sheet.save(FIGURES / "boxes-letters.png")


def draw_grid(images, meta, path, cols=30, scale=2):
    """All (다) crops: label above each, test cells framed in red."""
    cell, head = 28 * scale + 6, 12
    n_rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, n_rows * (cell + head)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for i, (img, m) in enumerate(zip(images, meta, strict=True)):
        x, y = (i % cols) * cell, (i // cols) * (cell + head)
        tile = Image.fromarray(255 - img.reshape(28, 28)).resize((28 * scale, 28 * scale))
        sheet.paste(tile, (x + 3, y + head + 3))
        d.text((x + 3, y), f"{m['label']} {m['paper'][:2]}", fill=(0, 0, 0))
        if m["split"] == "test":
            d.rectangle(
                [x + 1, y + head + 1, x + cell - 2, y + head + cell - 2], outline=(220, 0, 0)
            )
    sheet.save(path)


def main():
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    overrides = load_overrides()
    excluded = {tuple(e) for e in overrides.get("exclude", [])}

    crops, meta, rows_by_paper, grays, test = collect_digits(overrides)
    arrays = stack(crops)
    np.savez_compressed(
        DATA / "team_digits.npz",
        **arrays,
        label=np.array([m["label"] for m in meta]),
        writer=np.array([m["writer"] for m in meta]),
        paper=np.array([m["paper"] for m in meta]),
        row=np.array([m["row"] for m in meta]),
        split=np.array([m["split"] for m in meta]),
        box=np.array([m["box"] for m in meta]),
    )
    n_test = sum(m["split"] == "test" for m in meta)
    print(f"team_digits.npz  N={len(meta)}  test={n_test}  train={len(meta) - n_test}")
    for paper in PAPERS:
        print(f"  {paper:9s} test rows {sorted(test[paper])}")

    nd_crops, kinds, letters_gray, tagged = collect_nondigits(rows_by_paper, grays)
    np.savez_compressed(DATA / "nondigits.npz", **stack(nd_crops), kind=np.array(kinds))
    counts = {k: kinds.count(k) for k in dict.fromkeys(kinds)}
    print(f"nondigits.npz    N={len(kinds)}  {counts}")

    draw_split_sheets(rows_by_paper, grays, test, excluded)
    draw_letters_sheet(letters_gray, tagged)
    draw_grid(arrays["mnist0"], meta, FIGURES / "team_digits_grid.png")
    print(f"contact sheets in {FIGURES.relative_to(FIGURES.parent.parent)}/")


if __name__ == "__main__":
    main()
