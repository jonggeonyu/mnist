"""Find digit glyphs in the handwriting photos and group them into rows.

numpy + Pillow only (no scipy). The method is simple on purpose: local-contrast
ink mask, removal of long horizontal runs (ruled lines), 8-connected components,
merge of broken strokes, then left-to-right chaining into rows. It is not general
text detection; every crop is checked by a person on the contact sheet.

Run `python -m experiments.segment` to print row counts and write contact sheets.
"""

import json
from collections import deque

import numpy as np
from PIL import Image, ImageDraw

from experiments.common import DATA, FIGURES, PAPERS, PHOTOS

WIDTH = 900  # working width in pixels; boxes and overrides use this scale

# Region of the photo that is paper, as fractions (y0, y1, x0, x1).
PAPER_BOX = {
    "lined": (0.08, 0.60, 0.0, 1.0),
    "yellow": (0.0, 0.75, 0.0, 1.0),  # cuts the spiral holes and the jeans
    "a4": (0.03, 0.75, 0.0, 1.0),
    "ipad": (0.0, 1.0, 0.0, 1.0),
    "crumpled": (0.0, 0.65, 0.0, 1.0),
    "letters": (0.0, 0.45, 0.0, 1.0),
}
DEFAULT_INK_RATIO = 0.78
INK_RATIO = {"yellow": 0.86, "a4": 0.82, "crumpled": 0.79}  # pixel / local background
MIN_AREA = {"yellow": 12, "lined": 12, "crumpled": 12}  # smallest glyph area in pixels
DEFAULT_MIN_AREA = 30


def box_blur(a, k):
    """Mean filter with a k x k window via an integral image."""
    pad = k // 2
    p = np.pad(a, pad, mode="edge")
    s = p.cumsum(0).cumsum(1)
    s = np.pad(s, ((1, 0), (1, 0)))
    h, w = a.shape
    return (s[k : k + h, k : k + w] - s[:h, k : k + w] - s[k : k + h, :w] + s[:h, :w]) / (k * k)


def ink_mask(gray, ratio_max):
    """Ink = pixels clearly darker than the local paper; ignore non-paper dark areas."""
    bg = box_blur(gray, 41)
    ink = gray / np.maximum(bg, 1) < ratio_max
    paper = bg > 0.45 * np.percentile(bg, 90)
    return ink & paper


def remove_long_runs(ink, max_run):
    """Drop horizontal ink runs longer than max_run (ruled lines)."""
    out = ink.copy()
    for y in range(ink.shape[0]):
        row = ink[y]
        if not row.any():
            continue
        d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for s, e in zip(starts, ends, strict=True):
            if e - s > max_run:
                out[y, s:e] = False
    return out


def components(ink):
    """8-connected components as bounding boxes [y0, x0, y1, x1, area]."""
    seen = np.zeros_like(ink, dtype=bool)
    h, w = ink.shape
    boxes = []
    for y, x in zip(*np.nonzero(ink), strict=True):
        if seen[y, x]:
            continue
        q = deque([(y, x)])
        seen[y, x] = True
        y0 = y1 = y
        x0 = x1 = x
        area = 0
        while q:
            cy, cx = q.popleft()
            area += 1
            y0, y1, x0, x1 = min(y0, cy), max(y1, cy), min(x0, cx), max(x1, cx)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and ink[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
        boxes.append([int(y0), int(x0), int(y1) + 1, int(x1) + 1, area])
    return boxes


def merge_close(boxes, gap, max_h):
    """Merge boxes whose x-ranges overlap and whose y-gap is small (broken strokes).

    A merge that would make a box taller than max_h is skipped, so glyphs of two
    neighboring rows never become one box.
    """
    boxes = [b[:] for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                xo = min(a[3], b[3]) - max(a[1], b[1])
                yg = max(a[0], b[0]) - min(a[2], b[2])
                tall = max(a[2], b[2]) - min(a[0], b[0]) > max_h
                if xo > -gap // 2 and yg < gap and not tall:
                    boxes[i] = [
                        min(a[0], b[0]),
                        min(a[1], b[1]),
                        max(a[2], b[2]),
                        max(a[3], b[3]),
                        a[4] + b[4],
                    ]
                    boxes.pop(j)
                    changed = True
                    break
            if changed:
                break
    return boxes


def overlaps(a, b):
    """True when the y-ranges of two boxes share at least 30% of the shorter one."""
    ov = min(a[2], b[2]) - max(a[0], b[0])
    return ov >= 0.3 * min(a[2] - a[0], b[2] - b[0])


def chain_rows(boxes):
    """Group boxes into rows: seed at the topmost box, then walk right and left.

    Each step takes the nearest box (by x) whose y-range overlaps the current
    box. Comparing neighbors, not the row's first box, tolerates slanted rows.
    """

    def cx(b):
        return (b[1] + b[3]) / 2

    left = list(boxes)
    rows = []
    while left:
        seed = min(left, key=lambda b: (b[0] + b[2]) / 2)
        left.remove(seed)
        row = [seed]
        for direction in (1, -1):
            cur = seed
            while True:
                nxt = [b for b in left if (cx(b) - cx(cur)) * direction > 0 and overlaps(b, cur)]
                if not nxt:
                    break
                cur = min(nxt, key=lambda b: abs(cx(b) - cx(cur)))
                row.append(cur)
                left.remove(cur)
        rows.append(sorted(row, key=lambda b: b[1]))
    rows.sort(key=lambda r: np.mean([(b[0] + b[2]) / 2 for b in r]))
    return rows


def load_gray(name):
    """Photo as a float grayscale array at working width, values 0-255."""
    img = Image.open(PHOTOS / f"{name}.jpg").convert("L")
    img = img.resize((WIDTH, round(img.height * WIDTH / img.width)))
    return np.asarray(img, dtype=np.float64)


def paper_region(name, shape):
    """PAPER_BOX of a photo in working-pixel coordinates (y0, y1, x0, x1)."""
    fy0, fy1, fx0, fx1 = PAPER_BOX[name]
    h, w = shape
    return round(fy0 * h), round(fy1 * h), round(fx0 * w), round(fx1 * w)


def find_boxes(name, gray, drop_large=True):
    """Glyph boxes [y0, x0, y1, x1, area] in working-image coordinates.

    drop_large removes boxes over 3x the median glyph height in either side
    (page edges, shadows); the letters photo keeps them because its scribbles
    are large on purpose.
    """
    y0, y1, x0, x1 = paper_region(name, gray.shape)
    ink = ink_mask(gray[y0:y1, x0:x1], INK_RATIO.get(name, DEFAULT_INK_RATIO))
    ink = remove_long_runs(ink, max_run=60)
    min_area = MIN_AREA.get(name, DEFAULT_MIN_AREA)
    boxes = [b for b in components(ink) if b[4] >= min(12, min_area)]
    big = [b for b in boxes if b[4] >= min_area and (b[2] - b[0]) >= 8]
    med_h = float(np.median([b[2] - b[0] for b in big])) if big else 20.0
    boxes = merge_close(boxes, gap=8, max_h=1.8 * med_h)
    boxes = [b for b in boxes if b[4] >= min_area and (b[2] - b[0]) >= 8]
    if drop_large:
        boxes = [b for b in boxes if b[2] - b[0] <= 3 * med_h and b[3] - b[1] <= 3 * med_h]
    return [[b[0] + y0, b[1] + x0, b[2] + y0, b[3] + x0, b[4]] for b in boxes]


def load_overrides():
    path = DATA / "overrides.json"
    return json.loads(path.read_text()) if path.exists() else {}


def segment_digits(name, overrides=None):
    """Rows of [y0, x0, y1, x1] boxes for one digit photo, overrides applied.

    An override row replaces the detected row with the same index; an empty
    list removes that row (a noise row). Indices refer to the detected rows.
    """
    gray = load_gray(name)
    rows = [[b[:4] for b in r] for r in chain_rows(find_boxes(name, gray))]
    fixed = (overrides or {}).get(name, {})
    rows = [
        [list(b) for b in fixed[str(r)]] if str(r) in fixed else row for r, row in enumerate(rows)
    ]
    return gray, [row for row in rows if row]


def segment_letters():
    """Boxes of the letters photo, tagged 'scribble' (3 largest) or 'letter'."""
    gray = load_gray("letters")
    boxes = sorted(find_boxes("letters", gray, drop_large=False), key=lambda b: -b[4])
    tagged = [(b[:4], "scribble" if i < 3 else "letter") for i, b in enumerate(boxes)]
    return gray, tagged


def row_failures(name, rows):
    """Human-readable problems: wrong row count or a row without 10 glyphs."""
    out = []
    if len(rows) != 9:
        out.append(f"{name} rows {len(rows)} (expected 9)")
    for r, row in enumerate(rows):
        if len(row) != 10:
            out.append(f"{name} row {r} count {len(row)}")
    return out


def draw_boxes(gray, labeled, out):
    """Save the photo with each (box, text, color) drawn on it."""
    sheet = Image.fromarray(gray.astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(sheet)
    for (y0, x0, y1, x1), text, color in labeled:
        d.rectangle([x0, y0, x1, y1], outline=color, width=2)
        d.text((x0, y0 - 11), text, fill=color)
    sheet.save(out)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    overrides = load_overrides()
    for name in PAPERS:
        gray, rows = segment_digits(name, overrides)
        print(f"{name:9s} rows {len(rows):2d}  per row {[len(r) for r in rows]}")
        for f in row_failures(name, rows):
            print("  FAIL", f)
        labeled = [
            (b, f"{r}.{c}", (0, 160, 0) if len(row) == 10 else (220, 0, 0))
            for r, row in enumerate(rows)
            for c, b in enumerate(row)
        ]
        draw_boxes(gray, labeled, FIGURES / f"boxes-{name}.png")
    gray, tagged = segment_letters()
    print(f"letters   boxes {len(tagged)}")
    colors = {"scribble": (220, 0, 0), "letter": (0, 0, 220)}
    draw_boxes(gray, [(b, t, colors[t]) for b, t in tagged], FIGURES / "boxes-letters.png")
