"""Measure the baseline model on inputs it was not built for.

Run: python -m experiments.measure

    Exp 1  non-digit inputs: what does the model answer, and how sure is it?
    Exp 2  MNIST test digits shifted right by 0, 2, 4, 6 px
    Exp 3  the team's own handwriting under preprocessing (가)(나)(다)

Writes experiments/results/measure.json and figures in experiments/figures/.
The thicken setting for (다) is chosen here on the 300 train digits only.
"""

import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import experiments.common as common  # noqa: E402
from experiments.models import get_baseline, mnist, roll_images  # noqa: E402
from training import evaluate  # noqa: E402

plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SHIFTS = [0, 2, 4, 6]
SURE = 0.9  # "sure" = max probability at or above this
FIGURE_KINDS = ["doraemon", "blank-crumpled", "white-synthetic"]


def load_sets():
    """Team digits, and the non-digit test inputs: our photos first, then external drawings."""
    team = dict(np.load(common.DATA / "team_digits.npz"))
    ours = np.load(common.DATA / "nondigits.npz")
    external = np.load(common.DATA / "external_nondigits.npz")
    nondigits = {k: np.concatenate([ours[k], external[k]]) for k in ours.files}
    return team, nondigits


def predict(model, x_uint8):
    """(predicted class, max probability, full probabilities) for uint8 images."""
    p = common.probs(model, common.from_uint8(x_uint8))
    return p.argmax(axis=1), p.max(axis=1), p


def correct_total(pred, label, mask=None):
    if mask is None:
        mask = np.ones(len(label), dtype=bool)
    return [int((pred[mask] == label[mask]).sum()), int(mask.sum())]


def choose_thicken(model, team):
    """Pick thicken 0 or 1 by baseline correct count on the train digits (tie -> 0)."""
    train = team["split"] == "train"
    counts = {}
    for t in (0, 1):
        pred, _, _ = predict(model, team[f"mnist{t}"])
        counts[t] = correct_total(pred, team["label"], train)[0]
    return (1 if counts[1] > counts[0] else 0), counts


def prep_key(prep, thicken):
    return f"mnist{thicken}" if prep == "mnist" else prep


def exp1_nondigits(model, nondigits, thicken):
    kinds = list(dict.fromkeys(nondigits["kind"].tolist()))
    out = {}
    for kind in kinds:
        mask = nondigits["kind"] == kind
        out[kind] = {"n": int(mask.sum())}
        for prep in common.PREPS:
            pred, conf, _ = predict(model, nondigits[prep_key(prep, thicken)][mask])
            out[kind][prep] = {
                "pred_counts": {str(k): int(v) for k, v in sorted(Counter(pred.tolist()).items())},
                "mean_max_prob": round(float(conf.mean()), 4),
                "share_sure": round(float((conf >= SURE).mean()), 4),
            }
    return out


def exp2_shift(model, x_test, y_test):
    out = {}
    for s in SHIFTS:
        zeros = np.zeros(len(x_test), dtype=int)
        acc, _ = evaluate(model, roll_images(x_test, zeros, zeros + s), y_test)
        out[str(s)] = round(acc, 2)
    return out


def cross_entropy(p, label):
    return float(-np.log(p[np.arange(len(label)), label] + 1e-12).mean())


def exp3_team(model, team, thicken):
    label, paper, writer = team["label"], team["paper"], team["writer"]
    test = team["split"] == "test"
    out: dict = {"ln10": round(float(np.log(10)), 3)}
    for prep in common.PREPS:
        pred, _, p = predict(model, team[prep_key(prep, thicken)])
        out[prep] = {
            "all": correct_total(pred, label),
            "test": correct_total(pred, label, test),
            "loss_all": round(cross_entropy(p, label), 4),
            "per_paper": {k: correct_total(pred, label, paper == k) for k in common.PAPERS},
            "per_writer": {k: correct_total(pred, label, writer == k) for k in common.WRITERS},
        }
    return out


def error_analysis(model, team, thicken):
    """Where (다) fails, from the 300 train digits only (test digits stay unseen)."""
    train = team["split"] == "train"
    pred, _, _ = predict(model, team[f"mnist{thicken}"])
    label = team["label"]
    wrong = train & (pred != label)
    pairs = Counter(zip(label[wrong].tolist(), pred[wrong].tolist(), strict=True))
    return {
        "train_correct": correct_total(pred, label, train),
        "per_label": {str(d): correct_total(pred, label, train & (label == d)) for d in range(10)},
        "per_paper": {
            k: correct_total(pred, label, train & (team["paper"] == k)) for k in common.PAPERS
        },
        "top_confusions": [
            {"true": t, "pred": q, "count": c} for (t, q), c in pairs.most_common(8)
        ],
    }


def show(ax, img, title):
    ax.imshow(img.reshape(28, 28), cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def fig_nondigits(model, nondigits, thicken):
    fig, axes = plt.subplots(2, len(FIGURE_KINDS), figsize=(2.2 * len(FIGURE_KINDS), 5))
    for col, kind in enumerate(FIGURE_KINDS):
        i = int(np.flatnonzero(nondigits["kind"] == kind)[0])
        for row, prep in enumerate(["raw", "mnist"]):
            x = nondigits[prep_key(prep, thicken)][i : i + 1]
            pred, conf, _ = predict(model, x)
            show(
                axes[row, col],
                x[0],
                f"{kind}\n{common.PREP_NAMES[prep]} 예측 {pred[0]} ({conf[0]:.2f})",
            )
    fig.suptitle("숫자가 아닌 입력: 예측 (확률)")
    fig.tight_layout()
    fig.savefig(common.FIGURES / "nondigits.png", dpi=120)
    plt.close(fig)


def fig_shift(model, x_test, y_test):
    n = 8
    x = x_test[:n]
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 4))
    for row, s in enumerate([0, 4]):
        zeros = np.zeros(n, dtype=int)
        xs = roll_images(x, zeros, zeros + s)
        pred = common.probs(model, xs).argmax(axis=1)
        for col in range(n):
            mark = "" if pred[col] == y_test[col] else " ✗"
            show(axes[row, col], xs[col] * 255, f"{s}px 예측 {pred[col]}{mark}")
    fig.suptitle("같은 MNIST 숫자를 오른쪽으로 0px, 4px 이동")
    fig.tight_layout()
    fig.savefig(common.FIGURES / "shift.png", dpi=120)
    plt.close(fig)


def fig_prep_steps(model, team, thicken):
    """One test-split digit per paper, through (가)(나)(다)."""
    rows = []
    for k, paper in enumerate(common.PAPERS):
        idx = np.flatnonzero((team["paper"] == paper) & (team["split"] == "test"))
        rows.append(int(idx[(3 * k + 2) % len(idx)]))
    fig, axes = plt.subplots(len(rows), 3, figsize=(6, 2.1 * len(rows)))
    for r, i in enumerate(rows):
        for c, prep in enumerate(common.PREPS):
            x = team[prep_key(prep, thicken)][i : i + 1]
            pred, conf, _ = predict(model, x)
            title = f"{team['paper'][i]} {common.PREP_NAMES[prep]} 예측 {pred[0]} ({conf[0]:.2f})"
            show(axes[r, c], x[0], title)
    fig.suptitle("전처리 단계별 입력과 예측 (정답은 각 줄 같은 숫자)")
    fig.tight_layout()
    fig.savefig(common.FIGURES / "team_prep_steps.png", dpi=120)
    plt.close(fig)


def main():
    common.RESULTS.mkdir(exist_ok=True)
    common.FIGURES.mkdir(exist_ok=True)
    model = get_baseline()
    _, (x_test, y_test) = mnist()
    team, nondigits = load_sets()

    test_acc, _ = evaluate(model, x_test, y_test)
    thicken, thicken_counts = choose_thicken(model, team)
    results = {
        "baseline_mnist_test_acc": round(test_acc, 2),
        "thicken": thicken,
        "thicken_train_correct": {str(k): v for k, v in thicken_counts.items()},
        "exp1_nondigits": exp1_nondigits(model, nondigits, thicken),
        "exp2_shift_acc": exp2_shift(model, x_test, y_test),
        "exp3_team": exp3_team(model, team, thicken),
        "error_analysis_train": error_analysis(model, team, thicken),
    }
    (common.RESULTS / "measure.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    fig_nondigits(model, nondigits, thicken)
    fig_shift(model, x_test, y_test)
    fig_prep_steps(model, team, thicken)

    print(f"baseline MNIST test {test_acc:.2f}%  thicken={thicken} {thicken_counts}")
    print("shift acc", results["exp2_shift_acc"])
    for kind, v in results["exp1_nondigits"].items():
        raw, mn = v["raw"], v["mnist"]
        print(
            f"  {kind:16s} n={v['n']:3d}  (가) {raw['pred_counts']} sure {raw['share_sure']:.2f}"
            f"  (다) sure {mn['share_sure']:.2f}"
        )
    e3 = results["exp3_team"]
    for prep in common.PREPS:
        a, t = e3[prep]["all"], e3[prep]["test"]
        print(
            f"  team {common.PREP_NAMES[prep]} all {a[0]}/{a[1]}  test {t[0]}/{t[1]}"
            f"  loss {e3[prep]['loss_all']:.3f} (ln10 {e3['ln10']})"
        )


if __name__ == "__main__":
    main()
