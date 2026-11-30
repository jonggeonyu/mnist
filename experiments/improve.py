"""Try to make the model usable on the team's handwriting, step by step.

Run: python -m experiments.improve   (after experiments.measure)

    Ladder      baseline+(가) -> baseline+(다) -> shifted+(다) -> finetuned+(다)
    Fine-tune   shifted model + 300 team train digits (x20) mixed with 6,000 MNIST
    Leave-out   fine-tune without one paper (or one writer), test on it
    Confidence  reject inputs whose max probability is below the train 5th percentile

Every setting is fixed here before any test result; the 150 test digits never
choose a setting. Writes experiments/results/improve.json and figures.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import experiments.common as common  # noqa: E402
from experiments.measure import SHIFTS, exp2_shift, load_sets, predict  # noqa: E402
from experiments.models import get_baseline, get_shifted, mnist, new_net  # noqa: E402
from losses import SoftmaxWithLoss  # noqa: E402
from optimizers import SGD  # noqa: E402
from training import evaluate, train  # noqa: E402

plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CRITERION = 135  # pre-registered: >= 90% of the 150 test digits
TEAM_SAMPLES = 6000  # team digits repeated to about this many samples
MNIST_SAMPLES = 6000
FT_LR, FT_EPOCHS, FT_BATCH, FT_SEED = 0.01, 3, 128, 0
CONF_PERCENTILE = 5


def clone(model):
    """A new net holding a copy of model's weights (layers share params arrays)."""
    out = new_net()
    for key in out.params:
        out.params[key][...] = model.params[key]
    return out


def mnist_subset():
    (x, y), _ = mnist()
    idx = np.random.default_rng(0).choice(len(x), MNIST_SAMPLES, replace=False)
    return x[idx], y[idx]


def finetune(base, x_team, y_team):
    """Copy of base trained on team digits (repeated to ~6,000) plus 6,000 MNIST digits."""
    repeat = round(TEAM_SAMPLES / len(x_team))
    xm, ym = mnist_subset()
    x = np.concatenate([np.tile(x_team, (repeat, 1)), xm])
    y = np.concatenate([np.tile(y_team, repeat), ym])
    model = clone(base)
    train(
        model,
        SoftmaxWithLoss(),
        SGD(lr=FT_LR),
        x,
        y,
        epochs=FT_EPOCHS,
        batch_size=FT_BATCH,
        seed=FT_SEED,
        verbose=False,
    )
    return model, repeat


def ladder(steps, team, test):
    """correct/150 per step, with newly correct and newly wrong versus the step before."""
    label = team["label"][test]
    out, prev = [], None
    for name, model, key in steps:
        pred, _, _ = predict(model, team[key][test])
        ok = pred == label
        row = {"step": name, "correct": int(ok.sum()), "total": int(len(ok))}
        if prev is not None:
            row["newly_correct"] = int((ok & ~prev).sum())
            row["newly_wrong"] = int((~ok & prev).sum())
        out.append(row)
        prev = ok
    return out


def leave_one_out(shifted, team, key, field, values):
    """Fine-tune without one group (paper or writer), test on all of that group."""
    x_all, label = common.from_uint8(team[key]), team["label"]
    folds, correct, total = {}, 0, 0
    for v in values:
        held = team[field] == v
        model, repeat = finetune(shifted, x_all[~held], label[~held])
        base_pred, _, _ = predict(shifted, team[key][held])
        pred, _, _ = predict(model, team[key][held])
        c = int((pred == label[held]).sum())
        folds[v] = {
            "finetuned": [c, int(held.sum())],
            "shifted_before": [int((base_pred == label[held]).sum()), int(held.sum())],
            "team_repeat": repeat,
        }
        correct, total = correct + c, total + int(held.sum())
    return {"folds": folds, "sum": [correct, total]}


def confidence_filter(model, team, nondigits, key):
    """Threshold = 5th percentile of max-prob on the train digits; report on test and non-digits."""
    train_mask, test_mask = team["split"] == "train", team["split"] == "test"
    _, conf_train, _ = predict(model, team[key][train_mask])
    tau = float(np.percentile(conf_train, CONF_PERCENTILE))
    pred, conf, _ = predict(model, team[key][test_mask])
    kept = conf >= tau
    ok = pred == team["label"][test_mask]
    _, nd_conf, _ = predict(model, nondigits[key])
    rejected = {}
    for kind in dict.fromkeys(nondigits["kind"].tolist()):
        m = nondigits["kind"] == kind
        rejected[kind] = [int((nd_conf[m] < tau).sum()), int(m.sum())]
    return {
        "tau": round(tau, 4),
        "test_kept": [int(kept.sum()), int(len(kept))],
        "test_kept_correct": [int((ok & kept).sum()), int(kept.sum())],
        "test_all_correct": [int(ok.sum()), int(len(ok))],
        "nondigit_rejected": rejected,
        "_hist": (conf, nd_conf),
    }


def fig_ladder(rows):
    fig, ax = plt.subplots(figsize=(8, 4))
    names = [r["step"] for r in rows]
    vals = [r["correct"] for r in rows]
    bars = ax.bar(names, vals, color=["#999999", "#6a9fd4", "#3b78c2", "#1f4e8c"])
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v}/150", ha="center", fontsize=10)
    ax.axhline(CRITERION, color="#c0392b", linestyle="--")
    ax.text(len(rows) - 0.5, CRITERION + 2, "기준 135/150 (90%)", color="#c0392b", ha="right")
    ax.set_ylim(0, 160)
    ax.set_ylabel("test 150개 중 정답 수")
    ax.set_title("팀원 손글씨 test 150개: 단계별 정답 수")
    fig.tight_layout()
    fig.savefig(common.FIGURES / "ladder.png", dpi=120)
    plt.close(fig)


def fig_confidence(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, name in zip(axes, ["baseline", "finetuned"], strict=True):
        r = results[name]
        team_conf, nd_conf = r["_hist"]
        ax.hist(team_conf, bins=bins, alpha=0.6, label="팀원 숫자 (test)", density=True)
        ax.hist(nd_conf, bins=bins, alpha=0.6, label="숫자 아닌 입력", density=True)
        ax.axvline(r["tau"], color="#c0392b", linestyle="--")
        ax.text(r["tau"], ax.get_ylim()[1] * 0.9, f" τ={r['tau']:.2f}", color="#c0392b")
        ax.set_title(f"{name} + (다): 최대 확률 분포")
        ax.set_xlabel("최대 확률")
    axes[0].set_ylabel("비율 (밀도)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(common.FIGURES / "confidence.png", dpi=120)
    plt.close(fig)


def main():
    measure = json.loads((common.RESULTS / "measure.json").read_text())
    key = f"mnist{measure['thicken']}"  # (다), thicken chosen on train digits in measure
    team, nondigits = load_sets()
    test = team["split"] == "test"
    train_mask = team["split"] == "train"
    _, (x_test, y_test) = mnist()

    baseline, shifted = get_baseline(), get_shifted()
    finetuned, repeat = finetune(
        shifted, common.from_uint8(team[key][train_mask]), team["label"][train_mask]
    )

    steps = [
        ("baseline+(가)", baseline, "raw"),
        ("baseline+(다)", baseline, key),
        ("shifted+(다)", shifted, key),
        ("finetuned+(다)", finetuned, key),
    ]
    models = {"baseline": baseline, "shifted": shifted, "finetuned": finetuned}
    conf = {
        n: confidence_filter(models[n], team, nondigits, key) for n in ("baseline", "finetuned")
    }
    results = {
        "settings": {
            "criterion_correct": CRITERION,
            "finetune": {
                "from": "shifted",
                "team_train_digits": int(train_mask.sum()),
                "team_repeat": repeat,
                "mnist_samples": MNIST_SAMPLES,
                "lr": FT_LR,
                "epochs": FT_EPOCHS,
                "batch_size": FT_BATCH,
                "seed": FT_SEED,
            },
            "confidence_percentile": CONF_PERCENTILE,
            "prep_key": key,
        },
        "ladder_test150": ladder(steps, team, test),
        "mnist_test_acc": {n: round(evaluate(m, x_test, y_test)[0], 2) for n, m in models.items()},
        "shift_acc": {n: exp2_shift(m, x_test, y_test) for n, m in models.items()},
        "leave_one_paper_out": leave_one_out(shifted, team, key, "paper", common.PAPERS),
        "leave_one_writer_out": leave_one_out(shifted, team, key, "writer", common.WRITERS),
        "confidence_filter": {
            n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in conf.items()
        },
    }
    (common.RESULTS / "improve.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    fig_ladder(results["ladder_test150"])
    fig_confidence(conf)

    for r in results["ladder_test150"]:
        delta = f"  +{r['newly_correct']} -{r['newly_wrong']}" if "newly_correct" in r else ""
        print(f"{r['step']:16s} {r['correct']}/{r['total']}{delta}")
    print("MNIST test acc", results["mnist_test_acc"])
    print("shift acc (px " + ",".join(map(str, SHIFTS)) + ")", results["shift_acc"])
    for name in ("leave_one_paper_out", "leave_one_writer_out"):
        r = results[name]
        folds = {k: v["finetuned"] for k, v in r["folds"].items()}
        print(f"{name} sum {r['sum'][0]}/{r['sum'][1]}  {folds}")
    for n, r in results["confidence_filter"].items():
        print(
            f"confidence {n}: tau {r['tau']} kept {r['test_kept']} "
            f"kept correct {r['test_kept_correct']} rejected {r['nondigit_rejected']}"
        )


if __name__ == "__main__":
    main()
