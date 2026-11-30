"""Fine-tune sweep: does the 83-84% plateau come from too little training?

Same data and code path as experiments.improve.finetune; only lr, epochs, and the
shuffle seed vary. Epoch checkpoints 3, 10, 30 come from one continued run
(plain SGD has no state, so continuing equals a longer run up to shuffle order).

Decision written before the run:
- Settings are ranked by lowo only: train split, one writer's 100 digits held
  out, fine-tune on the other two writers' 200. No test digit is used to choose.
- Undertraining explains the plateau only if the chosen setting's test150 mean
  beats 126 by more than the seed spread.
- Reproduction: lr 0.01, epoch 3, seed 0 must give train300 263 and test150 126.
"""

import os

# One BLAS thread per worker; the parallelism comes from the process pool.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import experiments.common as common  # noqa: E402
from experiments.improve import FT_BATCH, TEAM_SAMPLES, clone, mnist_subset  # noqa: E402
from experiments.measure import load_sets, predict  # noqa: E402
from experiments.models import get_shifted, mnist  # noqa: E402
from losses import SoftmaxWithLoss  # noqa: E402
from optimizers import SGD  # noqa: E402
from training import evaluate, train  # noqa: E402

LRS = [0.003, 0.01, 0.03, 0.1]
CHECKPOINTS = [3, 10, 30]
SEEDS = [0, 1, 2]


def prep_key():
    return f"mnist{json.loads((common.RESULTS / 'measure.json').read_text())['thicken']}"


def folds(team):
    """(name, train mask, {eval name: mask}) per fine-tune."""
    train_split = team["split"] == "train"
    out = [("test150", train_split, {"train300": train_split, "test150": ~train_split})]
    for w in common.WRITERS:
        held = team["writer"] == w
        out.append((f"lowo_{w}", train_split & ~held, {"lowo": train_split & held}))
    return out


def run(job):
    lr, seed, fold_i = job
    key = prep_key()
    team, _ = load_sets()
    x, y = common.from_uint8(team[key]), team["label"]
    name, pool, evals = folds(team)[fold_i]
    repeat = round(TEAM_SAMPLES / int(pool.sum()))
    xm, ym = mnist_subset()
    xt = np.concatenate([np.tile(x[pool], (repeat, 1)), xm])
    yt = np.concatenate([np.tile(y[pool], repeat), ym])
    _, (x_test, y_test) = mnist()
    model, opt = clone(get_shifted()), SGD(lr=lr)
    rows, done = [], 0
    for cp in CHECKPOINTS:
        # Segment k uses seed + 1000k, so epoch 3 equals finetune() for that seed.
        hist = train(
            model,
            SoftmaxWithLoss(),
            opt,
            xt,
            yt,
            epochs=cp - done,
            batch_size=FT_BATCH,
            seed=seed + 1000 * len(rows),
            verbose=False,
        )
        done = cp
        row = {
            "lr": lr,
            "seed": seed,
            "fold": name,
            "epochs": cp,
            "loss": round(float(hist[-1]), 4),
        }
        for ev, mask in evals.items():
            pred, _, _ = predict(model, team[key][mask])
            row[ev] = [int((pred == y[mask]).sum()), int(mask.sum())]
        if name == "test150":
            row["mnist_test"] = round(evaluate(model, x_test, y_test)[0], 2)
        rows.append(row)
    return rows


def main():
    get_shifted()  # train once before the workers start, if the cache is missing
    jobs = [(lr, s, f) for lr in LRS for s in SEEDS for f in range(1 + len(common.WRITERS))]
    rows = []
    # 12 workers was the tested setup: 16 GB RAM, about 3 minutes.
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 12)) as pool:
        for r in pool.map(run, jobs):
            rows.extend(r)
            print(r[-1], flush=True)
    (common.RESULTS / "ftsweep.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
