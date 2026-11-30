"""The two models the experiments compare, trained once and cached.

    get_baseline()  TwoLayerNet trained on MNIST as in the assignment
    get_shifted()   same net and sample count, half the samples shifted up to 4 px

Weights are checkpoints, so they are never committed: the first call trains and
saves experiments/.cache/<name>.npz; later calls load it.
"""

import numpy as np

import experiments.common as common
from data import load_mnist  # noqa: E402
from losses import SoftmaxWithLoss  # noqa: E402
from network import TwoLayerNet  # noqa: E402
from optimizers import SGD  # noqa: E402
from training import train  # noqa: E402

HIDDEN = 128
SEED = 0
MAX_SHIFT = 4


def mnist():
    """(x_train, y_train), (x_test, y_test) from the template loader."""
    return load_mnist(str(common.ROOT / "data"))


def new_net():
    return TwoLayerNet(hidden_size=HIDDEN, seed=SEED)


def roll_images(x, dy, dx):
    """Shift (N, 784) images by per-image (dy, dx) pixels; pixels wrap around."""
    imgs = x.reshape(-1, 28, 28)
    out = np.empty_like(imgs)
    for sy in np.unique(dy):
        for sx in np.unique(dx):
            idx = np.flatnonzero((dy == sy) & (dx == sx))
            if len(idx):
                out[idx] = np.roll(imgs[idx], (sy, sx), axis=(1, 2))
    return out.reshape(-1, 784)


def save(model, name):
    common.CACHE.mkdir(exist_ok=True)
    np.savez(common.CACHE / f"{name}.npz", **model.params)


def load_into(model, name):
    """Copy cached weights into the model in place; False when no cache exists.

    The layers hold the same arrays as model.params, so the copy must be in
    place ([...] =), not a rebinding of the dict entry.
    """
    path = common.CACHE / f"{name}.npz"
    if not path.exists():
        return False
    with np.load(path) as saved:
        for key in model.params:
            model.params[key][...] = saved[key]
    return True


def get_baseline():
    model = new_net()
    if not load_into(model, "baseline"):
        print("training baseline (~3 min, once)")
        (x, y), _ = mnist()
        train(model, SoftmaxWithLoss(), SGD(lr=0.1), x, y, epochs=10, batch_size=128, seed=SEED)
        save(model, "baseline")
    return model


def shifted_train_set():
    """MNIST train plus one copy with each image rolled by dy, dx in [-4, 4]."""
    (x, y), _ = mnist()
    rng = np.random.default_rng(SEED)
    dy = rng.integers(-MAX_SHIFT, MAX_SHIFT + 1, size=len(x))
    dx = rng.integers(-MAX_SHIFT, MAX_SHIFT + 1, size=len(x))
    return np.concatenate([x, roll_images(x, dy, dx)]), np.concatenate([y, y])


def get_shifted():
    model = new_net()
    if not load_into(model, "shifted"):
        print("training shifted (~3 min, once)")
        x, y = shifted_train_set()
        # 5 epochs x 120k samples = the baseline's 10 epochs x 60k samples.
        train(model, SoftmaxWithLoss(), SGD(lr=0.1), x, y, epochs=5, batch_size=128, seed=SEED)
        save(model, "shifted")
    return model
