"""20 % MD22 subset split: a random 20 % of all frames; inside it, train/val = 20 % of the standard
MD22 training size (95/5, as in Neural P3M's datamodule) and test = the rest of the subset.

    python md22/make_split.py <md22_<mol>.npz> <molecule> <out.npz> [fraction] [seed]
"""
import sys

import numpy as np

STANDARD_TRAIN = {"Ac-Ala3-NHMe": 6000, "DHA": 8000, "stachyose": 8000, "AT-AT": 3000,
                  "AT-AT-CG-CG": 2000, "buckyball-catcher": 600, "dw-nanotube": 800}

npz, mol, out = sys.argv[1:4]
frac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
n_total = np.load(npz)["E"].shape[0]
rng = np.random.default_rng(seed)
subset = rng.permutation(n_total)[: int(round(frac * n_total))]
n_trval = int(round(frac * STANDARD_TRAIN[mol]))
n_train = int(n_trval * 0.95)
idx_train, idx_val, idx_test = subset[:n_train], subset[n_train:n_trval], subset[n_trval:]
np.savez(out, idx_train=np.sort(idx_train), idx_val=np.sort(idx_val), idx_test=np.sort(idx_test))
print(f"{mol}: total {n_total}  subset {len(subset)}  train {len(idx_train)}  val {len(idx_val)}  test {len(idx_test)}")
