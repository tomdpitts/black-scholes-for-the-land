"""Refit the models from scratch, overwriting weights/.

  python train.py            every model (18 fits)
  python train.py M4         one model (M0, M1, M2_norain, M2, M3 or M4)
"""
import sys

import numpy as np

import model as M

if __name__ == "__main__":
    for name in sys.argv[1:] or M.MODELS:
        for seed in range(M.MODELS[name]["fits"]):
            np.savez(f"{M.ROOT}/weights/{name}_{seed}.npz", **M.fit(name, seed))
