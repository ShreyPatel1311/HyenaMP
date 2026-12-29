"""Per-molecule MD22 settings of the study (from the Neural P3M paper, Table 7 / appendix F.1).

atom cutoff (Å), training batch size, energy weight (forces get 1 - weight) and the
evaluation batch size (forces need gradients at test time; does not affect training).
"""

FILES = {
    "Ac-Ala3-NHMe": "md22_Ac-Ala3-NHMe.npz", "DHA": "md22_DHA.npz", "stachyose": "md22_stachyose.npz",
    "AT-AT": "md22_AT-AT.npz", "AT-AT-CG-CG": "md22_AT-AT-CG-CG.npz",
    "buckyball-catcher": "md22_buckyball-catcher.npz", "dw-nanotube": "md22_dw_nanotube.npz",
}
SOURCE_URL = "http://quantum-machine.org/gdml/data/npz"   # public sGDML / MD22 download

ATOM_CUTOFF = {"AT-AT-CG-CG": 5.0, "Ac-Ala3-NHMe": 5.0, "AT-AT": 5.0, "DHA": 5.0, "stachyose": 4.0,
               "buckyball-catcher": 4.0, "dw-nanotube": 4.0}
BATCH = {"AT-AT-CG-CG": 2, "Ac-Ala3-NHMe": 6, "AT-AT": 3, "DHA": 8, "stachyose": 8,
         "buckyball-catcher": 1, "dw-nanotube": 1}
ENERGY_WEIGHT = {"AT-AT-CG-CG": 0.05, "Ac-Ala3-NHMe": 0.05, "AT-AT": 0.05, "DHA": 0.05, "stachyose": 0.05,
                 "buckyball-catcher": 0.005, "dw-nanotube": 0.005}
EVAL_BATCH = {"AT-AT-CG-CG": 2, "Ac-Ala3-NHMe": 12, "AT-AT": 8, "DHA": 8, "stachyose": 2,
              "buckyball-catcher": 1, "dw-nanotube": 1}

# full-dataset protocol: standard split (make_split.py fraction 1.0, seed 1), lr 1e-3, early stopping on the
# validation loss with this patience, epoch cap, test with the best-validation checkpoint
LR = 1e-3
PATIENCE = 100
MAX_EPOCHS = 2000
