"""Vigila's 80 iron-oxide configurations + her DFT outputs -> feox.pt (run on the cloud instance, never locally).

    python feox/prepare.py --structures structures.extxyz --manifest manifest.csv --labels LABEL_DIR --out feox.pt

Inputs
  structures.extxyz, manifest.csv  from FeOxides_80_structures.zip (80 cases, 20 per phase: 10 pristine,
                                   5 Fe-vacancy, 5 O-vacancy; random displacements 0.02-0.1 A)
  LABEL_DIR/<case>/                one single-point VASP run per case: vasprun.xml (preferred) or OUTCAR.
                                   Born effective charges are read from the OUTCAR when present (LEPSILON runs).
Checks per case: same species order and cell as the input structure, positions equal up to a lattice vector
(single points, NSW = 0, so VASP must not have moved the atoms). Cases without labels are listed and skipped.

Output: {"records": [...], "split": {...}, "missing": [...]} with per record
  case, phase, vacancy, radius_A, z (N), pos (N,3) A, cell (3,3) rows = lattice vectors,
  energy (eV, free energy TOTEN), forces (N,3) eV/A, stress (6,) eV/A^3 (ASE Voigt order, may be None),
  magmom (N,) muB or None, born (N,3,3) e or None.
Split: per phase, shuffled with seed 1: 4 test, 2 val, the rest train (14 of 20), so every phase and every
vacancy type is in train; the 16 Born-charge candidates are not treated specially.
"""
import argparse
import csv
import random
import re
from pathlib import Path

import numpy as np
import torch
from ase.io import read

N_TEST, N_VAL = 4, 2


def read_born(outcar):
    """Last BORN EFFECTIVE CHARGES block of an OUTCAR -> (N, 3, 3) array, rows = field direction."""
    lines = Path(outcar).read_text(errors="ignore").splitlines()
    starts = [i for i, l in enumerate(lines) if "BORN EFFECTIVE CHARGES" in l]
    if not starts:
        return None
    born, i = [], starts[-1] + 1
    while i < len(lines) and lines[i].strip().startswith("-"):    # dashed separator line(s)
        i += 1
    while i + 3 < len(lines) and re.match(r"\s*ion\s+\d+", lines[i]):
        born.append([[float(x) for x in lines[i + k].split()[1:4]] for k in (1, 2, 3)])
        i += 4
    return np.array(born) if born else None


def label_one(case_dir, ref):
    src = case_dir / "vasprun.xml"
    if not src.exists():
        src = case_dir / "OUTCAR"
    if not src.exists():
        return None
    at = read(src, index=-1)
    assert at.get_chemical_symbols() == ref.get_chemical_symbols(), f"{case_dir.name}: species order differs"
    assert np.allclose(at.cell.array, ref.cell.array, atol=1e-4), f"{case_dir.name}: cell differs"
    d = at.get_scaled_positions(wrap=False) - ref.get_scaled_positions(wrap=False)
    assert np.abs(d - np.round(d)).max() < 1e-4, f"{case_dir.name}: atoms moved (not a single point?)"
    try:
        stress = at.get_stress(voigt=True)
    except Exception:  # noqa: BLE001 - ISIF < 2 gives no stress
        stress = None
    try:
        magmom = at.get_magnetic_moments()
    except Exception:  # noqa: BLE001
        magmom = None
    outcar = case_dir / "OUTCAR"
    born = read_born(outcar) if outcar.exists() else None
    if born is not None:
        assert born.shape == (len(at), 3, 3), f"{case_dir.name}: Born charges shape {born.shape}"
    return dict(energy=float(at.get_potential_energy(force_consistent=True)), forces=at.get_forces(),
                stress=stress, magmom=magmom, born=born)


def main(a):
    meta = {r["case"]: r for r in csv.DictReader(open(a.manifest))}
    frames = read(a.structures, index=":")
    records, missing = [], []
    for ref in frames:
        case = ref.info["case_id"]
        lab = label_one(Path(a.labels) / case, ref)
        if lab is None:
            missing.append(case)
            continue
        t = lambda x: None if x is None else torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        records.append(dict(case=case, phase=meta[case]["phase"], vacancy=meta[case]["vacancy"],
                            radius_A=float(meta[case]["radius_A"]),
                            z=torch.tensor(ref.get_atomic_numbers(), dtype=torch.long),
                            pos=t(ref.positions), cell=t(ref.cell.array), energy=lab["energy"],
                            forces=t(lab["forces"]), stress=t(lab["stress"]), magmom=t(lab["magmom"]),
                            born=t(lab["born"])))
    split = {"train": [], "val": [], "test": []}
    rng = random.Random(1)
    for phase in sorted({r["phase"] for r in records}):
        idx = [i for i, r in enumerate(records) if r["phase"] == phase]
        rng.shuffle(idx)
        split["test"] += idx[:N_TEST]; split["val"] += idx[N_TEST:N_TEST + N_VAL]; split["train"] += idx[N_TEST + N_VAL:]
    torch.save({"records": records, "split": split, "missing": missing}, a.out)
    nb = sum(r["born"] is not None for r in records)
    print(f"{len(records)} labelled cases ({nb} with Born charges), {len(missing)} without labels: {missing}")
    print("split " + ", ".join(f"{k} {len(v)}" for k, v in split.items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("structures", "manifest", "labels", "out"):
        p.add_argument(f"--{k}", required=True)
    main(p.parse_args())
