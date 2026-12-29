"""Download one MD22 trajectory, build the standard split and write the HyenaMP training file.

    python md22/prepare_md22.py <molecule> [--data-dir data/md22]
    python -m hyenamp.train --model GRAPH_HYENA --data data/md22/<molecule>.pt --out runs/md22/<molecule> \\
        --cutoff <ATOM_CUTOFF> --batch <BATCH> --eval-batch <EVAL_BATCH> --energy-weight <ENERGY_WEIGHT>
(values from md22/settings.py; the command is printed). Energies kcal/mol, forces kcal/mol/A.
"""
import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from md22 import settings as S  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("molecule", choices=sorted(S.FILES)); p.add_argument("--data-dir", default="data/md22")
a = p.parse_args()
d = Path(a.data_dir); d.mkdir(parents=True, exist_ok=True)
raw = d / S.FILES[a.molecule]
if not raw.exists():
    urllib.request.urlretrieve(f"{S.SOURCE_URL}/{S.FILES[a.molecule]}", raw)
split = d / f"splitfull_{a.molecule}.npz"
if not split.exists():
    subprocess.run([sys.executable, str(ROOT / "md22/make_split.py"), str(raw), a.molecule, str(split), "1.0", "1"],
                   check=True)
npz, sp = np.load(raw), np.load(split)
z = torch.as_tensor(npz["z"]).long()
records = [dict(z=z, pos=torch.as_tensor(r, dtype=torch.float32), energy=float(np.ravel(e)[0]),
                forces=torch.as_tensor(f, dtype=torch.float32)) for r, e, f in zip(npz["R"], npz["E"], npz["F"])]
out = d / f"{a.molecule}.pt"
torch.save({"records": records, "split": {k: sp[f"idx_{k}"].tolist() for k in ("train", "val", "test")}}, out)
m = a.molecule
print(f"wrote {out}: {len(records)} frames\n"
      f"python -m hyenamp.train --model GRAPH_HYENA --data {out} --out runs/md22/{m} --cutoff {S.ATOM_CUTOFF[m]} "
      f"--batch {S.BATCH[m]} --eval-batch {S.EVAL_BATCH[m]} --energy-weight {S.ENERGY_WEIGHT[m]} "
      f"--lr {S.LR} --patience {S.PATIENCE} --max-epochs {S.MAX_EPOCHS}")
