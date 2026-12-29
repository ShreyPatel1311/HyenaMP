"""Energy + force training for HyenaMP (molecules or crystals).

    python -m hyenamp.train --data DATA.pt --out OUT --model GRAPH_HYENA|GRAPH_HYENA_PBC|NONE
        [--cutoff 5.0] [--batch 4] [--eval-batch 4] [--energy-weight 0.05] [--lr 1e-3] [--patience 100]
        [--max-epochs 2000] [--seed 1] [--k-max 2.5]

DATA.pt: {"records": [dict(z, pos, energy, forces[, cell][, phase, vacancy, ...])], "split": {"train", "val",
"test": [indices]}} with z (N,) int64, pos (N,3) A, energy scalar, forces (N,3), cell (3,3) rows = lattice vectors
(crystals only). Units are whatever the data uses (MD22: kcal/mol, kcal/mol/A; iron oxides: eV, eV/A).

Recipe (the study's MD22 protocol, reimplemented without Lightning/Hydra): AdamW (weight decay 0), linear warm-up
over 1000 steps, ReduceLROnPlateau(factor 0.8, patience 30, min 1e-7) and early stopping on the validation loss,
loss = w_E * MSE(E) + (1 - w_E) * MSE(F) with the energy term smoothed by an exponential moving average
(alpha 0.05) during training, e_ref = per-element least squares and scale = std of the residual energies of the
training set, test with the best-validation checkpoint. Resumes from OUT/last.ckpt.
Writes OUT/summary.json (test MAEs; per-group MAEs when records carry phase/vacancy), metrics.csv,
test_predictions.csv, best.ckpt.
"""
import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from .model import HyenaMP

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GROUP_KEYS = ("phase", "vacancy")


def to_data(r, i):
    d = Data(z=r["z"].long(), pos=torch.as_tensor(r["pos"], dtype=torch.float32),
             forces=torch.as_tensor(r["forces"], dtype=torch.float32),
             energy=torch.tensor([float(r["energy"])], dtype=torch.float64), idx=torch.tensor([i]))
    if r.get("cell") is not None:
        cell = torch.as_tensor(r["cell"], dtype=torch.float32)
        f = d.pos @ torch.linalg.inv(cell)
        d.pos = (f - torch.floor(f)) @ cell          # wrap into the cell
        d.cell = cell.view(1, 3, 3)
    return d


def run(model, batch):
    return model(batch.z, batch.pos, batch.batch, getattr(batch, "cell", None))


def evaluate(model, loader, w_e, keep=False):
    model.eval()
    se = sf = ae = af = ape = 0.0; ns = nf = 0; rows = []
    for batch in loader:
        batch = batch.to(dev)
        with torch.enable_grad():
            e, f = run(model, batch)
        e, f = e.detach(), f.detach()
        de, df = e - batch.energy, f - batch.forces
        nat = torch.bincount(batch.batch, minlength=len(e)).double()
        se += (de ** 2).sum().item(); ae += de.abs().sum().item(); ape += (de.abs() / nat).sum().item(); ns += len(e)
        sf += (df ** 2).sum().item(); af += df.abs().sum().item(); nf += df.numel()
        if keep:
            fa = torch.zeros(len(e), device=dev, dtype=torch.float64).index_add_(0, batch.batch, df.abs().sum(-1).double())
            for j in range(len(e)):
                rows.append(dict(idx=int(batch.idx[j]), e_true=float(batch.energy[j]), e_pred=float(e[j]),
                                 e_abs_err=float(de[j].abs()), natoms=int(nat[j]), f_abs_err_sum=float(fa[j])))
    mse_e, mse_f = se / max(ns, 1), sf / max(nf, 1)
    return dict(loss=w_e * mse_e + (1 - w_e) * mse_f, e_mae=ae / max(ns, 1), e_mae_per_atom=ape / max(ns, 1),
                f_mae=af / max(nf, 1), f_rmse=math.sqrt(mse_f)), rows


def main(a):
    torch.manual_seed(a.seed); random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    blob = torch.load(a.data)
    recs, split = blob["records"], blob["split"]
    sets = {k: [to_data(recs[i], i) for i in v] for k, v in split.items()}
    loaders = {k: DataLoader(v, batch_size=a.batch if k == "train" else a.eval_batch, shuffle=(k == "train"))
               for k, v in sets.items()}
    model = HyenaMP(None if a.model == "NONE" else a.model, cutoff=a.cutoff, k_max=a.k_max).to(dev)

    tr = [recs[i] for i in split["train"]]
    zs = sorted({int(z) for r in tr for z in r["z"]})
    A = torch.tensor([[int((r["z"] == z).sum()) for z in zs] for r in tr], dtype=torch.float64)
    y = torch.tensor([float(r["energy"]) for r in tr], dtype=torch.float64)
    ref = torch.linalg.lstsq(A, y.unsqueeze(-1)).solution.view(-1)
    with torch.no_grad():
        for z, v in zip(zs, ref):
            model.e_ref[z] = v
        model.scale.fill_(float((y - A @ ref).std()))
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.8, patience=30, min_lr=1e-7)
    start, best, best_epoch, step, ema = 0, math.inf, -1, 0, None
    if (out / "last.ckpt").exists():
        ck = torch.load(out / "last.ckpt", map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, best_epoch, step = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["step"]
    log = open(out / "metrics.csv", "a", newline="")
    w = csv.writer(log)
    if start == 0:
        w.writerow(["epoch", "lr", "train_loss", "val_loss", "val_e_mae", "val_f_mae", "seconds"])
    print(f"{a.model}: {nparam:,} params; e_ref {dict(zip(zs, ref.tolist()))}; scale {float(model.scale):.4f}; "
          + "train/val/test " + "/".join(str(len(sets[k])) for k in ("train", "val", "test")), flush=True)
    for epoch in range(start, a.max_epochs):
        model.train(); t0 = time.time(); tot = cnt = 0
        for batch in loaders["train"]:
            batch = batch.to(dev)
            if step < a.warmup:
                for g in opt.param_groups:
                    g["lr"] = a.lr * (step + 1) / a.warmup
            e, f = run(model, batch)
            le = ((e - batch.energy) ** 2).mean()
            ema = le.detach() if ema is None else ema
            le = a.ema_alpha * le + (1 - a.ema_alpha) * ema
            ema = le.detach()
            loss = a.energy_weight * le.float() + (1 - a.energy_weight) * ((f - batch.forces) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            tot += loss.item(); cnt += 1
        val, _ = evaluate(model, loaders["val"], a.energy_weight)
        sched.step(val["loss"])
        w.writerow([epoch, opt.param_groups[0]["lr"], tot / cnt, val["loss"], val["e_mae"], val["f_mae"],
                    round(time.time() - t0, 1)]); log.flush()
        if val["loss"] < best:
            best, best_epoch = val["loss"], epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(a)}, out / "best.ckpt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best": best, "best_epoch": best_epoch, "step": step}, out / "last.ckpt")
        print(f"epoch {epoch} loss {tot / cnt:.5f} val {val['loss']:.5f} E {val['e_mae']:.4f} F {val['f_mae']:.4f} "
              f"best {best:.5f}@{best_epoch} {time.time() - t0:.0f}s", flush=True)
        if epoch - best_epoch >= a.patience:
            break

    model.load_state_dict(torch.load(out / "best.ckpt", map_location=dev)["model"])
    test, rows = evaluate(model, loaders["test"], a.energy_weight, keep=True)
    groups = defaultdict(list)
    for r in rows:
        rec = recs[r["idx"]]
        for k in GROUP_KEYS:
            if k in rec:
                r[k] = rec[k]; groups[f"{k}={rec[k]}"].append(r)
        if "case" in rec:
            r["case"] = rec["case"]
    with open(out / "test_predictions.csv", "w", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r})); cw.writeheader(); cw.writerows(rows)
    by_group = {k: {"n": len(v), "e_mae": sum(x["e_abs_err"] for x in v) / len(v),
                    "e_mae_per_atom": sum(x["e_abs_err"] / x["natoms"] for x in v) / len(v),
                    "f_mae": sum(x["f_abs_err_sum"] for x in v) / (3 * sum(x["natoms"] for x in v))}
                for k, v in sorted(groups.items())}
    summary = {"model": a.model, "params": nparam, "best_epoch": best_epoch, "best_val_loss": best,
               "test": test, "test_by_group": by_group, "sizes": {k: len(v) for k, v in sets.items()}, "args": vars(a)}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps({"model": a.model, "best_epoch": best_epoch, **test}))


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--model", required=True, choices=["GRAPH_HYENA", "GRAPH_HYENA_PBC", "NONE"])
    p.add_argument("--cutoff", type=float, default=5.0)
    p.add_argument("--k-max", type=float, default=2.5, help="reciprocal cutoff (1/A), GRAPH_HYENA_PBC")
    p.add_argument("--batch", type=int, default=4); p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--energy-weight", type=float, default=0.05)
    p.add_argument("--ema-alpha", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--patience", type=int, default=100); p.add_argument("--max-epochs", type=int, default=2000)
    p.add_argument("--seed", type=int, default=1)
    return p


if __name__ == "__main__":
    main(parser().parse_args())
