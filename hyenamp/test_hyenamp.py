"""Unit checks for HyenaMP (float64, CPU or GPU, about a minute):  python -m hyenamp.test_hyenamp

Molecular GRAPH_HYENA and periodic GRAPH_HYENA_PBC (and local-only ViSNet as a control), with the zero-initialised
long-range scales set non-zero so the long-range path is active:
- forces equal minus a central finite difference of the energy
- energy invariant to rotation (forces rotate) and translation; crystals also to moving one atom by a lattice
  vector and to atom permutation
- crystals are extensive: E(2x1x1 supercell) = 2 E(cell) (checks the reciprocal-lattice sum and its 1/N)
- the long-range layer changes the output (it is actually used)
"""
import math

import torch

from .model import HyenaMP

torch.manual_seed(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def rotation():
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    return q * torch.sign(torch.det(q))


def make(long_type):
    m = HyenaMP(long_type, cutoff=4.0).to(dev).double().eval()
    with torch.no_grad():
        if m.long is not None:
            for layer in m.long:
                layer.scale.fill_(0.7); layer.vec_scale.fill_(0.7)
                layer.diagonal.normal_(0, 0.3)
        m.scale.fill_(1.0)
    return m


def energy(m, z, pos, cell=None):
    batch = torch.zeros(len(z), dtype=torch.long, device=dev)
    e, f = m(z, pos.clone().requires_grad_(True), batch, None if cell is None else cell[None])
    return e[0], f


def crystal():
    cell = torch.tensor([[6.3, 0.0, 0.0], [1.1, 6.0, 0.0], [0.4, 0.7, 6.6]], dtype=torch.float64, device=dev)
    frac = torch.tensor([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5], [.25, .25, .25], [.75, .75, .25],
                         [.75, .25, .75], [.25, .75, .75]], dtype=torch.float64, device=dev)
    frac = frac + 0.02 * torch.randn_like(frac)
    z = torch.tensor([26, 26, 26, 26, 8, 8, 8, 8], device=dev)
    return z, frac @ cell, cell


def molecule():
    pos = torch.randn(12, 3, dtype=torch.float64, device=dev) * 2.0
    return torch.randint(1, 9, (12,), device=dev), pos


for long_type in ("GRAPH_HYENA", None):
    m = make(long_type); tag = f"molecule {long_type}"
    z, pos = molecule()
    e, f = energy(m, z, pos)
    a, h = 2, 1e-5
    pp, pm = pos.clone(), pos.clone(); pp[a, 1] += h; pm[a, 1] -= h
    fd = -(energy(m, z, pp)[0] - energy(m, z, pm)[0]) / (2 * h)
    check(f"{tag} force = -dE/dx", abs(fd - f[a, 1]) < 1e-6 * max(1, abs(fd)), f"{fd.item():.7f} {f[a, 1].item():.7f}")
    R = rotation()
    e2, f2 = energy(m, z, pos @ R.T + torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64, device=dev))
    check(f"{tag} rotation + translation", abs(e2 - e) < 1e-8 * max(1, abs(e)) and torch.allclose(f2, f @ R.T, atol=1e-7))


for long_type in ("GRAPH_HYENA_PBC", None):
    m = make(long_type); tag = f"crystal {long_type}"
    z, pos, cell = crystal()
    e, f = energy(m, z, pos, cell)
    check(f"{tag} finite", torch.isfinite(e) and torch.isfinite(f).all())
    a, h = 3, 1e-5
    pp, pm = pos.clone(), pos.clone(); pp[a, 0] += h; pm[a, 0] -= h
    fd = -(energy(m, z, pp, cell)[0] - energy(m, z, pm, cell)[0]) / (2 * h)
    check(f"{tag} force = -dE/dx", abs(fd - f[a, 0]) < 1e-6 * max(1, abs(fd)), f"{fd.item():.7f} {f[a, 0].item():.7f}")
    R = rotation()
    e2, f2 = energy(m, z, pos @ R.T, cell @ R.T)
    check(f"{tag} rotation", abs(e2 - e) < 1e-8 * max(1, abs(e)) and torch.allclose(f2, f @ R.T, atol=1e-7),
          f"dE {abs(e2 - e).item():.2e}")
    e3, _ = energy(m, z, pos + torch.tensor([0.37, -1.3, 2.2], dtype=torch.float64, device=dev), cell)
    check(f"{tag} translation", abs(e3 - e) < 1e-8 * max(1, abs(e)), f"dE {abs(e3 - e).item():.2e}")
    p4 = pos.clone(); p4[5] += cell[1] - cell[2]
    check(f"{tag} lattice-vector shift", abs(energy(m, z, p4, cell)[0] - e) < 1e-8 * max(1, abs(e)))
    perm = torch.randperm(len(z), device=dev)
    check(f"{tag} permutation", abs(energy(m, z[perm], pos[perm], cell)[0] - e) < 1e-8 * max(1, abs(e)))
    sc = cell.clone(); sc[0] *= 2
    e5, f5 = energy(m, torch.cat([z, z]), torch.cat([pos, pos + cell[0]]), sc)
    check(f"{tag} extensive (2x1x1 supercell)", abs(e5 - 2 * e) < 1e-7 * max(1, abs(e)),
          f"{e5.item():.8f} vs {2 * e.item():.8f}")
    check(f"{tag} supercell forces", torch.allclose(f5[:len(z)], f, atol=1e-7))
    if m.long is not None:
        with torch.no_grad():
            for layer in m.long:
                layer.scale.zero_(); layer.vec_scale.zero_()
        check(f"{tag} long-range layer is used", abs(energy(m, z, pos, cell)[0] - e) > 1e-6)
print("ALL PASS" if ok else "SOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
