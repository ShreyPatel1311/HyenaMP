"""Mesh-free Hyena long-range layer for molecules (GRAPH_HYENA), on PyG's ViSNet l=1 Cartesian features.

Hyena's three ingredients carried over from a 1-D sequence to an atomic point cloud, without a mesh, without a
cutoff and without ordering the atoms:
  - implicit long filter: the kernel K(r_ij) is produced by a small MLP from the interatomic distance; its
    distance features are Gaussians up to R_MAX plus slowly decaying tails (1/(1+r), exp(-r/10)), so every pair
    in the molecule interacts (no cutoff);
  - long convolution: y_i = (1/N) sum_{j != i} K(r_ij) u_j over all atom pairs of the same molecule;
  - data-dependent gating, ORDER = 2 rounds: s <- g_k * (K_k conv s) + d_k * s.
Equivariant vector channel: v_i = (1/N) sum_j [K_dir(r_ij) s_j] unit(r_j - r_i) + (1/N) sum_j K_vec(r_ij) W vec_j,
gated per channel by an invariant of atom i, added to ViSNet's l=1 features (Cartesian x, y, z).
The layer is a zero-initialised residual (scale parameters start at 0), so training starts from the local model.
Dense O(N^2) per molecule. Same layer (and ablation modes learned / frozen / blind) as the MosBench study runs
(md22/hyena_graph.py), without the Neural P3M glue.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.utils import to_dense_batch

R_MAX = 30.0      # Angstrom; Gaussian features cover 0..R_MAX, the tail features continue beyond it
EPS = 1e-6


class DistanceFeatures(nn.Module):
    def __init__(self, n_rbf: int = 32, r_max: float = R_MAX):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, r_max, n_rbf))
        self.width = r_max / (n_rbf - 1)
        self.dim = n_rbf + 2

    def forward(self, r: Tensor) -> Tensor:
        rbf = torch.exp(-0.5 * ((r.unsqueeze(-1) - self.centers) / self.width) ** 2)
        return torch.cat((rbf, (1.0 / (1.0 + r)).unsqueeze(-1), torch.exp(-r / 10.0).unsqueeze(-1)), dim=-1)


def _filter(n_in: int, channels: int, hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, channels))


class GraphHyenaLayer(nn.Module):
    def __init__(self, channels: int, order: int = 2, hidden: int = 64, mode: str = "learned"):  # mode: learned|frozen|blind
        super().__init__()
        assert mode in ("learned", "frozen", "blind"), mode
        self.channels, self.order, self.mode = channels, order, mode
        self.feats = DistanceFeatures()
        self.norm = nn.LayerNorm(channels)
        self.in_proj = nn.Linear(channels, (order + 1) * channels)       # value + one gate per order
        self.filters = nn.ModuleList(_filter(self.feats.dim, channels, hidden) for _ in range(order))
        self.diagonal = nn.Parameter(torch.zeros(order, channels))
        self.out_proj = nn.Linear(channels, channels)
        self.dir_filter = _filter(self.feats.dim, channels, hidden)        # scalar source -> vector along r_ij
        self.vec_filter = _filter(self.feats.dim, channels, hidden)        # vector transport
        self.vec_in = nn.Linear(channels, channels, bias=False)
        self.vec_gate = nn.Linear(channels, channels)
        self.vec_out = nn.Linear(channels, channels, bias=False)
        self.scale = nn.Parameter(torch.zeros(()))
        self.vec_scale = nn.Parameter(torch.zeros(()))
        if mode == "frozen":
            for mod in (*self.filters, self.dir_filter, self.vec_filter):
                mod.requires_grad_(False)

    def forward(self, x: Tensor, vec: Tensor, pos: Tensor, batch: Tensor) -> tuple[Tensor, Tensor]:
        """x (N,C), vec (N,3,C) Cartesian l=1 features, pos (N,3), batch (N,) -> updated (x, vec)."""
        n_atoms, c = x.shape
        xd, mask = to_dense_batch(self.norm(x), batch)                      # (B,M,C), (B,M)
        pd, _ = to_dense_batch(pos, batch)                                  # (B,M,3)
        vd, _ = to_dense_batch(vec[:, :3].reshape(n_atoms, 3 * c), batch)
        vd = vd.view(*vd.shape[:2], 3, c)                                   # (B,M,3,C)
        m = mask.shape[1]
        diff = pd[:, None, :, :] - pd[:, :, None, :]                        # [b,i,j] = r_j - r_i
        r = diff.square().sum(-1).add(EPS ** 2).sqrt()                      # (B,M,M)
        eye = torch.eye(m, dtype=torch.bool, device=x.device)
        pair = (mask[:, :, None] & mask[:, None, :] & ~eye).to(x.dtype)     # (B,M,M)
        count = mask.sum(1).clamp_min(1).to(x.dtype)[:, None, None]         # atoms per molecule
        feats = self.feats(torch.ones_like(r) if self.mode == "blind" else r)   # (B,M,M,F)

        value, *gates = self.in_proj(xd).split(c, dim=-1)
        state = value
        for k in range(self.order):
            kern = self.filters[k](feats) * pair[..., None]                 # (B,M,M,C)
            conv = torch.einsum("bijc,bjc->bic", kern, state) / count
            state = gates[k] * conv + self.diagonal[k] * state
        scalar = self.out_proj(state)

        unit = diff / r[..., None]                                          # (B,M,M,3)
        src = self.dir_filter(feats) * pair[..., None] * state[:, None, :, :]
        v_dir = torch.einsum("bijx,bijc->bixc", unit, src)                  # (B,M,3,C)
        kv = self.vec_filter(feats) * pair[..., None]
        v_tr = torch.einsum("bijc,bjxc->bixc", kv, self.vec_in(vd))
        v_msg = self.vec_out(torch.sigmoid(self.vec_gate(xd))[:, :, None, :] * (v_dir + v_tr) / count[..., None])

        x = x + self.scale * scalar[mask]
        vec = vec.clone()
        vec[:, :3] = vec[:, :3] + self.vec_scale * v_msg[mask]
        return x, vec
