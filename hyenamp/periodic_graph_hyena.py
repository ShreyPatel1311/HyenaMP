"""Periodic mesh-free Hyena layer (GRAPH_HYENA_PBC): GraphHyenaLayer for crystals.

The molecular layer convolves over all atom pairs with a kernel K(r_ij). In a crystal the sum over j must include
every periodic image, which a real-space cutoff cannot do (1/r-like kernels converge only conditionally). Here the
long convolution is evaluated exactly in reciprocal space, on the cell's own reciprocal lattice vectors k
(0 < |k| <= k_max), with a learned isotropic filter K_hat(|k|) — Hyena's implicit filter, evaluated Ewald-style
instead of on a mesh:

    S_c(k)  = sum_j u_jc exp(i k.r_j)                                (structure factor per channel)
    y_ic    = (1/N) sum_k K_hat_c(|k|) Re[S_c(k) exp(-i k.r_i)]        (scalar long convolution)
    v_ixc   = (1/N) sum_k k_x K_dir_c(|k|) Im[S_c(k) exp(-i k.r_i)]  = gradient of the dir-filtered field at r_i
                                                                       (vector source; S from the gated state)
    w_ixc   = (1/N) sum_k K_vec_c(|k|) Re[S_xc(k) exp(-i k.r_i)],  S_xc from W vec_j  (vector transport)

with the same order-2 data-dependent gating, diagonal skip, sigmoid vector gate and zero-initialised residual
scales as the molecular layer. Properties: periodic and translation invariant by construction (k . lattice
vector = 2 pi n), exactly rotation equivariant (k rotates with the cell; no grid), no real-space truncation.
k = 0 is excluded (no net-charge term). Cost O(N K C) per structure, K ~ V k_max^3 / (6 pi^2) vectors
(~300-400 for the 100-130-atom iron-oxide cells at k_max = 2.5 1/A).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.utils import to_dense_batch

from .neighbors import reciprocal_vectors


class KFeatures(nn.Module):
    def __init__(self, k_max: float, n_rbf: int = 32):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, k_max, n_rbf))
        self.width = k_max / (n_rbf - 1)
        self.dim = n_rbf + 2

    def forward(self, k: Tensor) -> Tensor:
        rbf = torch.exp(-0.5 * ((k.unsqueeze(-1) - self.centers) / self.width) ** 2)
        # long-wavelength tails: Coulomb-like 1/(1+k^2) and Gaussian-screened exp(-k^2)
        return torch.cat((rbf, (1.0 / (1.0 + k ** 2)).unsqueeze(-1), torch.exp(-k ** 2).unsqueeze(-1)), dim=-1)


def _filter(n_in: int, channels: int, hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, channels))


class PeriodicGraphHyenaLayer(nn.Module):
    def __init__(self, channels: int, order: int = 2, hidden: int = 64, k_max: float = 2.5):
        super().__init__()
        self.channels, self.order, self.k_max = channels, order, k_max
        self.feats = KFeatures(k_max)
        self.norm = nn.LayerNorm(channels)
        self.in_proj = nn.Linear(channels, (order + 1) * channels)
        self.filters = nn.ModuleList(_filter(self.feats.dim, channels, hidden) for _ in range(order))
        self.diagonal = nn.Parameter(torch.zeros(order, channels))
        self.out_proj = nn.Linear(channels, channels)
        self.dir_filter = _filter(self.feats.dim, channels, hidden)
        self.vec_filter = _filter(self.feats.dim, channels, hidden)
        self.vec_in = nn.Linear(channels, channels, bias=False)
        self.vec_gate = nn.Linear(channels, channels)
        self.vec_out = nn.Linear(channels, channels, bias=False)
        self.scale = nn.Parameter(torch.zeros(()))
        self.vec_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor, vec: Tensor, pos: Tensor, batch: Tensor, cell: Tensor,
                kspace: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor]:
        """x (N,C), vec (N,3,C) Cartesian l=1 features, pos (N,3), batch (N,), cell (B,3,3) rows = lattice vectors.
        kspace: precomputed reciprocal_vectors(cell, k_max), shared by all layers of one forward."""
        n_atoms, c = x.shape
        kvec, kmask = kspace if kspace is not None else reciprocal_vectors(cell, self.k_max)
        kvec = kvec.to(x.dtype)
        xd, mask = to_dense_batch(self.norm(x), batch)                       # (B,M,C)
        pd, _ = to_dense_batch(pos, batch)                                   # (B,M,3)
        vd, _ = to_dense_batch(vec[:, :3].reshape(n_atoms, 3 * c), batch)
        vd = vd.view(*vd.shape[:2], 3, c)                                    # (B,M,3,C)
        count = mask.sum(1).clamp_min(1).to(x.dtype)[:, None, None]
        phase = torch.einsum("bmx,bkx->bmk", pd, kvec)                       # (B,M,K)
        am = mask.to(x.dtype)[:, :, None]
        cos, sin = torch.cos(phase) * am, torch.sin(phase) * am              # padded atoms contribute nothing
        feats = self.feats(kvec.norm(dim=-1))                                # (B,K,F)
        km = kmask.to(x.dtype)[..., None]

        def structure(u):                     # u (B,M,...,C) -> Re, Im of S(k): (B,K,...,C)
            return torch.einsum("bmk,bm...->bk...", cos, u), torch.einsum("bmk,bm...->bk...", sin, u)

        def back(sr, si):                     # Re[S(k) exp(-i k.r_m)] summed over k
            return (torch.einsum("bmk,bk...->bm...", cos, sr) + torch.einsum("bmk,bk...->bm...", sin, si)) / (
                count if sr.dim() == 3 else count[..., None])

        value, *gates = self.in_proj(xd).split(c, dim=-1)
        state = value
        for n in range(self.order):
            filt = self.filters[n](feats) * km                               # (B,K,C)
            sr, si = structure(state)
            state = gates[n] * back(sr * filt, si * filt) + self.diagonal[n] * state
        scalar = self.out_proj(state)

        # vector source: gradient of the dir-filtered field, d/dr_m Re[S e^{-ik.r_m}] = k (Im S cos - Re S sin)
        fd = self.dir_filter(feats) * km
        sr, si = structure(state)
        tr = kvec[..., None] * (sr * fd)[:, :, None, :]                      # (B,K,3,C)
        ti = kvec[..., None] * (si * fd)[:, :, None, :]
        v_dir = (torch.einsum("bmk,bkxc->bmxc", cos, ti) - torch.einsum("bmk,bkxc->bmxc", sin, tr)) / count[..., None]
        fv = (self.vec_filter(feats) * km)[:, :, None, :]
        sr, si = structure(self.vec_in(vd))                                  # (B,K,3,C)
        v_tr = back(sr * fv, si * fv)
        v_msg = self.vec_out(torch.sigmoid(self.vec_gate(xd))[:, :, None, :] * (v_dir + v_tr))

        x = x + self.scale * scalar[mask]
        vec = vec.clone()
        vec[:, :3] = vec[:, :3] + self.vec_scale * v_msg[mask]
        return x, vec
