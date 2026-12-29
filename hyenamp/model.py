"""HyenaMP energy/force model: PyG's ViSNet layers (torch_geometric.nn.models.visnet, MIT) with a mesh-free Hyena
long-range layer after every ViSNet message-passing layer.

    long_type  None              plain ViSNet (local only; kept as an ablation switch)
               "GRAPH_HYENA"     molecules: all-pair GraphHyenaLayer
               "GRAPH_HYENA_PBC" crystals: PeriodicGraphHyenaLayer (reciprocal-lattice convolution)

Per layer: x, vec <- x + dx, vec + dvec (ViS_MP), then x, vec <- HyenaLayer(x, vec, ...), the order of the study
runs. Readout: EquivariantScalar per atom, summed. Energy E = e_ref(composition) + scale * sum_i o_i and forces
F = -dE/dpos (autograd); e_ref and scale are buffers set from the training set (train.py).
Crystals use the periodic radius graph (all neighbours within the cutoff, no cap); molecules PyG's radius graph
with at most `max_num_neighbors` neighbours, as in the study.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch.autograd import grad
from torch_geometric.nn.models.visnet import EquivariantScalar, ViSNetBlock
from torch_geometric.utils import scatter

from .graph_hyena import GraphHyenaLayer
from .neighbors import molecular_graph, periodic_graph, reciprocal_vectors
from .periodic_graph_hyena import PeriodicGraphHyenaLayer

LONG_TYPES = (None, "GRAPH_HYENA", "GRAPH_HYENA_PBC")


class HyenaMP(nn.Module):
    def __init__(self, long_type: str | None = "GRAPH_HYENA", cutoff: float = 5.0, max_num_neighbors: int = 32,
                 hidden_channels: int = 128, num_layers: int = 6, num_rbf: int = 32, num_heads: int = 8,
                 max_z: int = 100, k_max: float = 2.5, n_elements: int = 100):
        super().__init__()
        assert long_type in LONG_TYPES, long_type
        self.long_type, self.cutoff, self.max_num_neighbors, self.k_max = long_type, cutoff, max_num_neighbors, k_max
        self.periodic = long_type == "GRAPH_HYENA_PBC"
        self.rep = ViSNetBlock(lmax=1, num_heads=num_heads, num_layers=num_layers, hidden_channels=hidden_channels,
                               num_rbf=num_rbf, max_z=max_z, cutoff=cutoff, max_num_neighbors=max_num_neighbors)
        if long_type == "GRAPH_HYENA":
            self.long = nn.ModuleList(GraphHyenaLayer(hidden_channels) for _ in range(num_layers))
        elif long_type == "GRAPH_HYENA_PBC":
            self.long = nn.ModuleList(PeriodicGraphHyenaLayer(hidden_channels, k_max=k_max) for _ in range(num_layers))
        else:
            self.long = None
        self.head = EquivariantScalar(hidden_channels)
        self.register_buffer("e_ref", torch.zeros(n_elements, dtype=torch.float64))   # per-element energy
        self.register_buffer("scale", torch.ones((), dtype=torch.float64))

    def forward(self, z: Tensor, pos: Tensor, batch: Tensor, cell: Tensor | None = None):
        pos = pos.requires_grad_(True) if not pos.requires_grad else pos
        r = self.rep
        crystal = cell is not None
        if crystal:
            edge_index, edge_vec = periodic_graph(pos, cell, batch, self.cutoff)
        else:
            edge_index, edge_vec = molecular_graph(pos, batch, self.cutoff, self.max_num_neighbors)
        loop = edge_index[0] == edge_index[1]
        safe = torch.where(loop[:, None], torch.ones_like(edge_vec), edge_vec)       # no NaN gradient at r = 0
        edge_weight = torch.where(loop, torch.zeros_like(edge_vec[:, 0]), safe.norm(dim=-1))
        if crystal and bool((loop & (edge_weight > 1e-6)).any()):
            raise ValueError("an atom neighbours its own image: cell too small for this cutoff")
        x = r.embedding(z)
        edge_attr = r.distance_expansion(edge_weight)
        unit = torch.where(loop[:, None], edge_vec, edge_vec / edge_weight.clamp_min(1e-9)[:, None])
        edge_vec_sh = r.sphere(unit)
        x = r.neighbor_embedding(z, x, edge_index, edge_weight, edge_attr)
        vec = torch.zeros(x.size(0), 3, x.size(1), dtype=x.dtype, device=x.device)
        edge_attr = r.edge_embedding(edge_index, edge_attr, x)
        kspace = reciprocal_vectors(cell, self.k_max) if (crystal and self.periodic) else None
        for n, layer in enumerate(r.vis_mp_layers):
            dx, dvec, dedge = layer(x, vec, edge_index, edge_weight, edge_attr, edge_vec_sh)
            x, vec = x + dx, vec + dvec
            if dedge is not None:
                edge_attr = edge_attr + dedge
            if self.long is not None:
                if self.periodic:
                    x, vec = self.long[n](x, vec, pos, batch, cell, kspace)
                else:
                    x, vec = self.long[n](x, vec, pos, batch)
        x, vec = r.out_norm(x), r.vec_out_norm(vec)
        o = self.head.pre_reduce(x, vec).view(-1)
        energy = scatter(o, batch, dim=0, reduce="sum").double() * self.scale \
            + scatter(self.e_ref[z], batch, dim=0, reduce="sum")
        forces = -grad(energy.sum(), pos, create_graph=self.training, retain_graph=self.training)[0]
        return energy, forces
