"""Radius graphs in PyG's ViSNet convention: edge_index = [source j, target i], edge_vec = r_j - r_i, self-loops
included with zero length (as torch_geometric.nn.models.visnet.Distance with loop=True)."""
import itertools

import torch
from torch import Tensor


def molecular_graph(pos: Tensor, batch: Tensor, cutoff: float, max_num_neighbors: int = 32):
    from torch_cluster import radius_graph
    edge_index = radius_graph(pos, r=cutoff, batch=batch, loop=True, max_num_neighbors=max_num_neighbors)
    edge_vec = pos[edge_index[0]] - pos[edge_index[1]]
    return edge_index, edge_vec


_OFFSETS = torch.tensor(list(itertools.product((-1, 0, 1), repeat=3)), dtype=torch.float64)   # (27, 3)


def periodic_graph(pos: Tensor, cell: Tensor, batch: Tensor, cutoff: float):
    """All neighbours within `cutoff` over the 27 nearest cell images (exact while every cell height exceeds the
    cutoff, which is checked). No neighbour cap. Edge vectors keep the autograd path to `pos`.
    cell: (B, 3, 3), rows = lattice vectors."""
    vol = torch.linalg.det(cell).abs()
    for a in range(3):
        cross = torch.linalg.cross(cell[:, (a + 1) % 3], cell[:, (a + 2) % 3])
        height = vol / cross.norm(dim=-1)
        if bool((height <= cutoff).any()):
            raise ValueError(f"cell height {float(height.min()):.2f} A <= cutoff {cutoff} A: use a larger supercell")
    src, dst, shift = [], [], []
    with torch.no_grad():
        start = 0
        for b in range(cell.shape[0]):
            n = int((batch == b).sum())
            p = pos[start:start + n].detach().double()
            off = _OFFSETS.to(p.device) @ cell[b].double()                       # (27, 3)
            vec = p[None, None, :, :] + off[:, None, None, :] - p[None, :, None, :]   # [o, i, j] = r_j + o - r_i
            o, i, j = torch.nonzero(vec.norm(dim=-1) < cutoff, as_tuple=True)
            src.append(j + start); dst.append(i + start); shift.append(_OFFSETS.to(p.device)[o])
            start += n
        edge_index = torch.stack((torch.cat(src), torch.cat(dst)))
        shift = torch.cat(shift)
    eb = batch[edge_index[1]]
    edge_vec = pos[edge_index[0]] - pos[edge_index[1]] + torch.einsum("ex,exy->ey", shift.to(pos.dtype), cell[eb].to(pos.dtype))
    return edge_index, edge_vec


def reciprocal_vectors(cell: Tensor, k_max: float):
    """Reciprocal lattice vectors 0 < |k| <= k_max per structure, padded: (B, K, 3) and a mask (B, K)."""
    out = []
    with torch.no_grad():
        for c in cell.double():
            recip = 2 * torch.pi * torch.linalg.inv(c).T                         # rows b_i, a_i . b_j = 2 pi delta
            nmax = [int(k_max * float(c[i].norm()) / (2 * torch.pi)) + 1 for i in range(3)]
            grid = torch.stack(torch.meshgrid(*[torch.arange(-m, m + 1, device=c.device, dtype=c.dtype) for m in nmax],
                                              indexing="ij"), -1).reshape(-1, 3)
            k = grid @ recip
            kn = k.norm(dim=-1)
            out.append(k[(kn > 1e-8) & (kn <= k_max)])
    kmax_n = max(len(k) for k in out)
    kvec = cell.new_zeros(len(out), kmax_n, 3)
    mask = torch.zeros(len(out), kmax_n, dtype=torch.bool, device=cell.device)
    for b, k in enumerate(out):
        kvec[b, :len(k)] = k.to(cell.dtype); mask[b, :len(k)] = True
    return kvec, mask
