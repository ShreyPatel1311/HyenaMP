# Third-party code and data

- **ViSNet** — imported from PyTorch Geometric (`torch_geometric.nn.models.visnet`, MIT licence); not copied
  into this repository. Paper: Y. Wang et al., "Enhancing geometric representations for molecules with
  equivariant vector-scalar interactive message passing", Nature Communications 15, 313 (2024).
- **Hyena** — the operator design follows M. Poli et al., "Hyena Hierarchy: Towards Larger Convolutional Language
  Models", ICML 2023; no code is copied.
- **MD22** — downloaded at run time from quantum-machine.org (S. Chmiela et al., Science Advances 9, eadf0873,
  2023). The per-molecule cutoffs, batch sizes and loss weights in `md22/settings.py` are the values reported in
  the Neural P3M paper (Y. Wang et al., NeurIPS 2024); no Neural P3M code is included.
- **Iron-oxide DFT data** — Goddard group, Caltech; not distributed here.
