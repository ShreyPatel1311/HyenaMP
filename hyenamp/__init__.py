"""HyenaMP: ViSNet with a mesh-free Hyena long-range layer (molecules and periodic crystals).

Modules
  neighbors.py              radius graphs: molecular (PyG) and periodic (minimum-image shell, differentiable vectors)
  graph_hyena.py            GraphHyenaLayer: all-pair implicit-kernel Hyena convolution for molecules
  periodic_graph_hyena.py   PeriodicGraphHyenaLayer: the same layer for crystals, convolution over the cell's
                            reciprocal lattice vectors (Ewald-style, no mesh, no real-space cutoff)
  model.py                  HyenaMP energy/force model on PyG's ViSNet layers (MIT)
  train.py                  energy + force trainer
"""
