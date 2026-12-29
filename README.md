# HyenaMP — mesh-free Hyena long-range message passing

ViSNet (PyTorch Geometric, MIT) with a **mesh-free Graph Hyena** long-range layer after every message-passing
layer. Hyena's ingredients are carried from a 1-D sequence to an atomic point cloud, with no mesh and no cutoff:

- implicit long filter: the kernel is a small MLP of the interatomic distance (Gaussians plus slowly decaying
  1/(1+r) and exp(−r/10) tails);
- long convolution over **all** atom pairs, normalised by the atom count;
- data-dependent gating (order 2), with a diagonal skip;
- an equivariant vector channel (direction-weighted and transported l=1 messages) added to ViSNet's vectors;
- zero-initialised residual scales, so training starts from the local model.

| Variant | For | Long convolution |
|---|---|---|
| `GRAPH_HYENA` | molecules (MD22) | dense sum over all atom pairs, kernel K(r_ij) |
| `GRAPH_HYENA_PBC` | crystals (iron oxides) | the same sum over all periodic images, evaluated exactly over the cell's reciprocal lattice vectors (0 < \|k\| ≤ k_max) with a learned filter K̂(\|k\|): periodic, translation invariant, exactly rotation equivariant |
| `NONE` | control | plain ViSNet, local only |

## Layout

```
hyenamp/
  graph_hyena.py            GraphHyenaLayer (molecules)
  periodic_graph_hyena.py   PeriodicGraphHyenaLayer (crystals, reciprocal-lattice convolution)
  neighbors.py              molecular and periodic radius graphs, reciprocal lattice vectors
  model.py                  HyenaMP energy/force model on PyG's ViSNet layers
  train.py                  energy + force trainer (AdamW, warm-up, ReduceLROnPlateau, early stopping)
  test_hyenamp.py           unit checks: forces = −dE/dx, rotation/translation/lattice-vector/permutation,
                            supercell extensivity, long-range layer active
md22/                       settings.py, make_split.py, prepare_md22.py (download + standard split)
feox/                       prepare.py: VASP outputs -> dataset for the iron-oxide study  [work in progress]
```

## Quick start

```bash
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
python -m hyenamp.test_hyenamp
python md22/prepare_md22.py buckyball-catcher        # prints the matching training command
python -m hyenamp.train --model GRAPH_HYENA --data data/md22/buckyball-catcher.pt --out runs/md22/buckyball-catcher \
    --cutoff 4.0 --batch 1 --eval-batch 1 --energy-weight 0.005
```

Training needs a CUDA GPU. Re-running a command resumes from its last checkpoint.

## Status

- **MD22:** the study's Graph Hyena runs (full standard split, three seeds) used the same layer inside a
  different training framework. This standalone reimplementation has not yet been re-run, so it carries no
  reference numbers; they will be added once re-validated.
- **Iron oxides (work in progress):** DFT labels (Goddard group, Caltech) are not yet available and are not
  public. The pipeline compares `NONE` against `GRAPH_HYENA_PBC` with identical settings; it has not been run.

## Licence

MIT (see `LICENSE`). Third-party components: `THIRD_PARTY.md`.
