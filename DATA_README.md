# Companion data

Data version: **2026-11-29**.

These files accompany *Multi-Constraint Joint Optimization of Faulted Pillar
Grids for 3D Structural Modeling*. Fault and horizon inputs are processed,
normalized interpretation data. Fault points originate from manual interpretation
of seismic sections. H01 and H02 are the input horizon surfaces used in the paper,
before pillar intersection and fault-side correction.

## Files

| Location | Contents |
| --- | --- |
| `inputs/F01.npz`–`inputs/F10.npz` | `points`: 1,950 interpreted fault points in total |
| `inputs/H01.npz` | Top input horizon: 74,656 points and 147,846 triangles |
| `inputs/H02.npz` | Base input horizon: 73,734 points and 146,008 triangles |
| `inputs/grid.npz` | Original regular pillar grid, bounds, and fixed-boundary mask |
| `inputs/topology.json` | Ordered fault paths and prescribed contact relationships |
| `results/` | Sequential and joint pillar-grid coordinates and evaluation statistics |
| `application_results/` | Sequential and joint stratigraphic-cell coordinates, logical indices, and section-defect flags |

All inputs share normalized X, Y, Z coordinates; X and Y are horizontal, and Z
increases downward. Coordinates are dimensionless. Display exaggeration is not
applied to stored coordinates. Array indices start at zero.

## Horizon arrays

Both horizon files can be loaded with NumPy using `allow_pickle=False`.

| Field | Shape and type | Meaning |
| --- | --- | --- |
| `points` | `(N, 3)`, float64 | Normalized X, Y, Z coordinates |
| `triangles` | `(M, 3)`, int64 | Triangle vertex indices into this file's `points` |
| `survey_ij` | `(N, 2)`, int64 | Sampling-grid indices used to match locations between horizons |

H01 is used as the top input and H02 as the base input in the modeling workflow.
Their coverage differs. Match sampling locations by `survey_ij`, rather than by
array row number; these indices are distinct from pillar-grid logical indices.
Local input horizon-order crossings are retained, as in the paper's input data.

```python
from pathlib import Path
import numpy as np

root = Path('.')  # repository directory
with np.load(root / 'inputs' / 'H01.npz', allow_pickle=False) as data:
    points = data['points'].copy()
    triangles = data['triangles'].copy()
    sampling_indices = data['survey_ij'].copy()

triangle_vertices = points[triangles]  # shape (M, 3, 3)
```

`run.py` computes the pillar grids from fault points, the initial grid, and
topology. The supplied horizons are inputs to the subsequent structural-modeling
stage. Its resulting volume models are distributed in `application_results/` and
displayed by `plot_model.py`. Adding the horizon files does not change the inputs
used by the pillar-grid solver.

## Citation and version

Red-Oranges, 2026. [dataset] Companion data for *Multi-Constraint Joint
Optimization of Faulted Pillar Grids for 3D Structural Modeling*. GitHub.
Data version 2026-11-29.
https://github.com/Red-Oranges/faulted-pillar-grid

An editable reference is supplied in [CITATION.bib](CITATION.bib). The date names
this data snapshot; file checksums are recorded in `manifest.json`.
