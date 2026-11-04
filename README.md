# Faulted pillar-grid joint optimization

Companion files for **Multi-Constraint Joint Optimization of Faulted Pillar
Grids for 3D Structural Modeling**.

This package contains the input data, associated code, and subsequent structural
modeling results accompanying the paper.

The scripts use NumPy, SciPy, PyTorch, PyVista and Matplotlib.

## Use the results or recalculate

Use Python 3.11 and install the dependencies:

```text
python -m pip install -r requirements.txt
```

The paper's sequential and joint pillar-grid results are included in `results/`.
To visualize the supplied results, run:

```text
python plot_results.py
python plot_model.py
```

To recalculate the pillar grids, run:

```text
python run.py
```

This replaces the skeleton results and statistics in `results/`. Run
`plot_results.py` again to visualize the recalculated results.

All three scripts run without arguments. Paths are resolved from the script
directory, so no path selection or configuration editing is needed. Calculation
uses the CPU.

| Script | Function | Output directory |
| --- | --- | --- |
| `run.py` | Run sequential and joint pillar-grid calculations; save results and comparison statistics | `results/` |
| `plot_results.py` | Read `results/`; plot faults, complete pillar grids and section classes | `plots/` |
| `plot_model.py` | Read structural-model result data; plot both models | `plots/` |

When `run.py` is executed, both routes use the same ordered fault-pillar indices supplied in
`inputs/topology.json`. These paths are prescribed inputs and remain unchanged
throughout calculation; F01 contains 43 pillars. Across all ten paths there are
368 unique fault pillars. The other 2,029 pillars are ordinary pillars: 192 on
the outer rim keep their original positions, and 1,837 have their displacements
determined by the harmonic system.

Fitting starts from the original regular-grid coordinates at those indices,
read from `inputs/grid.npz`. No previously fitted coordinates are used as the
initial geometry. Input validation and the first fitting evaluation check this.
Data support determines whether a fitting target can be updated; it does not
change the prescribed fault-pillar membership. A fault pillar without a
supported target retains its current coordinates for that round and remains
a prescribed boundary of the harmonic system. Paths are not trimmed on export.

Each route in `results/` contains `result.npz` and `report.json`, with the
skeleton arrays and their evaluation statistics. `comparison.json` and
`comparison.csv` summarize both routes. When recalculating, `run.py` evaluates
its results automatically and also records iterations, input checks and the
solver outcome in each report.

`plot_results.py` reads both saved results. It uses a common
perspective view and a twofold Z display scale, leaving numeric coordinates
unchanged. `plot_model.py` uses the perspective camera and unit Z display scale
of manuscript Figure 8(c). All cells are retained; coincident internal faces
are removed only from the display copy.

## Calculation files

| File | Purpose |
| --- | --- |
| `inputs.py` | Read and validate inputs; construct fixed local coordinates |
| `fault_fit.py` | Soft projection, target aggregation, cross-pillar smoothing, Q2 selection and bounded v fitting |
| `grid_response.py` | Horizontal IJ Laplacian, harmonic response and its transpose derivative |
| `joint_fit.py` | Fault candidates and complete-grid geometry feedback |
| `geometry.py` | Optimization penalties and continuous-section rechecking |
| `evaluate.py`, `evaluation_helpers.py` | Final point-to-surface RMS and section classification |

## Data and result fields

Coordinates are normalized `X,Y,Z`, with Z increasing downward. All indices
start at zero. The original pillar grid has shape `(51,47)`; each pillar has
three controls at along-pillar parameters 0, 1 and 2.

| File | Fields |
| --- | --- |
| `inputs/F01.npz` ... `inputs/F10.npz` | `points`: `(N,3)` interpretation samples; 1,950 points in total |
| `inputs/grid.npz` | `initial_controls`: `(51,47,3,3)`; `bounds`: `(2,3)`; `fixed_rim`: `(51,47)`; `shape`: `(2,)` |
| `inputs/topology.json` | Ordered `fault_paths` and the given geometric relationships |
| `results/<route>/result.npz` | `controls`: complete-grid coordinates; `Fxx_controls` and `Fxx_path`: each fault's finite controls and path; section-class arrays |
| `application_results/<route>_model.npz` | `vertices`: `(N,8,3)`; `cell_indices`: `(N,3)`; three section-problem flags |
| `manifest.json` | SHA256 checksums for the distributed files |

In skeleton results, `cell_class` has shape `(50,46)`:

| Code | Classification |
| --- | --- |
| 1 | Allowed: convex throughout |
| 2 | Allowed: includes noncrossing concavity, possibly also corner degeneration |
| 3 | Allowed: triangular degeneration only |
| 4 | Problem: boundary crossing without reversal |
| 5 | Problem: boundary crossing and reversal somewhere in the checked range |
| 6 | Problem: reversal without crossing |
| 7 | Problem: whole-section collapse |

The `parameter_*` and `height_*` arrays separately identify boundary crossing,
reversal and collapse in the two section families. Counts combine them by union.
Class 5 does not require both problems to occur in the same section. Associated
pillars are the unique corner pillars of problem cells.

To reconstruct a finite fault surface, join consecutive pillar rows using
triangles `(C[j,k],C[j+1,k],C[j+1,k+1])` and
`(C[j,k],C[j+1,k+1],C[j,k+1])`, for control segments `k=0,1`.
RMS pools sample-to-triangle distances across all ten faults.

In each application model, vertices 0--3 and 4--7 follow tensor order
`(0,0),(1,0),(0,1),(1,1)` on the upper and lower interfaces. VTK connectivity is
`[0,1,3,2,4,5,7,6]`. Keep cell-local node identities at faults. Both models
contain 4,352 cells. All data-complete cells are retained, including the two
sequential cells flagged for section problems.

## Supplied results

The supplied skeleton results correspond to the paper's 20-round experiments:

| Quantity | Sequential | Joint |
| --- | ---: | ---: |
| Point-to-surface RMS | 0.00105409 | 0.00123527 |
| Problem skeleton cells | 41 | 2 |
| Associated pillars | 118 | 6 |

`application_results/` contains the subsequent structural-model results, including
cell vertex coordinates, logical indices and section classifications, which
`plot_model.py` reads and visualizes.

| Supplied application-model check | Sequential | Joint |
| --- | ---: | ---: |
| Finite volume cells | 4352 | 4352 |
| Cells with section boundary crossing | 2 | 0 |
| Cells with overall section reversal | 0 | 0 |
| Cells with whole-section collapse | 0 | 0 |
| Common valid cells | 4352 | 4352 |
