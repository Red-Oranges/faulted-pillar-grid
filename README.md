# Faulted pillar-grid joint optimization

Companion files for **Multi-Constraint Joint Optimization of Faulted Pillar
Grids for 3D Structural Modeling**.

This package contains the processed input data, associated code, and subsequent
structural-modeling results accompanying the paper. Input data include interpreted
fault points, both seismic-horizon surfaces, the initial pillar grid, and topology.
See [DATA_README.md](DATA_README.md) for data fields, coordinate conventions,
reading examples, and the companion-dataset citation.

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

Both routes start from the regular-grid coordinates in `inputs/grid.npz` at the
ordered candidate indices in `inputs/topology.json`. The ten paths cover 368
distinct candidate pillars, including 43 on F01. The 192 outer boundary pillars
stay fixed.

Each round, a candidate row participates in fault fitting when its target curve
can be fitted and the row survives the end-pillar duplicate check. A shared
pillar can receive support from any of its faults. Prescribed contact and
waypoint nodes keep their geometric roles. Other path nodes without support
act as ordinary pillars for that round. The solver carries their grid positions
into the next fit and rebuilds the harmonic system when its prescribed nodes
change. Both routes use these rules. The sequential route solves the ordinary
pillar displacements after the final fault fit. The joint route includes their
response in every candidate evaluation.

The exported finite fault surface spans the first to the last supported or
protected node in path order. The complete grid retains all 2,397 pillars.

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
three control points at along-pillar parameters 0, 1 and 2.

| File | Fields |
| --- | --- |
| `inputs/F01.npz` ... `inputs/F10.npz` | `points`: `(N,3)` interpretation samples; 1,950 points in total |
| `inputs/H01.npz`, `inputs/H02.npz` | Top and base input horizons: `points`, `triangles`, and `survey_ij`; see [DATA_README.md](DATA_README.md) |
| `inputs/grid.npz` | `initial_controls`: `(51,47,3,3)`; `bounds`: `(2,3)`; `fixed_rim`: `(51,47)`; `shape`: `(2,)` |
| `inputs/topology.json` | Ordered `fault_paths` and the given geometric relationships |
| `results/<route>/result.npz` | `controls`: complete grid. `Fxx_controls` and `Fxx_path`: control points and indices in candidate order. Recalculated results include `Fxx_effective_rows` for the finite surface. Also contains section-class arrays. |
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

To reconstruct a finite fault surface, select `Fxx_effective_rows` before
joining consecutive rows. For the supplied archives, the route report gives the
half-open `effective_row_ranges` for paths with trimmed ends. All other paths
use their full extent. `plot_results.py` handles both formats. Join rows using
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
cell vertex coordinates, logical indices and section classifications.
`run.py` recalculates the pillar grids. `plot_model.py` reads and visualizes the
supplied volume models.

| Supplied application-model check | Sequential | Joint |
| --- | ---: | ---: |
| Finite volume cells | 4352 | 4352 |
| Cells with section boundary crossing | 2 | 0 |
| Cells with overall section reversal | 0 | 0 |
| Cells with whole-section collapse | 0 | 0 |
| Common valid cells | 4352 | 4352 |
