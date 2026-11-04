"""Draw both supplied Section 3.3 models with the manuscript camera."""
from pathlib import Path
import numpy as np
import pyvista as pv

COLORS = ('#8AB6D6', '#91C8A0', '#E9C77B', '#CC9C93')
FACES = np.array([[0,3,2,1], [4,5,6,7], [0,1,5,4],
                  [1,2,6,5], [2,3,7,6], [3,0,4,7]])
# Stored tensor order: 00,10,01,11 on each ring; VTK uses cyclic rings.
VTK_ORDER = np.array([0, 1, 3, 2, 4, 5, 7, 6])
# Saved camera and display transform of manuscript Figure 8(c).
PAPER_CAMERA = (
    (0.5092060543734402, 0.28524129677747595, -1.5022251533907434),
    (0.5092060543734402, 0.28524129677747595, 0.14210728229617223),
    (0., -1., 0.),
)
PAPER_VIEW_ANGLE = 30.
PAPER_PARALLEL_SCALE = 0.5470746697261166


def render(source, output):
    source, output = Path(source), Path(output)
    with np.load(source, allow_pickle=False) as data:
        vertices = data['vertices'].copy()
        indices = data['cell_indices'].copy()
    if vertices.ndim != 3 or vertices.shape[1:] != (8, 3) or not len(vertices):
        raise ValueError('Expected finite cell vertices with shape (N, 8, 3)')
    if not np.isfinite(vertices).all():
        raise ValueError('Cell vertices contain non-finite coordinates')
    if indices.shape != (len(vertices), 3):
        raise ValueError('cell_indices must have shape (N, 3)')

    cells = np.arange(vertices.size // 3).reshape(-1, 8)[:, VTK_ORDER]
    grid = pv.UnstructuredGrid({pv.CellType.HEXAHEDRON: cells}, vertices.reshape(-1, 3))
    grid.cell_data['interval'] = indices[:, 2]

    # Remove coincident internal faces from the display copy. Cell-local points
    # remain distinct, and the source coordinates/cells are never changed.
    face_ids = cells[:, FACES].reshape(-1, 4)
    owners = np.repeat(np.arange(len(cells)), 6)
    groups = {}
    for number, ids in enumerate(face_ids):
        key = tuple(sorted(map(tuple, grid.points[ids])))
        groups.setdefault(key, []).append(number)
    keep = np.ones(len(face_ids), bool)
    for numbers in groups.values():
        if len(numbers) == 2:
            a, b = owners[numbers]
            if np.abs(indices[a] - indices[b]).sum() == 1:
                keep[numbers] = False
    faces = np.column_stack((np.full(keep.sum(), 4), face_ids[keep]))
    surface = pv.PolyData(grid.points, faces=faces.ravel())
    surface.cell_data['interval'] = grid.cell_data['interval'][owners[keep]]

    plotter = pv.Plotter(off_screen=True, window_size=(2400, 1600))
    plotter.set_background('white')
    from matplotlib.colors import ListedColormap
    plotter.add_mesh(surface, scalars='interval', cmap=ListedColormap(COLORS),
                    clim=(-.5, 3.5), show_scalar_bar=False, opacity=1.,
                    show_edges=True, edge_color='#52616D', line_width=.7,
                    smooth_shading=False, ambient=.55, diffuse=.45)
    legend = plotter.add_legend([(f'Interval {k+1}', c) for k, c in enumerate(COLORS)],
                               loc='lower right', size=(.14, .16), bcolor='white',
                               border=True, face='rectangle')
    legend.GetEntryTextProperty().SetColor(.15, .19, .22)
    plotter.set_scale(zscale=1., reset_camera=False)
    plotter.camera_position = PAPER_CAMERA
    plotter.camera.parallel_projection = False
    plotter.camera.view_angle = PAPER_VIEW_ANGLE
    plotter.camera.parallel_scale = PAPER_PARALLEL_SCALE
    plotter.reset_camera_clipping_range()
    output.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(output))
    plotter.close()
    print(f'Saved {output.name}: {len(cells)} cells')


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    for route in ('sequential', 'joint'):
        render(root/'application_results'/(route+'_model.npz'),
               root/'plots'/(route+'_model.png'))
    print('Model images saved to '+str(root/'plots'))
