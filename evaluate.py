"""Final fault-surface RMS, skeleton classes and two-route comparison."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
from inputs import write
from evaluation_helpers import classify_sweep, point_surface_squared_distances

FLAGS = ('boundary_crossing','orientation_reversed','whole_section_collapse',
         'has_concave_section','has_corner_degeneration')
CLASS_NAMES = {1:'allowed_convex',2:'allowed_concave',3:'allowed_triangular_only',
               4:'crossing_only',5:'crossing_and_reversed',6:'reversed_only',7:'whole_collapse'}


def fault_metrics(contexts, members):
    distances = {n: point_surface_squared_distances(c['points'], members[n]) for n,c in contexts.items()}
    return dict(point_surface_rms=float(np.sqrt(np.concatenate(list(distances.values())).mean())),
                fault_rms={n:float(np.sqrt(d.mean())) for n,d in distances.items()})


def classify_grid(q):
    shape = tuple(np.subtract(q.shape[:2], 1))
    modes = {mode:{k:np.zeros(shape,bool) for k in FLAGS} for mode in ('parameter','height')}
    for i,j in np.ndindex(shape):
        cell = q[[i,i+1,i+1,i], [j,j,j+1,j+1]]
        for s in (0,1):
            state = classify_sweep(cell[:,s,:2], cell[:,s+1,:2])
            for k in FLAGS: modes['parameter'][k][i,j] |= state[k]
        if np.all(np.diff(cell[:,:,2],axis=1) > 0):
            lo,hi = float(cell[:,0,2].max()),float(cell[:,-1,2].min())
            if hi >= lo:
                levels = np.unique(np.r_[lo,cell[:,:,2].ravel(),hi])
                levels = levels[(levels>=lo)&(levels<=hi)]
                points = [np.array([[np.interp(z,p[:,2],p[:,axis]) for axis in (0,1)] for p in cell]) for z in levels]
                pairs = [(points[0],points[0])] if len(points)==1 else zip(points[:-1],points[1:])
                for a,b in pairs:
                    state=classify_sweep(a,b)
                    for k in FLAGS:modes['height'][k][i,j] |= state[k]
    combined = {k:modes['parameter'][k]|modes['height'][k] for k in FLAGS}
    cross,reverse,collapse=(combined[k] for k in FLAGS[:3])
    problem=cross|reverse|collapse
    classes=np.ones(shape,np.uint8)
    classes[combined['has_corner_degeneration']]=3
    classes[combined['has_concave_section']]=2
    classes[cross&~reverse]=4
    classes[cross&reverse]=5
    classes[reverse&~cross]=6
    classes[collapse]=7
    ids=np.argwhere(problem)
    corners=ids[:,None,:]+np.array([[0,0],[1,0],[1,1],[0,1]])
    associated=np.unique(corners.reshape(-1,2),axis=0)
    arrays={'cell_class':classes, 'has_concave_section':combined['has_concave_section'],
            'has_corner_degeneration':combined['has_corner_degeneration']}
    for mode,values in modes.items():
        for k in FLAGS[:3]: arrays[mode+'_'+k]=values[k]
    report=dict(total_cells=int(np.prod(shape)),problem_cells=int(problem.sum()),
        problem_associated_pillars=len(associated),problem_indices=ids.tolist(),
        problem_counts={k:int(combined[k].sum()) for k in FLAGS[:3]},
        class_counts={name:int((classes==code).sum()) for code,name in CLASS_NAMES.items()},
        by_section={mode:{k:int(values[k].sum()) for k in FLAGS[:3]} for mode,values in modes.items()},
        scope='finite same-parameter and available common-height projected sections',
        tolerance=1e-10, tolerance_basis='each sweep XY span squared')
    return arrays,report


def compare(outputs):
    outputs=Path(outputs)
    rows=[]
    for route in ('sequential','joint'):
        path=outputs/route/'report.json'
        if not path.is_file():
            raise FileNotFoundError('Both routes must finish before comparison.')
        run=json.loads(path.read_text(encoding='utf8'))
        if run['status']!='completed':
            raise RuntimeError('Both routes must finish before comparison.')
        final=run['final_evaluation']; skeleton=final['skeleton']
        row=dict(route=route,point_surface_rms=final['point_surface_rms'],
                 total_cells=skeleton['total_cells'],**skeleton['class_counts'],
                 problem_cells=skeleton['problem_cells'],
                 problem_associated_pillars=skeleton['problem_associated_pillars'])
        rows.append(row)
    write(outputs/'comparison.json',dict(routes=rows))
    with (outputs/'comparison.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return rows
