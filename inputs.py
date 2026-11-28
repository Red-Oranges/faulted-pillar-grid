"""Read the supplied normalized data and keep paths/initial coordinates fixed."""
import hashlib
import json
from pathlib import Path
import numpy as np
from fault_fit import FitConfig


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=plain, allow_nan=False), encoding='utf8')


def load_npz(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k].copy() for k in a.files}


def forward(q, strike, normal):
    q = np.asarray(q)
    return np.stack((q[..., :2] @ strike, q[..., 2], q[..., :2] @ normal), axis=-1)


def inverse(q, strike, normal):
    q = np.asarray(q)
    return np.concatenate((q[..., :1]*strike + q[..., 2:]*normal, q[..., 1:2]), axis=-1)


def local_directions(points, initial):
    """PCA of height-detrended XY; orient the axes to the given pillar order.

    Only axis construction uses detrending. Actual coordinates undergo the
    same orthonormal rotation as in the archived paper experiment.
    """
    z = points[:, 2] - points[:, 2].mean()
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    denominator = float(z @ z)
    slope = (z @ xy)/denominator if denominator > 1e-20 else np.zeros(2)
    reference = points[:, :2] - z[:, None]*slope
    _, _, axes = np.linalg.svd(reference-reference.mean(axis=0), full_matrices=False)
    strike = axes[0]
    if strike[np.argmax(np.abs(strike))] < 0:
        strike = -strike
    normal = np.array([-strike[1], strike[0]])
    if (initial[-1, 1, :2]-initial[0, 1, :2]) @ strike < 0:
        strike, normal = -strike, -normal
    return strike, normal


def validate(q0, bounds, rim, topology):
    if q0.ndim != 4 or q0.shape[2:] != (3, 3) or not np.isfinite(q0).all():
        raise ValueError('initial_controls must be finite (I,J,3,3)')
    if bounds.shape != (2, 3) or np.any(bounds[1] <= bounds[0]):
        raise ValueError('bounds must be ordered (2,3)')
    if rim.shape != q0.shape[:2] or rim.dtype != np.bool_:
        raise ValueError('fixed_rim must be a boolean (I,J) array')
    if not (rim[0].all() and rim[-1].all() and rim[:, 0].all() and rim[:, -1].all()):
        raise ValueError('the complete outer rim must be fixed')
    if not np.all(np.diff(q0[..., 2], axis=2) > 0):
        raise ValueError('initial Z controls must strictly increase')
    owners = {}
    for name, path in topology['fault_paths'].items():
        p = np.asarray(path, dtype=int)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2:
            raise ValueError(name + ': expected at least two (I,J) indices')
        if (p < 0).any() or (p >= np.array(q0.shape[:2])).any():
            raise ValueError(name + ': index outside grid')
        if len(np.unique(p, axis=0)) != len(p) or not np.all(np.abs(np.diff(p, axis=0)).sum(1) == 1):
            raise ValueError(name + ': path must be unique and cardinally connected')
        for row, node in enumerate(p):
            owners.setdefault(tuple(node), []).append((name, row))
    declared = {tuple(r['node']): r for r in topology['memberships']}
    for node, items in owners.items():
        if len(items) > 1:
            r = declared.get(node)
            if r is None or dict(items) != r['rows'] or r['master_fault'] not in r['rows']:
                raise ValueError('inconsistent shared-node rows: ' + str(node))
    for name, entries in topology.get('route_waypoints', {}).items():
        nodes = set(map(tuple, topology['fault_paths'][name]))
        for e in entries:
            if any(tuple(e[k]) not in nodes for k in ('node','left','right')) or not 0 <= e['weight'] <= 1:
                raise ValueError('invalid prescribed waypoint relation')
    return dict(passed=True, prescribed_candidate_paths=True, path_counts={n:len(p) for n,p in topology['fault_paths'].items()},
                shared_nodes=len(declared), fixed_rim_pillars=int(rim.sum()))


def load_inputs(root, settings):
    root = Path(root)
    data = load_npz(root/'inputs/grid.npz')
    q0, bounds, rim = (data[k] for k in ('initial_controls','bounds','fixed_rim'))
    topology = json.loads((root/'inputs/topology.json').read_text(encoding='utf8'))
    checks = validate(q0, bounds, rim, topology)
    contexts = {}
    for name in sorted(topology['fault_paths']):
        path = np.asarray(topology['fault_paths'][name], int)
        points = load_npz(root/'inputs'/(name+'.npz'))['points']
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError(name + ': points must be finite (N,3)')
        initial = q0[tuple(path.T)].copy()
        strike, normal = local_directions(points, initial)
        local = forward(initial, strike, normal)
        centers = local.mean(axis=1)
        positions = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
        p = forward(points, strike, normal)
        config = FitConfig(distance_scale=settings['distance_scale'], temperature=settings['temperature'],
            cross_pillar_bandwidth=settings['cross_pillar_bandwidth_factor']*np.median(np.diff(positions)),
            pillar_positions=tuple(positions),
            v_bounds=(float(min(p[:, 2].min(),local[...,2].min())), float(max(p[:,2].max(),local[...,2].max()))),
            sigma_t=settings['sigma_t'], segment_balance_weight=settings['segment_balance_weight'],
            dedup_tolerance=1e-6 * max(1., float(np.ptp(local[..., 0])), float(np.ptp(local[..., 1]))),
            samples_per_pillar=settings['samples_per_pillar'], minimum_support=settings['minimum_support'])
        contexts[name] = dict(name=name, points=points, initial=initial, path=path,
                              strike=strike, normal=normal, config=config)
    checks['point_count'] = sum(len(c['points']) for c in contexts.values())
    checks['initial_fault_controls_from_regular_grid'] = all(np.array_equal(c['initial'],q0[tuple(c['path'].T)]) for c in contexts.values())
    return q0, bounds, rim, topology, contexts, checks


def input_hashes(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted((root/'inputs').iterdir()) if p.is_file()}
