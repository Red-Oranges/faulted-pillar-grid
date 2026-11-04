"""Section penalties and continuous witness search used by the paper run.

The optimization penalizes proper edge crossing, negative oriented area,
vertical-order violations and box violations. It does not add a positive area
floor. Whole-section collapse is separately reported by evaluate.py.
"""
from __future__ import annotations
import numpy as np
import torch

def cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def cell_nodes(shape):
    ids = np.arange(np.prod(shape)).reshape(shape)
    return np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), -1).reshape(-1, 4)


def _coeff(v):
    return np.stack((v[:, 0], 4*v[:, 1]-3*v[:, 0]-v[:, 2],
                     2*(v[:, 0]+v[:, 2]-2*v[:, 1])), -1)


def sweep(a, b, area_scale, tol=1e-9):
    """Vectorized exact crossing/area review of linear polygon families."""
    p = np.stack((a, (a+b)/2, b), 1)
    nxt, prev = np.roll(p, -1, 2), np.roll(p, 1, 2)
    ac = _coeff(cross(p, nxt).sum(-1)/2/area_scale)
    at = np.zeros(len(a))
    convex = ac[:, 2] > 1e-16
    at[convex] = np.clip(-ac[convex, 1]/(2*ac[convex, 2]), 0, 1)
    av = ac[:, 0]+at*ac[:, 1]+at*at*ac[:, 2]
    end = ac.sum(-1)
    choose = end < av
    av[choose], at[choose] = end[choose], 1
    tc = _coeff(cross(nxt-p, prev-p)/area_scale)
    tt = np.divide(-tc[..., 1], 2*tc[..., 2], out=np.zeros(tc.shape[:2]), where=tc[..., 2] > 1e-16)
    tt = np.clip(tt, 0, 1)
    tv = tc[..., 0]+tt*tc[..., 1]+tt**2*tc[..., 2]
    tv = np.minimum(tv, tc.sum(-1))
    concave = (tv < -tol).any(-1)
    crossing = np.zeros(len(a), bool)
    cross_at = np.zeros(len(a))
    for i, j, k, l in ((0, 1, 2, 3), (1, 2, 3, 0)):
        e, f = p[:, :, j]-p[:, :, i], p[:, :, l]-p[:, :, k]
        o = np.stack((cross(e, p[:, :, k]-p[:, :, i]), cross(e, p[:, :, l]-p[:, :, i]),
                      cross(f, p[:, :, i]-p[:, :, k]), cross(f, p[:, :, j]-p[:, :, k])), -1)/area_scale
        c = _coeff(o)
        aa, bb, cc = c[..., 2], c[..., 1], c[..., 0]
        disc = bb*bb-4*aa*cc
        square = np.sqrt(np.maximum(disc, 0))
        quadratic = (np.abs(aa) > 1e-14) & (disc >= 0)
        linear = (np.abs(aa) <= 1e-14) & (np.abs(bb) > 1e-14)
        r1 = np.divide(-bb-square, 2*aa, out=np.full_like(aa, np.nan), where=quadratic)
        r2 = np.divide(-bb+square, 2*aa, out=np.full_like(aa, np.nan), where=quadratic)
        r1[linear] = -cc[linear]/bb[linear]
        roots = np.concatenate((np.zeros((len(a), 1)), np.ones((len(a), 1)), r1, r2), 1)
        roots = np.where((roots >= 0) & (roots <= 1), roots, 1.)
        roots.sort(axis=1)
        query = np.concatenate((roots, (roots[:, :-1]+roots[:, 1:])/2), 1)
        vals = c[:, None, :, 0]+query[:, :, None]*c[:, None, :, 1]+query[:, :, None]**2*c[:, None, :, 2]
        opposite = lambda x, y: ((x > tol) & (y < -tol)) | ((x < -tol) & (y > tol))
        hit = opposite(vals[..., 0], vals[..., 1]) & opposite(vals[..., 2], vals[..., 3])
        new = hit.any(1) & ~crossing
        cross_at[new] = query[new, hit[new].argmax(1)]
        crossing |= hit.any(1)
    return dict(crossing=crossing, reversed=av < -tol, minimum_area=av,
                area_at=at, cross_at=cross_at, concave=concave)


def numpy_xy_z(q, z):
    """q: (cell,4,3,3); z: (cell,query)."""
    seg = (z[:, :, None] > q[:, None, :, 1, 2]).astype(int)
    base = np.broadcast_to(q[:, None], (len(q), z.shape[1], 4, 3, 3))
    p0 = np.take_along_axis(base, seg[..., None, None], axis=3)[..., 0, :]
    p1 = np.take_along_axis(base, (seg+1)[..., None, None], axis=3)[..., 0, :]
    t = (z[:, :, None]-p0[..., 2])/np.maximum(p1[..., 2]-p0[..., 2], 1e-12)
    return p0[..., :2]+t[..., None]*(p1[..., :2]-p0[..., :2])


def audit(q, bounds, *, tol=1e-8):
    nodes = cell_nodes(q.shape[:2]); c = q.reshape(-1, 3, 3)[nodes]
    area = np.prod(np.ptp(bounds, axis=0)[:2]/(np.asarray(q.shape[:2])-1))
    bad_cross = np.zeros(len(c), bool); bad_reverse = bad_cross.copy(); concave = bad_cross.copy()
    minimum = np.inf; witnesses = []
    for s in (0, 1):
        r = sweep(c[:, :, s, :2], c[:, :, s+1, :2], area, tol)
        bad_cross |= r['crossing']; bad_reverse |= r['reversed']; concave |= r['concave']
        minimum = min(minimum, float(r['minimum_area'].min()))
        for idx in np.flatnonzero(r['crossing'] | r['reversed']):
            pos = r['cross_at'][idx] if r['crossing'][idx] else r['area_at'][idx]
            witnesses.append(('parameter', int(idx), float(s+pos)))
    if np.diff(q[..., 2], axis=2).min() > 0:
        lo, hi = c[:, :, 0, 2].max(1), c[:, :, 2, 2].min(1)
        knots = np.sort(c[..., 2].reshape(len(c), -1), axis=1)
        knots = np.minimum(np.maximum(knots, lo[:, None]), hi[:, None])
        left, right = knots[:, :-1], knots[:, 1:]
        eligible = (right-left > 1e-12) & (hi[:, None] > lo[:, None])
        aa, bb = numpy_xy_z(c, left), numpy_xy_z(c, right)
        rr = sweep(aa.reshape(-1, 4, 2), bb.reshape(-1, 4, 2), area, tol)
        for key in ('crossing', 'reversed', 'concave'):
            rr[key] = rr[key].reshape(left.shape) & eligible
        bad_cross |= rr['crossing'].any(1); bad_reverse |= rr['reversed'].any(1); concave |= rr['concave'].any(1)
        ma = rr['minimum_area'].reshape(left.shape)
        if eligible.any(): minimum = min(minimum, float(ma[eligible].min()))
        for idx, slab in zip(*np.nonzero(rr['crossing'] | rr['reversed'])):
            key = 'cross_at' if rr['crossing'][idx, slab] else 'area_at'
            t = rr[key].reshape(left.shape)[idx, slab]
            witnesses.append(('height', int(idx), float(left[idx, slab]+t*(right[idx, slab]-left[idx, slab]))))
    outside = np.any((q < bounds[0]-1e-9) | (q > bounds[1]+1e-9), axis=-1)
    gap = float(np.diff(q[..., 2], axis=2).min())
    bad = bad_cross | bad_reverse
    cells = np.column_stack(np.unravel_index(np.flatnonzero(bad), np.subtract(q.shape[:2], 1))).tolist()
    return dict(feasible=bool(not bad.any() and not outside.any() and gap > 0),
                minimum_z_gap=gap, outside=float(max(np.max(bounds[0]-q), np.max(q-bounds[1]), 0.)),
                outside_controls=int(outside.sum()), minimum_constraint=minimum,
                invalid_cells=cells, crossing_cells=int(bad_cross.sum()), reversed_cells=int(bad_reverse.sum()),
                concave_cells=int(concave.sum()), scope='continuous finite same-parameter and common-height sections; concavity/collapse allowed',
                witnesses=witnesses)


def polygon_penalty(xy, area):
    nxt = torch.roll(xy, -1, dims=-2)
    signed = cross(xy, nxt).sum(-1)/2/area
    reversal = torch.relu(-signed)
    severity = torch.zeros_like(reversal)
    for i, j, k, l in ((0, 1, 2, 3), (1, 2, 3, 0)):
        e, f = xy[..., j, :]-xy[..., i, :], xy[..., l, :]-xy[..., k, :]
        o1, o2 = cross(e, xy[..., k, :]-xy[..., i, :])/area, cross(e, xy[..., l, :]-xy[..., i, :])/area
        o3, o4 = cross(f, xy[..., i, :]-xy[..., k, :])/area, cross(f, xy[..., j, :]-xy[..., k, :])/area
        opp = lambda a, b: torch.maximum(torch.minimum(a, -b), torch.minimum(-a, b))
        severity = torch.maximum(severity, torch.relu(torch.minimum(opp(o1, o2), opp(o3, o4))))
    return reversal.square(), severity.square()


def torch_xy_z(q, z):
    q0, q1, q2 = q[:, None, :, 0], q[:, None, :, 1], q[:, None, :, 2]
    upper = z[:, :, None] > q1[..., 2]
    p0, p1 = torch.where(upper[..., None], q1, q0), torch.where(upper[..., None], q2, q1)
    frac = (z[:, :, None]-p0[..., 2])/torch.clamp(p1[..., 2]-p0[..., 2], min=1e-8)
    return p0[..., :2]+frac[..., None]*(p1[..., :2]-p0[..., :2])
