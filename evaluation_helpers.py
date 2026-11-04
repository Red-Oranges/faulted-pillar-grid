"""Finite-triangle distances and continuous section classification helpers."""
import numpy as np
from geometry import cross
TOL = 1e-10

def coefficients(values):
    a,b,c=values
    quadratic=2*(c+a-2*b)
    return np.array([a,c-a-quadratic,quadratic])


def roots(c,tol=1.e-12):
    c=np.asarray(c)
    scale=max(float(np.abs(c).max()),1.e-30)
    if abs(c[2])<=tol*scale:
        return [] if abs(c[1])<=tol*scale else [-c[0]/c[1]]
    disc=c[1]**2-4*c[2]*c[0]
    if disc < -tol*scale**2:return []
    d=np.sqrt(max(disc,0.))
    return [(-c[1]-d)/(2*c[2]),(-c[1]+d)/(2*c[2])]


def minimum(c):
    at=[0.,1.]
    if c[2]>0 and 0 < -c[1]/(2*c[2]) < 1:
        at.append(-c[1]/(2*c[2]))
    return min(c[0]+t*c[1]+t*t*c[2] for t in at)


def review_sweep(a,b,tol=1.e-10):
    """Classify a linear 2-D quadrilateral family over the complete [0,1]."""
    scale=max(float(np.ptp(np.concatenate((a,b)),axis=0).max()),1.e-12)
    origin=a[0].copy();a=(a-origin)/scale;b=(b-origin)/scale
    samples=np.stack([a,(a+b)/2,b])
    nxt=np.roll(samples,-1,axis=1);prev=np.roll(samples,1,axis=1)
    area=coefficients(cross(samples,nxt).sum(axis=1)/2)
    turns=coefficients(cross(nxt-samples,prev-samples))
    turn_min=np.array([minimum(turns[:,j]) for j in range(4)])
    concave=bool((turn_min < -tol).any())
    degenerate=bool(minimum(area)<=tol)
    for j in range(4):
        candidates=roots(turns[:,j])
        degenerate |= any(-tol<=r<=1+tol for r in candidates)
        degenerate |= bool(np.abs(turns[:,j]).max()<=tol)
    crossing=False
    for i,j,k,l in [(0,1,2,3),(1,2,3,0)]:
        e=samples[:,j]-samples[:,i];f=samples[:,l]-samples[:,k]
        terms=np.stack((cross(e,samples[:,k]-samples[:,i]),cross(e,samples[:,l]-samples[:,i]),
                        cross(f,samples[:,i]-samples[:,k]),cross(f,samples[:,j]-samples[:,k])),axis=1)
        pol=coefficients(terms)
        critical=[0.,1.]
        for m in range(4):critical.extend(r for r in roots(pol[:,m]) if 0<r<1)
        critical=np.array(sorted(set(critical)))
        at=np.r_[critical,(critical[:-1]+critical[1:])/2]
        v=pol[0]+at[:,None]*pol[1]+at[:,None]**2*pol[2]
        opposite=lambda u,v:((u>tol)&(v < -tol))|((u < -tol)&(v>tol))
        crossing |= bool((opposite(v[:,0],v[:,1])&opposite(v[:,2],v[:,3])).any())
    return dict(crossing=crossing,reversed=minimum(area)<-tol,concave=concave,degenerate=degenerate)


def polynomial_range(c):
    locations = [0., 1.]
    if abs(c[2]) > 1.e-30:
        x = -c[1] / (2*c[2])
        if 0 < x < 1:
            locations.append(float(x))
    values = np.polynomial.polynomial.polyval(locations, c)
    return float(values.min()), float(values.max())


def classify_sweep(a, b):
    state = review_sweep(a, b, tol=TOL)
    scale = max(float(np.ptp(np.concatenate((a, b)), axis=0).max()), 1.e-12)
    origin = a[0]
    a, b = (a-origin)/scale, (b-origin)/scale
    samples = np.stack((a, (a+b)/2, b))
    area = coefficients(cross(samples, np.roll(samples, -1, axis=1)).sum(1)/2)
    lo, hi = polynomial_range(area)
    # A zero corner turn is allowed. Zero total oriented area is a different test.
    turns = coefficients(cross(np.roll(samples, -1, axis=1)-samples,
                               np.roll(samples, 1, axis=1)-samples))
    candidates = [0., .5, 1.]
    candidates.extend(float(x) for x in roots(area) if 0 < x < 1)
    if abs(area[2]) > 1.e-30:
        x = -area[1]/(2*area[2])
        if 0 < x < 1:
            candidates.append(float(x))
    for j in range(4):
        candidates.extend(float(x) for x in roots(turns[:,j]) if 0 < x < 1)
    collapse = False
    if lo <= TOL and hi >= -TOL:
        for t in candidates:
            if abs(np.polynomial.polynomial.polyval(t, area)) <= TOL:
                polygon = (1-t)*a+t*b
                # A crossing bow-tie may have zero signed area by cancellation;
                # it remains an edge-crossing shape, not a collapsed section.
                collapse |= not review_sweep(polygon, polygon, tol=TOL)['crossing']
    corner_zero = any(polynomial_range(turns[:, j])[0] <= TOL
                      and polynomial_range(turns[:, j])[1] >= -TOL
                      for j in range(4))
    return dict(boundary_crossing=bool(state['crossing']),
                orientation_reversed=bool(state['reversed']),
                whole_section_collapse=bool(collapse),
                has_concave_section=bool(state['concave']),
                has_corner_degeneration=bool(corner_zero))


def point_surface_squared_distances(points, controls):
    # Independently evaluate distances to finite triangles using analytic plane
    # projection inside each triangle and segment distances along its edges.
    triangles = []
    for row in range(len(controls) - 1):
        for k in (0, 1):
            triangles.extend([
                [controls[row, k], controls[row + 1, k], controls[row + 1, k + 1]],
                [controls[row, k], controls[row + 1, k + 1], controls[row, k + 1]],
            ])
    triangles = np.asarray(triangles)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    ap = points[:, None, :] - a
    d00, d01, d11 = (np.sum(ab * ab, -1), np.sum(ab * ac, -1), np.sum(ac * ac, -1))
    d20, d21 = np.sum(ap * ab, -1), np.sum(ap * ac, -1)
    denominator = d00 * d11 - d01 * d01
    v = np.divide(d11 * d20 - d01 * d21, denominator,
                  out=np.zeros_like(d20), where=denominator > 0)
    w = np.divide(d00 * d21 - d01 * d20, denominator,
                  out=np.zeros_like(d20), where=denominator > 0)
    normal = np.cross(ab, ac)
    n2 = np.sum(normal * normal, -1)
    squared = np.divide(np.sum(ap * normal, -1) ** 2, n2,
                        out=np.full_like(d20, np.inf), where=n2 > 0)
    inside = (denominator > 0) & (v >= 0) & (w >= 0) & (v + w <= 1)
    squared = np.where(inside, squared, np.inf)
    for first, last in ((a, b), (b, c), (c, a)):
        edge, offset = last - first, points[:, None, :] - first
        length2 = np.sum(edge * edge, -1)
        t = np.divide(np.sum(offset * edge, -1), length2,
                      out=np.zeros_like(d20), where=length2 > 0)
        t = np.clip(t, 0, 1)
        edge_squared = np.sum((offset - t[..., None] * edge) ** 2, -1)
        squared = np.minimum(squared, edge_squared)
    return np.min(squared, axis=1)
