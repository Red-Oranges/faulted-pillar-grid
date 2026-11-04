"""Exact horizontal-IJ harmonic response and its transpose derivative."""
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import splu

def pillar_laplacian(shape):
    """Use one IJ response for all three controls and all XYZ components.

    A regular reference grid is harmonic on this graph. Therefore positive
    graph weights preserve the coordinate bounds and ordered Z gaps of its
    fixed pillars. Connecting Q1 directly to Q2 in a displacement graph does
    not have that property: the regular Z reference is not harmonic there.
    """
    ids=np.arange(np.prod(shape)).reshape(shape)
    pairs=[]
    for axis in (0,1):
        a,b=[slice(None)]*3,[slice(None)]*3
        a[axis],b[axis]=slice(None,-1),slice(1,None)
        pairs.append(np.column_stack((ids[tuple(a)].ravel(),ids[tuple(b)].ravel())))
    edges=np.concatenate(pairs);rows=np.repeat(np.arange(len(edges)),2)
    incidence=sparse.coo_matrix((np.tile([-1.,1.],len(edges)),(rows,edges.ravel())),shape=(len(edges),ids.size)).tocsr()
    return (incidence.T@incidence).tocsr()


class _Response(torch.autograd.Function):
    @staticmethod
    def forward(ctx, known, response):
        values = known.detach().numpy()
        out = np.zeros((response.size, 3))
        out[response.known] = values
        out[response.ordinary] = response.factor.solve(-response.lok @ values)
        ctx.response = response
        return torch.from_numpy(out)

    @staticmethod
    def backward(ctx, gradient):
        r = ctx.response
        value = gradient.detach().numpy()
        answer = value[r.known] - r.lok.T @ r.factor.solve(value[r.ordinary], trans='T')
        return torch.from_numpy(np.asarray(answer)), None


class HarmonicResponse:
    def __init__(self, laplacian, known_mask):
        self.size = known_mask.size
        self.known = np.flatnonzero(known_mask)
        self.ordinary = np.flatnonzero(~known_mask)
        self.loo = laplacian[self.ordinary][:, self.ordinary].tocsc()
        self.lok = laplacian[self.ordinary][:, self.known].tocsr()
        self.factor = splu(self.loo)

    def __call__(self, known):
        return _Response.apply(known, self)

    def residual(self, delta):
        value = np.asarray(delta).reshape(-1, 3)
        return float(np.max(np.abs(self.loo @ value[self.ordinary] + self.lok @ value[self.known]), initial=0.))
