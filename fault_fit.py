"""Fault fitting along ordered paths with data-dependent pillar support.

Internal arrays use local coordinate order (u,z,v). These functions are helper
code for run.py, not a separately packaged or supported general-purpose API.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import lsq_linear, minimize_scalar
from scipy.sparse import coo_matrix
from scipy.special import logsumexp

@dataclass(frozen=True)
class FitConfig:
    distance_scale: float
    temperature: float
    cross_pillar_bandwidth: float
    pillar_positions: tuple
    v_bounds: tuple
    sigma_t: float = .15
    segment_balance_weight: float = 1.
    segment_balance_epsilon: float = 1e-12
    minimum_support: float = 1e-12
    samples_per_pillar: int = 65
    middle_search_points: int = 2049
    middle_margin: float = 1e-4
    middle_xatol: float = 1e-11
    weight_cutoff: float = 1e-12
    aggregate_batch_size: int = 8
    dedup_tolerance: float = 1e-6
    dedup_overlap: float = .98

@dataclass
class Projection:
    """Finite-segment parameters and soft responsibilities, each (N,J,2)."""

    fraction: np.ndarray
    log_weights: np.ndarray

    @property
    def weights(self):
        return np.exp(self.log_weights)

    @property
    def global_t(self):
        return self.fraction + np.arange(2)


@dataclass
class Aggregation:
    """Targets (J,R,3), with NaN at unsupported queries and zero weights there.

    support is the sum BEFORE query normalization; valid uses minimum_support.
    """

    curves: np.ndarray
    sample_t: np.ndarray
    support: np.ndarray
    valid: np.ndarray


@dataclass
class CrossPillarFit:
    """Smoothed target curves and their unchanged data-support mask."""

    curves: np.ndarray
    valid: np.ndarray


@dataclass
class CurveFit:
    """Three selected controls, or the retained unsupported input pillar."""

    controls: np.ndarray
    updated: bool = True


@dataclass
class VSolveResult:
    """v-only least-squares controls and solver outcome."""

    controls: np.ndarray
    success: bool
    message: str


def _points(points):
    a = np.asarray(points, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or len(a) == 0 or not np.all(np.isfinite(a)):
        raise ValueError("points must be finite, nonempty, shape (N, 3)")
    return a


def _controls(controls):
    a = np.asarray(controls, dtype=float)
    if a.ndim != 3 or a.shape[1:] != (3, 3) or len(a) == 0 or not np.all(np.isfinite(a)):
        raise ValueError("controls must be finite, nonempty, shape (J, 3, 3)")
    return a


def _tables(points, controls, projection):
    if projection.fraction.shape != (len(points), len(controls), 2):
        raise ValueError("projection shape does not match points and controls")


def project(points, controls, *, distance_scale, temperature=.1):
    """Project all observations onto both finite segments of every pillar in u,z.

    Parameters
    ----------
    points : array, (N, 3)
    controls : array, (J, 3, 3)
        Three ordered controls per pillar; no reinitialization is performed.
    distance_scale : positive float
        Explicit common length scale s in the supplied u,z coordinate units.
        Points and controls use this same scalar; their coordinates are retained.
    temperature : positive float, default .1
        Dimensionless T. Distance logits are -(d/s)**2/T.

    Returns
    -------
    Projection
        fraction in [0,1] and row-softmax log_weights, each (N,J,2).
        A zero-length u,z segment is treated as a point, with fraction zero.
    """
    p, q = _points(points)[:, [2, 0, 1]], _controls(controls)[..., [2, 0, 1]]
    for name, value in (("distance_scale", distance_scale), ("temperature", temperature)):
        if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    distance_scale, temperature = float(distance_scale), float(temperature)
    a, b = q[:, :-1, 1:], q[:, 1:, 1:]
    direction = b - a
    delta = p[:, None, None, 1:] - a[None]
    den = np.einsum("jkc,jkc->jk", direction, direction)
    numerator = np.einsum("ijkc,jkc->ijk", delta, direction)
    fraction = np.divide(numerator, den[None], out=np.zeros_like(numerator), where=den[None] > 0)
    fraction = np.clip(fraction, 0., 1.)
    residual = delta - fraction[..., None] * direction[None]
    scaled_residual = residual / distance_scale
    normalized_distance2 = np.einsum("ijkc,ijkc->ijk", scaled_residual, scaled_residual)
    logits = -normalized_distance2.reshape(len(p), -1) / temperature
    maximum = logits.max(axis=1, keepdims=True)
    logs = logits - maximum - np.log(np.exp(logits - maximum).sum(axis=1, keepdims=True))
    return Projection(fraction, logs.reshape(fraction.shape))


def aggregate(points, projection, *, sample_t=None, sigma_t=.15, batch_size=8,
              minimum_support=1e-12):
    """Aggregate original 3D observations into G_j(t) using the same weights.

    Projection must use these observations in the same row order. Insufficient
    pre-normalization support produces NaN targets, not normalized numerical tails.
    Batch size limits simultaneous pillars in the (J,R,N,2) temporary tensor.
    """
    p = _points(points)
    shape = projection.fraction.shape
    if len(shape) != 3 or shape[0] != len(p) or shape[2] != 2:
        raise ValueError("projection must have shape (N,J,2)")
    if projection.log_weights.shape != shape:
        raise ValueError("projection log_weights shape mismatch")
    t = np.linspace(0., 2., 65) if sample_t is None else np.asarray(sample_t, dtype=float)
    if t.ndim != 1 or len(t) == 0 or not np.all(np.isfinite(t)) or np.any((t < 0) | (t > 2)):
        raise ValueError("sample_t must be a finite vector in [0,2]")
    if not np.isfinite(sigma_t) or sigma_t <= 0:
        raise ValueError("sigma_t must be positive")
    if (isinstance(minimum_support, (bool, np.bool_)) or
            not np.isfinite(minimum_support) or minimum_support <= 0):
        raise ValueError("minimum_support must be finite and positive")
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    count = shape[1]
    curves = np.empty((count, len(t), 3))
    support = np.empty((count, len(t)))
    valid = np.empty((count, len(t)), dtype=bool)
    for start in range(0, count, batch_size):
        end = min(count, start + batch_size)
        location = projection.global_t[:, start:end].transpose(1, 0, 2)
        logs = projection.log_weights[:, start:end].transpose(1, 0, 2)
        logits = logs[:, None] - .5 * ((t[None, :, None, None] - location[:, None]) / sigma_t)**2
        flat = logits.reshape(end-start, len(t), -1)
        log_support = logsumexp(flat, axis=-1)
        accepted = log_support >= np.log(minimum_support)
        support[start:end] = np.exp(log_support)
        valid[start:end] = accepted
        # A shifted softmax alone discards the evidence that support is tiny.
        # Do not manufacture a target by normalizing that numerical tail.
        weights = np.zeros_like(flat)
        weights[accepted] = np.exp(flat[accepted] - log_support[accepted, None])
        weights = weights.reshape(end-start, len(t), len(p), 2)
        curves[start:end] = np.einsum("jris,ic->jrc", weights, p)
        curves[start:end][~accepted] = np.nan
    return Aggregation(curves, t.copy(), support, valid)


def _interpolate(curve, t, query):
    return np.stack([np.interp(query, t, curve[:, c]) for c in range(3)], axis=-1)


def _curve_losses(curve, t, query):
    """Mean point-to-two-segment squared distances for candidate Q2 values.

    Finite-segment projection and the minimum over the two segments
    use the exact clip/min operations adopted in the paper experiment.
    """
    middle = _interpolate(curve, t, np.atleast_1d(query))
    distances = []
    for start, end in ((np.broadcast_to(curve[0], middle.shape), middle),
                       (middle, np.broadcast_to(curve[-1], middle.shape))):
        direction = end - start
        delta = curve[None] - start[:, None]
        den = np.einsum("mc,mc->m", direction, direction)
        fraction = np.clip(
            np.einsum("mrc,mc->mr", delta, direction) /
            np.maximum(den[:, None], 1e-30), 0., 1.)
        residual = delta - fraction[..., None] * direction[:, None]
        distances.append(np.einsum("mrc,mrc->mr", residual, residual))
    distances = np.stack(distances, axis=-1)
    result = np.min(distances, axis=-1)
    return result.mean(axis=1)


def _segment_balance_losses(curve, t, query, coordinates, epsilon):
    """Return normalized Q1-Q2/Q2-Q3 length imbalance for candidate Q2 values."""
    middle = _interpolate(curve, t, np.atleast_1d(query))[:, coordinates]
    first = curve[0, coordinates]
    last = curve[-1, coordinates]
    length_a = np.sqrt(np.sum((middle-first[None])**2, axis=-1) + epsilon**2)
    length_b = np.sqrt(np.sum((last[None]-middle)**2, axis=-1) + epsilon**2)
    imbalance = np.log((length_a+epsilon)/(length_b+epsilon))
    return imbalance**2


def fit_curve(curve, sample_t, *, valid=None, fallback=None,
              search_points=2049, margin=1e-4, xatol=1e-11,
              balance_weight=0.0, balance_epsilon=1e-12,
              balance_coordinates=(0, 1)):
    """Fix G(0),G(2), choose one middle parameter by 3D point-to-polyline error.

    The target curve is linearly interpolated through samples. A dense scalar
    scan plus bounded refinements selects theta; this is a hard minimizer,
    not an automatic-differentiation operation. Three coordinates enter the
    criterion; fault_step() subsequently writes back only the u,z coordinates.
    """
    curve, t = np.asarray(curve, dtype=float), np.asarray(sample_t, dtype=float)
    if curve.ndim != 2 or curve.shape[1] != 3:
        raise ValueError("curve must have shape (R,3)")
    if t.ndim != 1 or len(t) != len(curve) or len(t) < 3 or not np.all(np.isfinite(t)):
        raise ValueError("sample_t must match the curve and contain >=3 finite samples")
    if t[0] != 0. or t[-1] != 2. or np.any(np.diff(t) <= 0.):
        raise ValueError("sample_t must strictly increase from 0 to 2")
    if isinstance(search_points, bool) or not isinstance(search_points, (int, np.integer)) or search_points < 3:
        raise ValueError("search_points must be an integer >=3")
    if not np.isfinite(margin) or not 0 < margin < 1 or not np.isfinite(xatol) or xatol <= 0:
        raise ValueError("margin must be in (0,1), xatol must be positive")
    if (isinstance(balance_weight, (bool, np.bool_)) or
            not np.isfinite(balance_weight) or balance_weight < 0):
        raise ValueError("balance_weight must be finite and nonnegative")
    if (isinstance(balance_epsilon, (bool, np.bool_)) or
            not np.isfinite(balance_epsilon) or balance_epsilon <= 0):
        raise ValueError("balance_epsilon must be finite and positive")
    coordinates = tuple(int(value) for value in balance_coordinates)
    if len(coordinates) != 2 or len(set(coordinates)) != 2 or any(value < 0 or value >= curve.shape[1] for value in coordinates):
        raise ValueError("balance_coordinates must contain two distinct coordinate indices")
    mask = np.all(np.isfinite(curve), axis=-1) if valid is None else np.asarray(valid)
    if mask.shape != t.shape or mask.dtype != np.bool_ or not np.all(np.isfinite(curve[mask])):
        raise ValueError("valid must be a boolean sample mask with finite accepted targets")
    fallback = None if fallback is None else np.asarray(fallback, dtype=float)
    if fallback is not None and (fallback.shape != (3, 3) or not np.all(np.isfinite(fallback))):
        raise ValueError("fallback must contain three finite control points")
    def skipped():
        if fallback is None:
            raise ValueError("fallback is required when supported targets cannot define a curve")
        return CurveFit(fallback.copy(), False)
    # Never interpolate across an unsupported hole. Use the longest contiguous
    # supported run (earliest in a tie), with its own two finite endpoints.
    runs = np.split(np.flatnonzero(mask), np.flatnonzero(np.diff(np.flatnonzero(mask)) != 1)+1)
    selected = max(runs, key=len)
    if len(selected) < 3:
        return skipped()
    interval = (float(t[selected[0]]), float(t[selected[-1]]))
    original_t = t
    curve = curve[selected]
    t = 2.*(original_t[selected]-interval[0])/(interval[1]-interval[0])
    scale = max(float(np.max(np.abs(curve))), np.finfo(float).tiny)
    if np.linalg.norm(curve[-1]-curve[0]) <= 64*np.finfo(float).eps*scale:
        return skipped()
    knots = t[(t >= margin) & (t <= 2.-margin)]
    grid = np.unique(np.r_[np.linspace(margin, 2.-margin, search_points), knots, 1.])
    raw_grid_loss = _curve_losses(curve, t, grid)
    scale = max(float(np.ptp(curve[:, coordinates], axis=0).max()),
                float(np.linalg.norm(curve[-1, coordinates]-curve[0, coordinates])),
                np.finfo(float).tiny)
    if balance_weight:
        loss = raw_grid_loss/(scale**2) + balance_weight * _segment_balance_losses(
            curve, t, grid, coordinates, balance_epsilon)
    else:
        loss = raw_grid_loss
    index = int(np.argmin(loss))
    best_t, best_loss = float(grid[index]), float(loss[index])
    candidates = np.flatnonzero((loss[1:-1] <= loss[:-2]) & (loss[1:-1] <= loss[2:])) + 1
    for index in candidates:
        def objective(value):
            raw = float(_curve_losses(curve, t, [value])[0])
            if not balance_weight:
                return raw
            balance = float(_segment_balance_losses(curve, t, [value],
                                                    coordinates, balance_epsilon)[0])
            return raw/(scale**2) + balance_weight*balance
        result = minimize_scalar(objective,
            bounds=(grid[index-1], grid[index+1]), method="bounded",
            options={"xatol": xatol, "maxiter": 250})
        if result.fun < best_loss:
            best_t, best_loss = float(result.x), float(result.fun)
    controls = np.stack((curve[0], _interpolate(curve, t, best_t), curve[-1]))
    return CurveFit(controls)


def solve_v(points, controls, projection, *, bounds, control_mask, weight_cutoff=1e-12):
    """Solve box-constrained weighted candidate-residual least squares for v.

    Each retained (point,pillar,segment) contributes one sparse row with two
    interpolation coefficients. Weights <= weight_cutoff are omitted as in
    the reference solver. u,z are copied unchanged. No regularizer is added.
    Equal bounds fix v; unsupported or masked controls retain their input value.
    """
    p, q = _points(points), _controls(controls)
    _tables(p, q, projection)
    if not np.isfinite(weight_cutoff) or not 0 <= weight_cutoff < 1:
        raise ValueError("weight_cutoff must be in [0,1)")
    col = 2
    allowed = np.asarray(control_mask)
    if allowed.shape != (len(q), 3) or allowed.dtype != np.bool_:
        raise ValueError("control_mask must be a boolean (J,3) array")
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] > bounds[1]:
        raise ValueError("bounds must be a finite ordered (lower,upper)")
    if bounds[0] == bounds[1]:
        values = np.where(allowed, bounds[0], q[..., col])
        success, message = True, "All v values fixed by equal bounds."
    else:
        weights = projection.weights.reshape(len(p), -1)
        fraction = projection.fraction.reshape(len(p), -1)
        observations, segments = np.nonzero(weights > weight_cutoff)
        if len(observations) == 0:
            raise ValueError("weight_cutoff removed every least-squares row")
        root = np.sqrt(weights[observations, segments])
        s = fraction[observations, segments]
        first = (segments // 2)*3 + segments % 2
        rows = np.repeat(np.arange(len(observations)), 2)
        columns = np.column_stack((first, first+1)).ravel()
        data = np.column_stack((root*(1.-s), root*s)).ravel()
        nonzero = data != 0.
        matrix = coo_matrix((data[nonzero], (rows[nonzero], columns[nonzero])),
                            shape=(len(observations), 3*len(q))).tocsr()
        # A control with no surviving basis support must retain its value;
        # an underdetermined zero column is not permission to move it to zero.
        active = allowed.ravel() & (np.asarray(matrix.power(2).sum(axis=0)).ravel() > 0)
        values = q[..., col].ravel().copy()
        if np.any(active):
            rhs = root*p[observations, col] - matrix[:, ~active]@values[~active]
            solution = lsq_linear(matrix[:, active], rhs, bounds=tuple(bounds), lsmr_tol="auto")
            values[active] = solution.x
            success, message = bool(solution.success), str(solution.message)
        else:
            success, message = True, "No supported free v controls; retained input."
        values = values.reshape(len(q), 3)
    out = q.copy()
    out[..., col] = values
    return VSolveResult(out, success, message)


def smooth_across_pillars(curves, *, pillar_positions, bandwidth, valid=None):
    """Fit neighboring target curves at equal along-pillar parameter positions.

    For each query s_j and every curve sample t_r, fit a + b*(s_l-s_j)
    to curves[l,r,:] with Gaussian weights exp(-.5*((s_l-s_j)/h)**2).
    The intercept a is the new target at (s_j,t_r). A common linear operator
    acts on the three coordinates within each supported sample block.

    Parameters
    ----------
    curves : array, (J,R,3)
        Aggregated 3D targets; unsupported locations may be NaN.
    valid : boolean array, (J,R), optional
        Shared support mask. Defaults to finite target locations.
    pillar_positions : finite strictly increasing array, (J,)
        Fixed cumulative distance along this continuous pillar sequence.
        Gaps and bandwidth use the same units. Different faults or branches
        must be fitted separately.
    bandwidth : finite positive float
        Gaussian cross-pillar bandwidth, in pillar_positions units.

    Returns
    -------
    CrossPillarFit
        Smoothed targets and the supported query mask.
        Missing sources and queries are excluded, without bridging gaps.
        Constants and affine trends in s are reproduced to rounding error.
        Local-linear boundary coefficients may be negative, so this is not
        a convex average or an exact coverage/geometry guarantee. Narrow
        kernels without numerically resolvable neighbors retain the query.
        Input arrays are preserved. No control-point or v solve is run.
    """
    values = np.asarray(curves, dtype=float)
    positions = np.asarray(pillar_positions, dtype=float)
    if (values.ndim != 3 or values.shape[-1] != 3 or min(values.shape[:2]) < 1):
        raise ValueError("curves must be nonempty, shape (J,R,3)")
    mask = np.all(np.isfinite(values), axis=-1) if valid is None else np.asarray(valid)
    if (mask.shape != values.shape[:2] or mask.dtype != np.bool_ or
            not np.all(np.isfinite(values[mask]))):
        raise ValueError("valid must be a boolean (J,R) mask with finite accepted targets")
    if (positions.shape != (len(values),) or not np.all(np.isfinite(positions)) or
            np.any(np.diff(positions) <= 0)):
        raise ValueError("pillar_positions must be finite, strictly increasing, shape (J,)")
    if (isinstance(bandwidth, (bool, np.bool_)) or not np.isscalar(bandwidth) or
            not np.isfinite(bandwidth) or bandwidth <= 0):
        raise ValueError("bandwidth must be finite and positive")
    bandwidth = float(bandwidth)
    # Each t sample can have a different supported domain. Fit independent
    # contiguous blocks, with neither sources nor queries in missing regions.
    if not np.all(mask):
        fitted = np.full_like(values, np.nan)
        for r in range(values.shape[1]):
            indices = np.flatnonzero(mask[:, r])
            runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1)
            for run in runs:
                if not len(run):
                    continue
                block = smooth_across_pillars(values[run, r:r+1],
                    pillar_positions=positions[run], bandwidth=bandwidth)
                fitted[run, r] = block.curves[:, 0]
        return CrossPillarFit(fitted, mask.copy())
    with np.errstate(over="ignore", invalid="ignore"):
        offsets = (positions[None, :] - positions[:, None]) / bandwidth
        kernel = np.exp(-.5 * offsets**2)
    offsets = np.where(kernel > 0, offsets, 0.)
    normalized = kernel / kernel.sum(axis=1, keepdims=True)
    mean = np.sum(normalized * offsets, axis=1, keepdims=True)
    centered = offsets - mean
    variance = np.sum(normalized * centered**2, axis=1, keepdims=True)
    correction = np.divide(mean * centered, variance,
                           out=np.zeros_like(centered), where=variance > np.finfo(float).tiny)
    operator = normalized * (1. - correction)
    unresolved = variance[:, 0] <= np.finfo(float).tiny
    operator[unresolved] = np.eye(len(values))[unresolved]
    fitted = np.einsum("jl,lrc->jrc", operator, values)
    if not np.all(np.isfinite(fitted)):
        raise ValueError("cross-pillar regression produced nonfinite coordinates")
    return CrossPillarFit(fitted, mask.copy())


def retained_end_rows(controls, updated, tolerance, overlap):
    """Return original path indices after comparing supported pairs at the ends.

    Compare u(z) over the pillars' common elevation interval. Within each
    straight subsegment the difference is linear, so its largest absolute
    value is attained at one of the merged knots. Preserve at least two rows.
    """
    kept = list(range(len(controls)))
    while len(kept) > 2:
        for left, right in ((kept[0], kept[1]), (kept[-2], kept[-1])):
            if not (updated[left] and updated[right]):
                continue
            a, b = controls[left], controls[right]
            za, zb = a[:, 1], b[:, 1]  # local coordinates are (u,z,v)
            if np.any(np.diff(za) <= 0) or np.any(np.diff(zb) <= 0):
                continue
            low, high = max(za[0], zb[0]), min(za[-1], zb[-1])
            span_a, span_b = np.ptp(za), np.ptp(zb)
            fraction = max(0., high - low) / max(min(span_a, span_b), 1e-30)
            if high <= low or fraction < overlap:
                continue
            knots = np.unique(np.clip(np.r_[low, high, za, zb], low, high))
            gap = np.abs(np.interp(knots, za, a[:, 0]) - np.interp(knots, zb, b[:, 0]))
            if gap.max() <= tolerance:
                kept.remove(right if span_a >= span_b else left)
                break
        else:
            break
    return np.asarray(kept, dtype=int)


def fault_step(payload):
    """Compute one fitting proposal, retaining the original candidate-row identity."""
    from inputs import forward, inverse
    ctx, before = payload
    p = forward(ctx['points'], ctx['strike'], ctx['normal'])
    q = forward(before, ctx['strike'], ctx['normal'])
    c = ctx['config']
    projection = project(p, q, distance_scale=c.distance_scale, temperature=c.temperature)
    raw = aggregate(p, projection, sample_t=np.linspace(0., 2., c.samples_per_pillar),
                    sigma_t=c.sigma_t, batch_size=c.aggregate_batch_size,
                    minimum_support=c.minimum_support)
    smoothed = smooth_across_pillars(raw.curves, pillar_positions=c.pillar_positions,
                                    bandwidth=c.cross_pillar_bandwidth, valid=raw.valid)
    target = Aggregation(smoothed.curves, raw.sample_t.copy(), raw.support.copy(), smoothed.valid.copy())
    fitted = [fit_curve(curve, target.sample_t, valid=target.valid[j], fallback=q[j],
        search_points=c.middle_search_points, margin=c.middle_margin, xatol=c.middle_xatol,
        balance_weight=c.segment_balance_weight, balance_epsilon=c.segment_balance_epsilon,
        balance_coordinates=(0,1)) for j, curve in enumerate(target.curves)]
    updated = np.array([f.updated for f in fitted])
    selected = np.stack([f.controls for f in fitted])
    after_uz = q.copy()
    after_uz[..., :2] = selected[..., :2]
    retained = retained_end_rows(after_uz, updated, c.dedup_tolerance, c.dedup_overlap)
    retained_controls = after_uz[retained]
    refreshed = project(p, retained_controls, distance_scale=c.distance_scale, temperature=c.temperature)
    v = solve_v(p, retained_controls, refreshed, bounds=c.v_bounds, weight_cutoff=c.weight_cutoff,
                control_mask=np.repeat(updated[retained, None], 3, axis=1))
    if not v.success:
        raise RuntimeError(ctx['name'] + ': v least-squares failed: ' + v.message)
    local_candidate = q.copy()
    local_candidate[retained] = v.controls
    candidate = inverse(local_candidate, ctx['strike'], ctx['normal'])
    supported = np.zeros_like(updated)
    supported[retained] = updated[retained]
    return ctx['name'], dict(before=before.copy(), candidate=candidate,
        target=inverse(target.curves, ctx['strike'], ctx['normal']),
        target_valid=target.valid.copy(), raw_support=raw.support.copy(),
        curve_updated=updated, retained_indices=retained, supported=supported)
