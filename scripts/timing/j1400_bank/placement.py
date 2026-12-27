"""Place orbital templates over an uncertainty region with one total loss budget.

Coordinates v have unit variance under the timing errors, rotated so the
phase metric is diagonal: an offset dv between signal and template gives a
phase error whose variance over the observing times is sum(eig * dv**2).
The fraction of coherent power lost never exceeds that variance, so a bound
on the variance bounds the loss. The region is the ball sum(v**2) <= R**2.

``place`` returns templates whose bound holds at every point of the ball,
all directions combined. Two coverings are used.

``slab_bank`` is the covering of the O4ab article (gravid,
scripts/timing/o4ab_targets/bank_uniform_slabs.py). It cuts the strongest
direction into intervals and gives each interval one template, or two that
split the second direction by sign. Every weaker direction enters through
the largest remaining eigenvalue times the squared radius left over. The
worst case of each interval lies at its end points, because the bounded
quantity is convex there. A search over interval boundaries on a grid picks
the fewest templates this family allows.

``nested_bank`` is the fallback when more than two directions need their own
templates. It cuts each direction in turn into equal intervals and passes
the unused budget and the radius left over to the next direction. Its bound
is simple and safe; its count is an upper limit on what is needed.
"""

import numpy as np
from scipy.optimize import minimize

RESERVE = 1e-4  # radians kept back for the difference between linear and exact phases


def variance_limit(tolerance, reserve=RESERVE):
    """Largest phase variance allowed for a total loss tolerance."""
    return (np.sqrt(tolerance) - reserve) ** 2


def slab_bank(eigenvalues, radius, limit, grid_points=257):
    """Fewest templates in the interval family, or None if it cannot cover.

    Returns (coordinates, bound, intervals). ``coordinates`` has one row per
    template and one column per direction; only the first two are nonzero.
    ``intervals`` lists (low, high, templates, bound) along the first direction.
    """
    lam = np.asarray(eigenvalues, dtype=float)
    R = float(radius)
    grid = np.linspace(-R, R, grid_points)
    cache = {}

    def solve(i, j, n):
        key = (i, j, n)
        if key in cache:
            return cache[key]
        lo, hi = grid[i], grid[j]
        x = np.sqrt(lam[0]) * np.array([lo, hi])
        remaining = np.maximum(R * R - np.array([lo, hi]) ** 2, 0)
        if n == 1:
            if j == i:
                c = x[0]
            else:
                c = np.clip((1 - lam[1] / lam[0]) * (x[0] + x[1]) / 2, x[0], x[1])
            point = np.array([c, 0.0])
            bound = float(np.max((x - c) ** 2 + lam[1] * remaining))
        else:
            points = np.array(
                [
                    [x[0], 0],
                    [x[0], np.sqrt(lam[1] * remaining[0])],
                    [x[1], 0],
                    [x[1], np.sqrt(lam[1] * remaining[1])],
                ]
            )
            residual = np.array([lam[2] * remaining[0], 0, lam[2] * remaining[1], 0])
            y2 = np.sqrt(lam[1] * max(R * R - ((lo + hi) / 2) ** 2, 0))
            y3 = np.sqrt(lam[2] / lam[1]) * y2
            p = np.array([x.mean(), (y2 * y2 - y3 * y3) / (2 * y2) if y2 else 0.0])
            initial = np.r_[p, np.max(np.sum((points - p) ** 2, axis=1) + residual)]

            def cons(v):
                return v[2] - np.sum((points - v[:2]) ** 2, axis=1) - residual

            def jac(v):
                return np.column_stack([-2 * (v[:2] - points), np.ones(4)])

            opt = minimize(
                lambda v: v[2],
                initial,
                jac=lambda v: np.array([0, 0, 1.0]),
                constraints={"type": "ineq", "fun": cons, "jac": jac},
                bounds=[(x[0], x[1]), (0, None), (0, None)],
                method="SLSQP",
                options={"ftol": 1e-12, "maxiter": 100},
            )
            point = opt.x[:2]
            bound = float(np.max(np.sum((points - point) ** 2, axis=1) + residual))
        cache[key] = (bound, point)
        return cache[key]

    unreached = 100000
    cost = np.full(len(grid), unreached, dtype=int)
    cost[0] = 0
    previous = {}
    for i in range(len(grid) - 1):
        for n in [1, 2]:
            if solve(i, i, n)[0] > limit:
                continue
            low = i
            high = len(grid) - 1
            while low < high:
                mid = (low + high + 1) // 2
                if solve(i, mid, n)[0] <= limit:
                    low = mid
                else:
                    high = mid - 1
            for j in range(i + 1, low + 1):
                if cost[i] + n < cost[j]:
                    cost[j] = cost[i] + n
                    previous[j] = (i, n)
    if cost[-1] >= unreached:
        return None
    slabs = []
    j = len(grid) - 1
    while j:
        i, n = previous[j]
        bound, point = solve(i, j, n)
        slabs.append((i, j, n, bound, point))
        j = i
    slabs.reverse()
    coordinates = []
    intervals = []
    for i, j, n, bound, point in slabs:
        p = np.zeros(len(lam))
        p[:2] = point / np.sqrt(lam[:2])
        coordinates.append(p.copy())
        if n == 2:
            p[1] *= -1
            coordinates.append(p.copy())
        intervals.append((float(grid[i]), float(grid[j]), n, bound))
    return np.array(coordinates), max(b for *_, b in intervals), intervals


class _TooMany(Exception):
    pass


def _nested(lam, d, rho2, budget, shares, cap):
    """Templates for directions d onward inside squared radius rho2."""
    if d == len(lam):
        return [()], 0.0
    if lam[d] * rho2 <= budget:
        return [(0.0,) * (len(lam) - d)], lam[d] * rho2
    r = np.sqrt(rho2)
    share = shares[d] if d < len(shares) else 1.0
    count = int(np.ceil(r / np.sqrt(share * budget / lam[d]) - 1e-12))
    if count > cap:
        raise _TooMany
    half = r / count
    cost = lam[d] * half * half
    templates = []
    worst = 0.0
    for m in range(count):
        centre = -r + (2 * m + 1) * half
        inner = max(abs(centre) - half, 0.0)
        below, bound = _nested(
            lam, d + 1, rho2 - inner * inner, budget - cost, shares, cap
        )
        templates.extend((centre,) + rest for rest in below)
        if len(templates) > cap:
            raise _TooMany
        worst = max(worst, cost + bound)
    return templates, worst


def nested_bank(eigenvalues, radius, limit, steps=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """Cut each direction in turn into equal intervals; returns (coordinates, bound).

    In an interval of half-width h along direction d the template sits at the
    centre and costs at most eig[d] * h**2. Points in that interval leave
    squared radius rho2 - inner**2 for the weaker directions, where ``inner``
    is the smallest distance of the interval from zero. Once the largest
    remaining eigenvalue times the radius left fits in the budget left, one
    template at zero covers all remaining directions. The share of the
    remaining budget spent at each depth is tried at every value in ``steps``
    and the combination with the fewest templates is kept.
    """
    lam = np.asarray(eigenvalues, dtype=float)
    rho2 = float(radius) ** 2
    depth = max(int(np.sum(lam * rho2 > limit)), 1)  # directions that may be cut
    grids = np.meshgrid(*([steps] * depth), indexing="ij")
    best = None
    cap = 10**6
    for choice in np.stack([g.ravel() for g in grids], axis=1):
        try:
            templates, bound = _nested(lam, 0, rho2, limit, list(choice), cap)
        except _TooMany:
            continue
        if bound <= limit and (best is None or len(templates) < len(best[0])):
            best = (templates, bound)
            cap = len(templates)
    if best is None:
        raise ValueError("nested covering found no bank within the limit")
    return np.array(best[0]), float(best[1])


def place(eigenvalues, radius, tolerance, reserve=RESERVE, grid_points=257):
    """Templates covering the ball of ``radius`` at a total loss ``tolerance``.

    Returns a dict: ``coordinates`` (templates by directions),
    ``variance_bound`` (holds over the whole ball in the linear phase map, and
    bounds the loss there), ``loss_bound_with_reserve`` (allowing ``reserve``
    radians of error in the linear map) and ``method``.
    """
    lam = np.asarray(eigenvalues, dtype=float)
    if np.any(np.diff(lam) > 0):
        raise ValueError("eigenvalues must be in descending order")
    limit = variance_limit(tolerance, reserve)
    slabs = slab_bank(lam, radius, limit, grid_points)
    if slabs is not None:
        coordinates, bound, intervals = slabs
        method = "intervals along the strongest direction"
    else:
        coordinates, bound = nested_bank(lam, radius, limit)
        intervals = None
        method = "nested intervals (count is an upper limit)"
    return {
        "coordinates": coordinates,
        "variance_bound": float(bound),
        "loss_bound_with_reserve": float((np.sqrt(bound) + reserve) ** 2),
        "method": method,
        "intervals": intervals,
    }


def nearest_template(points, coordinates, eigenvalues):
    """Index of the template with the smallest phase variance for each point."""
    d = points[:, None, :] - coordinates[None, :, :]
    return np.argmin(np.einsum("pkd,d->pk", d * d, np.asarray(eigenvalues)), axis=1)


def check_points(radius, dimensions, intervals=None, seed=0, random=2048):
    """Points on and inside the ball for testing a bank.

    Random boundary points, random interior points, both ends of every axis,
    the centre and, for an interval bank, the interval edges at the largest
    allowed second or third coordinate.
    """
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(2 * random, dimensions))
    v *= radius / np.linalg.norm(v, axis=1)[:, None]
    v[random:] *= rng.random(random)[:, None] ** (1 / dimensions)
    points = [v, np.eye(dimensions) * radius, -np.eye(dimensions) * radius]
    points.append(np.zeros((1, dimensions)))
    if intervals:
        edges = sorted({e for lo, hi, *_ in intervals for e in (lo, hi)})
        for edge in edges:
            rem = max(radius * radius - edge * edge, 0)
            for axis in range(1, min(dimensions, 4)):
                for sign in [-1, 1]:
                    p = np.zeros(dimensions)
                    p[0] = edge
                    p[axis] = sign * np.sqrt(rem)
                    points.append(p[None])
            p = np.zeros(dimensions)
            p[0] = edge
            points.append(p[None])
    return np.vstack(points)


def sampled_losses(phase_per_unit, coordinates, eigenvalues, points, chunk=256):
    """Exact loss in the linear phase map for each point against its template.

    ``phase_per_unit`` has shape (directions, times): radians per unit of each
    coordinate. Each point is compared with the template of smallest variance.
    """
    losses = np.empty(len(points))
    step = max(1, min(chunk, 4_000_000 // (coordinates.size or 1)))
    for start in range(0, len(points), step):
        block = points[start : start + step]
        index = nearest_template(block, coordinates, eigenvalues)
        phase = (block - coordinates[index]) @ phase_per_unit
        losses[start : start + step] = 1 - np.abs(np.exp(1j * phase).mean(axis=1)) ** 2
    return losses
