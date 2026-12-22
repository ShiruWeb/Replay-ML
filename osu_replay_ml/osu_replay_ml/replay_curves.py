"""Replay-derived Bezier control points grouped by travel time and distance."""
import numpy as np


def bins(duration, length):
    return np.digitize(duration, [160, 240, 340])*4 + np.digitize(length, [110, 180, 260])

def draw_controls(weights, groups, seed):
    rng = np.random.default_rng(seed)
    params = np.empty((len(groups), 10))
    for k in np.unique(groups):
        pool = weights[weights[:, 0] == k, 1:]
        if len(pool) < 40:
            pool = weights[weights[:, 0]//4 == k//4, 1:]
        if not len(pool):
            pool = weights[:, 1:]
        idx = groups == k
        params[idx] = pool[rng.integers(len(pool), size=idx.sum())]
    return params.reshape(-1, 5, 2)


def plan_curves(plan, chart, weights):
    length = np.linalg.norm(plan.delta, axis=1)
    ordinary = np.array([o.kind != 2 for o in chart.objects])
    use = (length >= 64) & (plan.span >= 112) & ordinary[:-1] & ordinary[1:]
    indices = np.flatnonzero(use)
    controls = draw_controls(weights, bins(plan.span[use], length[use]), 42)
    return dict(zip(indices, arc_parameters(controls)))


def arc_parameters(controls):
    """Retain the signed peak and the early/late balance of each recorded arc."""
    from math import comb
    t = np.linspace(0., 1., 33)
    basis = np.array([comb(8, j)*t**j*(1-t)**(8-j) for j in range(2, 7)])
    lateral = controls[:, :, 1] @ basis
    peak = np.max(np.abs(lateral), axis=1)
    envelope = 4*t*(1-t)
    design = np.stack([envelope, envelope*(2*t-1)])
    coeff = lateral @ np.linalg.pinv(design)
    # Keep asymmetric arcs and S bends, with a bound on lateral speed.
    height = np.max(np.abs(coeff @ design), axis=1)
    scale = np.minimum(1.08*peak, .13) / np.maximum(height, 1e-8)
    coeff *= scale[:, None]
    coeff[:, 1] = np.clip(coeff[:, 1], -.12, .12)
    return coeff


def smooth_path(progress, bend):
    center, skew = bend
    envelope = 4*progress*(1-progress)
    return envelope*(.65+.35*envelope)*(center + skew*(2*progress-1))
