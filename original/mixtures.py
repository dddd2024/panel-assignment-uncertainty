"""After observing both models, test schedule mixtures and bound every binary column."""

from argparse import ArgumentParser
from fractions import Fraction
from itertools import combinations
import json
from math import lcm
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import scipy
from scipy.optimize import linprog
import sympy as sp

from balanced import features, products, states, templates, terms
from cohort import read
from measured import columns, get


def dual(values, counts):
    # A distribution over each block's 64 model columns that equalizes
    # every template certifies that no lottery can strictly dominate.
    B, M, K = values.shape
    pivots = sp.Matrix((counts - counts[:1]).T.tolist()).rref()[1]
    difference = (values[:, :, list(pivots)] - values[:, :, :1]).reshape(B*M, -1)
    rows = np.vstack((np.repeat(np.eye(B, dtype=np.int64), M, axis=1), difference.T))
    rhs = [1] * B + [0] * difference.shape[1]
    augmented = np.column_stack((rows, rows.sum(axis=1)))
    scale = np.maximum(1, np.max(np.abs(augmented), axis=1))
    objective = np.zeros(B*M + 1)
    objective[-1] = -1
    fit = linprog(objective, A_eq=augmented / scale[:, None], b_eq=np.array(rhs) / scale, method="highs-ds")
    if not fit.success:
        return {"dual_status": int(fit.status), "affine_rank": len(pivots)}
    ids = np.flatnonzero(fit.x > 1e-10)
    support = sp.Matrix(augmented[:, ids].tolist())
    exact, free = support.gauss_jordan_solve(sp.Matrix(rhs))
    if free.rows or any(x < 0 for x in exact) or support * exact != sp.Matrix(rhs):
        raise ValueError("numerical support failed exact rational recovery")
    den = lcm(*(int(v.q) for v in exact))
    y = np.zeros(B*M + 1, dtype=object)
    y[ids] = [int(v * den) for v in exact]
    probability = (y[:-1] + y[-1]).reshape(B, M)
    if any(x != den for x in probability.sum(axis=1)) or probability.min() < 0:
        raise ValueError("invalid probability factors")
    # Check every template in the original coordinates, not only the basis.
    cost = y[-1] * values.sum(axis=(0, 1)).astype(object)
    for i in ids:
        if i < B*M:
            cost += y[i] * values.reshape(B*M, K)[i].astype(object)
    if any(c != cost[0] for c in cost):
        raise ValueError("an assignment was not equalized")
    return {"dual_status": 0, "affine_rank": len(pivots), "numerator_equalized": cost[0],
            "probability_denominator": den, "common_numerator": y[-1], "full_support": y[-1] > 0,
            "increments": [[int(i // M), int(i % M), y[i]] for i in ids if i != B*M],
            "templates_checked": K}


def primal(values, weights, den):
    """Try an explicit mixture only if the no-improvement certificate is unavailable."""
    B, M, K = values.shape
    gap = values.astype(float) / den
    gap -= (gap @ (weights / weights.sum()))[:, :, None]
    A = np.column_stack((gap.reshape(B*M, K), -np.repeat(np.eye(B), M, axis=0)))
    fit = linprog(np.r_[np.zeros(K), np.ones(B)], A_ub=A, b_ub=np.zeros(B*M),
                  A_eq=np.r_[np.ones(K), np.zeros(B)][None, :], b_eq=[1.],
                  bounds=[(0., 1.)]*K + [(None, None)]*B, method="highs")
    if not fit.success:
        raise ValueError("mixture LP failed")
    scale = 10**10
    choice = np.rint(fit.x[:K] * scale).astype(np.int64)
    choice[choice.argmax()] += scale - choice.sum()
    if choice.min() < 0:
        raise ValueError("invalid rounding of a candidate lottery")
    w = int(weights.sum())
    z = choice.astype(object) * w - weights.astype(object) * scale
    gaps = sum(values[:, :, i].astype(object) * z[i] for i in np.flatnonzero(z))
    maximum = int(gaps.max(axis=1).sum())
    return {"strict": maximum < 0, "worst_numerator": maximum, "denominator": w * den * scale,
            "choice_scale": scale, "mixture": [[int(i), int(choice[i])] for i in np.flatnonzero(choice)]}


def spread(values, weights, den):
    """Bracket max_m (max_t V_t - min_t V_t)/V_uniform for common templates."""
    B, M, K = values.shape
    w = int(weights.sum())
    u = values @ weights
    smallest = int(u.min(axis=1).sum())
    if smallest <= 0:
        raise ValueError("relative spread requires positive reference variance")
    # Integer arithmetic throughout. For each ordered template pair the
    # maximizing model can be chosen separately for every block.
    def envelope(a, b, penalty):
        peak = np.empty(len(a), dtype=np.int64)
        for start in range(0, len(a), 2048):
            sl = slice(start, start + 2048)
            cur = np.zeros(len(a[sl]), dtype=np.int64)
            for h in range(B):
                x = (values[h].T[a[sl]] - values[h].T[b[sl]]) * precision
                cur += (x - penalty[h]).max(axis=1)
            peak[sl] = cur
        return peak

    precision = 100000
    if int(values.max()) * precision * B * 4 > np.iinfo(np.int64).max:
        raise OverflowError("pair spread arithmetic needs wider integers")
    a, b = np.where(~np.eye(K, dtype=bool))
    zero = np.zeros((B, M), dtype=np.int64)
    first = envelope(a, b, zero)
    largest_absolute = int(first.max() // precision)
    ratio = Fraction(0)
    # The maximizing vector gives a lower bound by direct substitution.
    # Downward rounding of each subtracted penalty gives an upper bound.
    witness = None
    for iteration in range(1, 40):
        valid = np.fromiter((int(t)*w*ratio.denominator >= smallest*precision*ratio.numerator
                            for t in first), dtype=bool, count=len(first))
        a, b, first = a[valid], b[valid], first[valid]
        penalty = np.array((u.astype(object) * ratio.numerator * precision) //
                           (ratio.denominator * w), dtype=np.int64)
        maximum = envelope(a, b, penalty)
        i = maximum.argmax()
        x, y = int(a[i]), int(b[i])
        candidate = values[:, :, x] - values[:, :, y]
        best = (candidate * precision - penalty).argmax(axis=1)
        current = Fraction(int(candidate[np.arange(B), best].sum()) * w,
                           int(u[np.arange(B), best].sum()))
        upper = ratio + Fraction(max(0, int(maximum[i])) * w, smallest * precision)
        if current > ratio:
            ratio = current
            witness = [x, y, best.tolist()]
        if upper - ratio < Fraction(1, 10**9):
            break
    if upper < ratio or witness is None:
        raise ValueError("failed to bound relative spread")
    return {"maximum_absolute": largest_absolute / den,
            "relative_lower": [ratio.numerator, ratio.denominator],
            "relative_upper": [upper.numerator, upper.denominator],
            "relative_percent": [100*float(ratio), 100*float(upper)],
            "iterations": iteration, "attaining_lower": witness}


def analyze(root):
    start, cpu = perf_counter(), process_time()
    votes, truth, _, meta = read(root)
    before = get(root, "BALANCED.json", meta)
    output = {}
    for s in (3, 5):
        counts, weights, active, repeat, even, _, sizes = templates(s)
        c, r, category, size, den = states(s, active)
        if not np.array_equal(counts, before[str(s)]["histograms"]):
            raise ValueError("different workload family")
        x = features(votes != truth[..., None], s, c, r)["paired"]
        joint = products(x, category, active)
        result = {"classes": len(weights), "denominator": den}
        for name, mask in (("all", np.ones_like(truth)), ("low", ~truth), ("high", truth)):
            base, slopes, _ = terms(x, joint, mask, size, den)
            v = base[:, :, None] + slopes @ counts.T
            record = dual(v, counts)
            if record["dual_status"]:
                record["primal"] = primal(v, weights, den)
            if name == "all":
                record["spread"] = spread(v, weights, den)
            result[name] = record
        # Unequal-load comparisons on the same human records.
        for model, errors, _ in columns(root, meta, truth):
            xchosen = np.take_along_axis(x, errors[None, :, :, None].astype(int), axis=3)[..., 0]
            result[model] = {"independent": float(xchosen.var(axis=0).sum()),
                             "fixed_in_block": float(xchosen.sum(axis=2).var(axis=0).sum()),
                             "mean": float(xchosen.mean(axis=0).sum())}
        output[str(s)] = result
    output["execution"] = {"numpy": np.__version__, "scipy": scipy.__version__, "sympy": sp.__version__,
                           "elapsed_s": perf_counter() - start, "process_cpu_s": process_time() - cpu}
    return output


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(analyze(parser.parse_args().root), indent=2, allow_nan=False))
