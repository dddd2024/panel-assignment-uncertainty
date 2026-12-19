"""Enumerate role-balanced templates and exact variance ranges before judge scoring."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import lcm
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from cohort import read

BITS = ((np.arange(64)[:, None] >> np.arange(6)) & 1)
PAIR = np.triu_indices(6, 1)
INT_LIMIT = np.iinfo(np.int64).max


def tables(columns):
    """Every row selects two distinct people. Each column has equal load."""
    possible = [list(combinations([j for j in range(columns) if columns != 6 or j != i], 2))
                for i in range(6)]
    remaining = [12 // columns] * columns
    row = [[0] * columns for _ in range(6)]
    def visit(i):
        if i == 6:
            yield [r[:] for r in row]
            return
        for a, b in possible[i]:
            if remaining[a] and remaining[b]:
                remaining[a] -= 1
                remaining[b] -= 1
                if max(remaining) <= 5 - i:
                    row[i][a] = row[i][b] = 1
                    yield from visit(i + 1)
                    row[i][a] = row[i][b] = 0
                remaining[a] += 1
                remaining[b] += 1
    result = np.asarray(list(visit(0)), dtype=np.int16)
    if not np.all(result.sum(axis=1) == 12 // columns) or not np.all(result.sum(axis=2) == 2):
        raise ValueError("workload changed")
    if columns == 6 and np.any(result.diagonal(axis1=1, axis2=2)):
        raise ValueError("a departing person is retained on the same item")
    return result


def templates(seats):
    core = tables(6)
    extra = tables(4) if seats == 5 else np.zeros((1, 6, 4), dtype=np.int16)
    def common(array):
        return (array @ array.transpose(0, 2, 1))[:, PAIR[0], PAIR[1]]
    crosses = (core + core.transpose(0, 2, 1))[:, PAIR[0], PAIR[1]]
    labels = crosses * 5 + common(core)
    additions, mult = np.unique(common(extra), axis=0, return_counts=True)
    recorded = Counter()
    for terms, copies in zip(additions, mult.tolist(), strict=True):
        code = labels + terms
        # One base-16 digit per category, never more than 15 pairs.
        keys = np.left_shift(np.int64(1), 4 * code.astype(np.int64)).sum(axis=1)
        values, groups = np.unique(keys, return_counts=True)
        recorded.update({key: copies * num for key, num in zip(values.tolist(), groups.tolist(), strict=True)})
    keys = sorted(recorded)
    counts = np.array([[(key >> (4 * k)) & 15 for k in range(15)] for key in keys], dtype=np.int64)
    weight = np.asarray([recorded[k] for k in keys], dtype=np.int64)
    if not np.all(counts.sum(axis=1) == 15) or weight.sum() != len(core) * len(extra):
        raise ValueError("template family lost a schedule")
    cross, intersection = np.divmod(np.arange(15), 5)
    if not np.all(counts @ cross == 12) or not np.all(counts @ intersection == (18 if seats == 5 else 6)):
        raise ValueError("total cross-role or retained overlap should be invariant")
    repeated = np.zeros((6, 10), dtype=np.int16)
    for i in range(6):
        repeated[i, 3*(i//3):3*(i//3)+3] = 1
        repeated[i, i] = 0
        if seats == 5:
            repeated[i, 6 + 2*(i % 2):8 + 2*(i % 2)] = 1
    code = ((repeated[:, :6] + repeated[:, :6].T) * 5 + repeated @ repeated.T)[PAIR]
    (repeat,) = np.where(np.all(counts == np.bincount(code, minlength=15), axis=1))[0]
    cost = counts @ (cross + intersection)**2
    active = np.flatnonzero(counts.sum(axis=0))
    return (counts[:, active], weight, active, int(repeat), cost == cost.min(), repeated,
            {"core": len(core), "extra": len(extra), "total": int(weight.sum()), "classes": len(keys)})


def states(seats, active):
    outgoing, retained = [], []
    for c in range(10):
        for group in combinations([u for u in range(10) if u != c], seats - 1):
            outgoing.append(c)
            retained.append([int(u in group) for u in range(10)])
    r, c = np.asarray(retained, dtype=np.int16), np.asarray(outgoing)
    cross = r[:, c] + r[:, c].T
    category = cross * 5 + r @ r.T
    category[c[:, None] == c[None, :]] = -1
    count = np.asarray([(category == k).sum() for k in active], dtype=np.int64)
    if np.any(count == 0):
        raise ValueError("unreachable two-row configuration")
    scale = lcm(len(r)**2, *(15 * count).tolist())
    return c, r, category, count, scale


def features(errors, seats, c, r):
    # Values at bits zero and one for every state, block and item.
    votes = errors.reshape(-1, 10).astype(np.int16).T
    total = r @ votes
    old = (total + votes[c] > seats // 2).astype(np.int16)
    new = (total[..., None] + np.arange(2) > seats // 2).astype(np.int16)
    base = np.broadcast_to(old[..., None], new.shape)
    return {name: values.reshape(len(c), 20, 6, 2)
            for name, values in (("paired", new - base), ("human", base), ("mixed", new))}


def products(values, category, active):
    # All operations contributing to an entry are exact sums of small
    # integers, at most N^2 in absolute value, below 2^53.
    n = len(values)
    x = np.ascontiguousarray(values.reshape(n, -1), dtype=np.float64)
    ans = []
    for label in active:
        joint = (category == label).astype(np.float64)
        m = x.T @ (joint @ x)
        if not np.array_equal(m, np.rint(m)) or not np.array_equal(m, m.T):
            raise ValueError("nonintegral or asymmetric pair counts")
        ans.append(m.astype(np.int64))
    return np.stack(ans)


def terms(values, joint, mask, size, den):
    n = len(values)
    sums = values.sum(axis=0)
    diagonal = (values * values).sum(axis=0)
    selected = np.arange(6)[None, :] * 2 + BITS
    table = selected[:, None, :] + np.arange(20)[None, :, None] * 12
    totals = (sums.ravel()[table] * mask).sum(axis=-1)
    squares = (diagonal.ravel()[table] * mask).sum(axis=-1)
    offset = squares * (den // n) - totals**2 * (den // (n*n))
    slopes = []
    for m, pairs in zip(joint, size, strict=True):
        product = m[table[..., PAIR[0]], table[..., PAIR[1]]]
        valid = mask[:, PAIR[0]] & mask[:, PAIR[1]]
        slopes.append((product * valid).sum(axis=-1) * (2 * (den // (15 * int(pairs)))))
    # blocks by columns, then overlap category
    return offset.T, np.stack(slopes, axis=-1).transpose(1, 0, 2), totals.T


def ranges(offset, slopes, counts, weight, den):
    # Across blocks there is no coupling. Blockwise maxima and minima
    # are therefore simultaneously attainable for the full binary column.
    scale = int(weight.sum())
    if 20 * 2 * 36 * den * scale >= INT_LIMIT:
        raise ValueError("64-bit bound inadequate for weighted differences")
    contrast = counts * scale - weight @ counts
    terms = slopes.reshape(-1, len(weight @ counts))
    delta = (terms @ contrast.T).reshape(20, 64, -1)
    low = delta.min(axis=1).sum(axis=0)
    high = delta.max(axis=1).sum(axis=0)
    if np.any(low > high) or min((offset.ravel() + terms @ w).min() for w in counts) < 0:
        raise ValueError("invalid variance bounds")
    return {"denominator": int(den * scale), "min_gap_numerators": low.tolist(),
            "max_gap_numerators": high.tolist(), "uniformly_better": np.flatnonzero(high < 0).tolist(),
            "uniformly_worse": np.flatnonzero(low > 0).tolist(),
            "both_signs": int(((low < 0) & (high > 0)).sum()),
            "minimax_index": int(high.argmin()), "minimax_gap": float(high.min() / (den * scale))}


def measure(votes, truth, seats):
    counts, weight, active, repeat, even, example, sizes = templates(seats)
    c, r, category, size, den = states(seats, active)
    feats = features(votes != truth[..., None], seats, c, r)
    out = {"enumeration": sizes, "category_codes": active.tolist(), "histograms": counts.tolist(),
           "multiplicities": weight.tolist(), "repeat_index": repeat, "minimum_overlap": np.flatnonzero(even).tolist(),
           "states": len(c), "pair_counts": size.tolist(), "denominator": den}
    values = feats["paired"]
    joint = products(values, category, active)
    for name, mask in (("all", np.ones_like(truth)), ("low", ~truth), ("high", truth)):
        base, slope, _ = terms(values, joint, mask, size, den)
        out[name] = ranges(base, slope, counts, weight, den)
    return out


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    start, cpu = perf_counter(), process_time()
    votes, truth, _, meta = read(parser.parse_args().root)
    output = {"cohort": meta, **{str(s): measure(votes, truth, s) for s in (3, 5)}}
    output["execution"] = {"numpy": np.__version__, "elapsed_s": perf_counter() - start,
                           "process_cpu_s": process_time() - cpu}
    print(json.dumps(output, indent=2, allow_nan=False))
