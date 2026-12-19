"""Exact lower witnesses for the precomputed workload-preserving lotteries."""

from argparse import ArgumentParser
from fractions import Fraction as F
import json
from math import lcm
from pathlib import Path
from time import process_time, perf_counter

import numpy as np
from scipy.optimize import linprog
import sympy as sp

from cohort import read
from verify import moment_table, reconstruct, require


def candidate(v, coeffs, weights):
    mass = coeffs["denominator"]
    w = int(weights.sum())
    total = sum(v[:, :, j].astype(object)*a for j, a in coeffs["weights"])
    return total*w - (v @ weights).astype(object)*mass


def rational_witness(gap, target, den):
    # gap = V minus the uniform policy, scaled as integers by den
    B, M, K = gap.shape
    matrix = gap.reshape(B * M, K).T
    average = gap.sum(axis=(0, 1))
    if int(average.min()) * target.denominator == M * target.numerator:
        return {"certified": True, "mass": M, "base": 1, "increments": [],
                "minimizing_classes": np.flatnonzero(average == average.min()).tolist()}
    # Decompose each probability into a nonnegative increment and an
    # optional common positive mass. Find a basic feasible solution.
    normalized = matrix.astype(float) / den
    A = np.column_stack((normalized, normalized.sum(axis=1)))
    sums = np.column_stack((np.repeat(np.eye(B, dtype=np.int64), M, axis=1), np.full(B, M)))
    lp = linprog(np.r_[np.zeros(B*M), -1.], A_ub=-A, b_ub=np.full(K, -float(target / den)),
                 A_eq=sums, b_eq=np.ones(B), method="highs-ds",
                 options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
    if not lp.success:
        return {"certified": False, "solver_status": int(lp.status)}
    active = np.flatnonzero(lp.x > 1e-10)
    rows = sums[:, active].tolist()
    rhs = [sp.Integer(1)] * B
    near = np.argsort(lp.ineqlin.residual)
    for j in near:
        if lp.ineqlin.residual[j] > 1e-7:
            break
        rows.append([int(matrix[j, i]) if i < B*M else sum(map(int, matrix[j])) for i in active])
        rhs.append(sp.Rational(target.numerator, target.denominator))
    basis = sp.Matrix(rows)
    _, pivots = basis.T.rref()
    if len(pivots) != len(active):
        return {"certified": False, "message": "degenerate basis"}
    sol = basis[list(pivots), :].inv() * sp.Matrix([rhs[j] for j in pivots])
    if any(v < 0 for v in sol):
        return {"certified": False, "message": "negative reconstructed weight"}
    mass = lcm(*(int(a.q) for a in sol))
    y = np.zeros(B*M+1, dtype=object)
    y[active] = [int(v * mass) for v in sol]
    q = (y[:-1] + y[-1]).reshape(B, M)
    require(all(value == mass for value in q.sum(axis=1)), "not a probability measure")
    scores = np.zeros(K, dtype=object)
    for i in range(B):
        for j in range(M):
            if q[i, j] != 0:
                scores += q[i, j] * gap[i, j].astype(object)
    require(F(int(scores.min()), mass) == target, "failed minimax witness")
    return {"certified": True, "mass": mass, "base": y[-1],
            "increments": [[int(j // M), int(j % M), y[j]] for j in active if j < B*M],
            "minimizing_classes": np.flatnonzero(scores == scores.min()).tolist()}


def main(root):
    start, cpu = perf_counter(), process_time()
    votes, labels, _, _ = read(root)
    e = (votes != labels[..., None]).reshape(120, 10).astype(np.int64)
    designs, rules = (json.loads((root / name).read_bytes()) for name in ("BALANCED.json", "ISOLATE.json"))
    out = {}
    for size in ("3", "5"):
        work = designs[size]
        den = work["denominator"]
        weights = np.asarray(work["multiplicities"], dtype=np.int64)
        scale = den * int(weights.sum())
        data = moment_table(e, int(size), work)
        out[size] = {}
        for end, mask in (("all", np.ones_like(labels)), ("low", ~labels), ("high", labels)):
            v = reconstruct(data, work, mask)
            gap = v["paired"] * int(weights.sum()) - (v["paired"] @ weights)[..., None]
            table = {}
            for label in ("all", "low", "high"):
                rule = rules[size][label]["rule"]
                changes = {key: candidate(arr, rule, weights) for key, arr in v.items()}
                low = int(changes["paired"].min(axis=1).sum())
                high = int(changes["paired"].max(axis=1).sum())
                require(low == high and np.array_equal(changes["human"], changes["paired"])
                        and not np.any(changes["mixed"]), "a model term survived reweighting")
                change = F(low, rule["denominator"] * scale)
                table[label] = {"fraction": [change.numerator, change.denominator], "gap": float(change)}
                if end == label:
                    table[label]["lower_witness"] = rational_witness(gap, change * scale, scale)
            out[size][end] = table
        for label in ("all", "low", "high"):
            a, l, h = (F(*out[size][k][label]["fraction"]) for k in ("all", "low", "high"))
            cov = (a-l-h)/2
            out[size][label]["change_in_cross_class_covariance"] = [cov.numerator, cov.denominator]
    out["execution"] = {"elapsed_s": perf_counter()-start, "process_cpu_s": process_time()-cpu}
    return out


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(main(parser.parse_args().root), indent=2))
