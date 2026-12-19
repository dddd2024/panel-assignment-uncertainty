"""Check the two overlap coefficients against all 64 columns of each six-item block."""

from argparse import ArgumentParser
from fractions import Fraction as F
from itertools import combinations
import json
from math import comb
from pathlib import Path
from time import process_time

import numpy as np

from cohort import read
from verify import moment_table, reconstruct


def overlap_kernel(e):
    n = e.shape[1]
    pair = np.asarray(list(combinations(range(n), 2)))
    triple = np.asarray(list(combinations(range(n), 3)))
    z = (e[:, pair].sum(axis=2) == 1).astype(np.int64)
    h = (e[:, triple].sum(axis=2) >= 2).astype(np.int64)
    incidence = (np.arange(n)[:, None, None] == pair).any(axis=2).astype(np.int64)
    other = (np.arange(n)[:, None, None] == triple).any(axis=2).astype(np.int64)
    # Integer pair residuals. With degree sums D and total T,
    # h(ab)=Z(ab)-(D_a+D_b)/(n-2)+2T/((n-1)(n-2)).
    scale = (n-1)*(n-2)
    residual = scale*z - (n-1) * (z @ incidence.T @ incidence) + 2*z.sum(axis=1)[:, None]
    if np.any(residual @ incidence.T):
        raise ValueError("additive projection was not removed")
    K = residual @ residual.T
    alpha = [[F(int(K[i, j]) * (n-1), scale**2 * len(pair) * (n-3))
              for j in range(len(e))] for i in range(len(e))]
    beta = [[v * F(2 * int(e[j].sum()) - n, 2 * (n - 4)) for j, v in enumerate(row)]
            for row in alpha]
    for second, flags, target in ((z, incidence, alpha), (h, other, beta)):
        shared = incidence.T @ flags
        numerators, denominators = [], []
        for level in (0, 1, 2):
            test = (shared == level).astype(np.int64)
            numerators.append(z @ test @ second.T)
            denominators.append(int(test.sum()))
        for i in range(len(e)):
            for j in range(len(e)):
                actual = sum(weight * F(int(mat[i, j]), den) for weight, mat, den in
                             zip((1,-2,1), numerators, denominators, strict=True))
                if actual != target[i][j]:
                    raise ValueError("overlap second difference disagrees with residual formula")
    return alpha, beta


def role_counts(design):
    stats = []
    for hist in design["histograms"]:
        pr, pc = 0, 0
        for count, code in zip(hist, design["category_codes"], strict=True):
            x, h = divmod(code, 5)
            pr += count * (h == 2)
            pc += count * (2 if h == 2 else x if h == 1 else 0)
        stats.append((F(pr, 15), F(pc, 30)))
    return stats


def verify_columns(kernels, stats, tables, mask, den):
    common = tables["paired"] - tables["human"]
    mixed = tables["mixed"]
    baseline = stats[0]
    for block, (alpha, beta) in enumerate(kernels):
        used = np.flatnonzero(mask[block]).tolist()
        for m in range(64):
            z = [2 * ((m >> i) & 1) - 1 for i in range(6)]
            quadratic = sum(alpha[i][j] * z[i]*z[j] for i,j in combinations(used, 2)) * F(1,2)
            linear = -sum(beta[i][j] * z[i] for i in used for j in used if i != j)
            for t, (a, b) in enumerate(stats):
                dg = den * (a - baseline[0]) * quadratic
                diff = dg + den * (b - baseline[1]) * linear
                if dg != int(mixed[block, m, t] - mixed[block, m, 0]):
                    raise ValueError("mixed quadratic identity failed")
                if diff != int(common[block, m, t] - common[block, m, 0]):
                    raise ValueError("paired contrast identity failed")
    return len(kernels) * 64 * len(stats)


def main(root):
    start = process_time()
    votes, gold, _, _ = read(root)
    e = (votes != gold[..., None]).astype(int)
    kernels = [overlap_kernel(block) for block in e]
    designs = json.loads((root / "BALANCED.json").read_bytes())
    out = {}
    for key in ("3", "5"):
        design = designs[key]
        den = design["denominator"]
        data = moment_table(e.reshape(120,10), int(key), design)
        summary = {}
        for name, mask in (("all", np.ones_like(gold)), ("low", ~gold), ("high", gold)):
            tables = reconstruct(data, design, mask)
            values = {"mixed": tables["mixed"], "adjusted": tables["paired"] - tables["human"]}
            # Uniform over all 64 model columns in each block.
            row = {}
            for field, v in values.items():
                total = v.sum(axis=(0,1))
                row[field + "_uniform_spread"] = int(total.max() - total.min()) / (64 * den)
                row[field + "_class_range_numerators"] = [int(total.min()), int(total.max())]
                if key == "3" and total.min() != total.max():
                    raise ValueError("fair model identity failed")
            if key == "3":
                row["block_column_class_checks_per_identity"] = verify_columns(
                    kernels, role_counts(design), tables, mask, den)
            summary[name] = row
        out[key] = {"fair_denominator": 64*den, "endpoints": summary}
    out["cpu_s"] = process_time() - start
    return out


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(main(parser.parse_args().root), indent=2))
