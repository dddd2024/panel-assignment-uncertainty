"""Disentangle variance changes in the original and replacement panels."""

from argparse import ArgumentParser
import json
from math import lcm
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import sympy as sp

from balanced import features, products, states, templates, terms
from cohort import read
from measured import get
from mixtures import dual


def exact_rule(counts, active, weight, seed):
    # Match the retained intersection distribution. Within each
    # intersection, match the total count of directed cross roles.
    support = [i for i, _ in seed["mixture"]]
    x, h = np.divmod(active, 5)
    rows = [np.ones(len(weight), dtype=np.int64)]
    for level in np.unique(h):
        rows += [counts @ (h == level), counts @ (x * (h == level))]
    A = sp.Matrix(np.stack(rows).tolist())
    B = sp.Matrix(weight.tolist())
    W = int(weight.sum())
    choice, free = A[:, support].gauss_jordan_solve(A * B / W)
    if free.rows or any(x < 0 for x in choice):
        raise ValueError("the selected support does not determine a design")
    den = lcm(*(int(v.q) for v in choice))
    y = sp.zeros(len(weight), 1)
    for i, value in zip(support, choice, strict=True):
        y[i] = int(value * den)
    if sum(y) != den or A * (W * y - den * B) != sp.zeros(A.rows, 1):
        raise ValueError("integer role signature failed")
    raw = [(j, int(y[j])) for j in support if y[j]]
    return {"weights": raw, "denominator": den,
            "preserved_statistics": len(rows), "selected_rank": int(A[:, support].rank())}


def check_delta(v, rule, weights, den):
    V = v.astype(np.int64)
    common = V @ weights
    num = sum(V[..., j].astype(object) * t for j, t in rule["weights"])
    delta = num * int(weights.sum()) - rule["denominator"] * common.astype(object)
    divisor = den * int(weights.sum()) * rule["denominator"]
    low, high = int(delta.min(axis=1).sum()), int(delta.max(axis=1).sum())
    return {"min": low, "max": high, "denominator": divisor, "range": [low/divisor, high/divisor]}


def main(root):
    start, cpu = perf_counter(), process_time()
    votes, truth, _, meta = read(root)
    before = get(root, "BALANCED.json", meta)
    seeds = json.loads((root / "MIXTURES.json").read_bytes())
    report = {}
    for seats in (3, 5):
        key = str(seats)
        counts, weight, active, _, _, _, _ = templates(seats)
        if not np.array_equal(counts, before[key]["histograms"]):
            raise ValueError("class order changed")
        c, r, category, sizes, den = states(seats, active)
        f = features(votes != truth[..., None], seats, c, r)
        kernels = {k: products(v, category, active) for k, v in f.items()}
        report[key] = {}
        for label, mask in (("all", np.ones_like(truth)), ("low", ~truth), ("high", truth)):
            rule = exact_rule(counts, active, weight, seeds[key][label]["primal"])
            results = {"rule": rule}
            tables = {}
            for field in f:
                base, slopes, _ = terms(f[field], kernels[field], mask, sizes, den)
                tables[field] = base[:, :, None] + slopes @ counts.T
            tables["paired_less_human"] = tables["paired"] - tables["human"]
            tables["twice_covariance"] = tables["mixed"] - tables["paired_less_human"]
            for field, table in tables.items():
                results[field] = check_delta(table, rule, weight, den)
            if (results["paired"] != results["human"] or results["mixed"]["range"] != [0., 0.]
                    or results["twice_covariance"]["range"] != [0., 0.]):
                raise ValueError("replacement-dependent term remained")
            # Seek an exact dual certificate for *any* lottery, after
            # subtracting the change in original human-panel variance.
            for name in ("paired_less_human", "mixed"):
                results["dual_" + name] = dual(tables[name], counts)
            report[key][label] = results
    report["execution"] = {"numpy": np.__version__, "sympy": sp.__version__,
                           "elapsed_s": perf_counter() - start, "process_cpu_s": process_time() - cpu}
    return report


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(main(parser.parse_args().root), indent=2))
