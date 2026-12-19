"""Rational geometry of workload-matched three-seat minimax solutions."""

from argparse import ArgumentParser
from fractions import Fraction as F
import json
from pathlib import Path
from time import process_time

import numpy as np

from cohort import read
from identities import overlap_kernel, role_counts
from verify import require


def determinant(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def geometry(root):
    start = process_time()
    work = json.loads((root / "BALANCED.json").read_bytes())["3"]
    raw = json.loads((root / "MEASURED.json").read_bytes())["3"]["Qwen3-1.7B"]
    rules = json.loads((root / "ISOLATE.json").read_bytes())["3"]
    votes, gold, _, _ = read(root)
    matrices = [overlap_kernel(row.astype(int)) for row in (votes != gold[..., None])]
    counts = role_counts(work)
    weights = work["multiplicities"]
    mean = [sum(w * v for w, v in zip(weights, coordinate, strict=True)) / sum(weights)
            for coordinate in zip(*counts, strict=True)]
    out = {"uniform_approx": list(map(float, mean)), "uniform": list(map(str, mean))}
    for end, mask in (("all", np.ones_like(gold)), ("low", ~gold), ("high", gold)):
        y = raw[end]["human"]["class_numerators"]
        face = [j for j, val in enumerate(y) if val == min(y)]
        rule = rules[end]["rule"]
        mass = {i:F(w, rule["denominator"]) for i,w in rule["weights"]}
        require(sum(mass.values()) == 1 and all(w>0 and i in face for i,w in mass.items()), "off the face")
        require([sum(w * counts[i][k] for i,w in mass.items()) for k in (0,1)] == mean, "moment mismatch")
        area = determinant(*[counts[i] for i in mass])
        require(area != 0, "zero-area combination")
        pairs, linear = 0, 0
        for row, (a,b) in zip(mask, matrices, strict=True):
            active = np.flatnonzero(row).tolist()
            for i in active:
                pairs += sum(a[i][j] != 0 for j in active if j<i)
                linear += int(sum(b[i][j] for j in active if j!=i) != 0)
        out[end] = {"human_minimizer_classes": face, "nonzero_pair_terms": pairs, "nonzero_linear_terms": linear,
                    "support": {str(i):[str(counts[i][0]),str(counts[i][1]),str(p)] for i,p in mass.items()},
                    "signed_double_area":str(area)}
    out["cpu_s"] = process_time()-start
    return out


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(geometry(parser.parse_args().folder), indent=2))
