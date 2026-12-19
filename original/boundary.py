"""Verify the constructive limit of the three-seat theorem, using no study records."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import factorial
import json
from pathlib import Path
from time import process_time

import numpy as np

OPTIONS = {
    "X": ((0, 1, 4, 5), (0, 2, 3, 6), (1, 2, 3, 7), (4, 5, 6, 7)),
    "Y": ((0, 1, 4, 5), (0, 1, 2, 3), (2, 4, 6, 7), (3, 5, 6, 7)),
}
ORDERS = (("XX", "YY"), ("XY", "YX"))


def schedule(pair, extra):
    rows = []
    for g, choice in enumerate(pair):
        for i, retained in enumerate(OPTIONS[choice]):
            c = 8 + 4 * g + ((1 - i) if choice == "X" and i < 2 else i)
            rows.append((retained + tuple(range(16, 16 + 2*extra)), c))
    return tuple(rows)


def metrics(x):
    total, total2 = x.sum(axis=0), (x*x).sum(axis=0)
    return len(x)*total2 - total*total


def check(width):
    extra = (width - 5)//2
    population = [1]*4 + [0]*4 + [1, 0, 0, 0]*2 + [1, 0]*extra
    all_schedules = {p: schedule(p, extra) for p in ("XX", "YY", "XY", "YX")}
    loads = set()
    for rows in all_schedules.values():
        if any(len(set((*r, c))) != width for r, c in rows):
            raise ValueError("a committee contains a repeated person")
        loads.add(tuple((sum(p in r for r, _ in rows), sum(p == c for _, c in rows))
                        for p in range(len(population))))
    if len(loads) != 1 or Counter(sum((all_schedules[p] for p in ORDERS[0]), ())) != Counter(
            sum((all_schedules[p] for p in ORDERS[1]), ())):
        raise ValueError("named loads or role-specific one-item distribution changed")
    people = np.asarray(population, dtype=np.int64)
    judge = np.array(list(product((0,1), repeat=8)), dtype=np.int64)
    moments = []
    for lottery in ORDERS:
        old, mixed = [], []
        for choice in lottery:
            rows = all_schedules[choice]
            votes = people[np.array([r for r,_ in rows])].sum(axis=1)
            outgoing = people[np.array([c for _,c in rows])]
            # Enumerate the 28 possible placements for the two rows
            # with tied retained votes. Each represents 2!*6! row orders.
            tie = np.flatnonzero(votes == width//2)
            other = list(np.flatnonzero(votes != width//2))
            if len(tie) != 2 or factorial(2)*factorial(6)*28 != factorial(8):
                raise ValueError("permutation multiplicity changed")
            for subset in combinations(range(8), 2):
                order = np.empty(8, dtype=int)
                order[list(subset)] = tie
                order[[i for i in range(8) if i not in subset]] = other
                old.append(int(np.count_nonzero(votes[order] + outgoing[order] > width//2)))
                mixed.append((votes[order] + judge > width//2).sum(axis=1))
        H = np.array(old)[:, None]
        G = np.stack(mixed)
        moments.append((G.sum(axis=0), metrics(H), metrics(G), metrics(G-H)))
        if not np.all(H == 4):
            raise ValueError("different human totals")
    delta = [(right-left) for left, right in zip(*moments, strict=True)]
    scale = len(old)**2
    if any(np.any(x != value) for x, value in zip(delta, (0, 0, -scale, -scale), strict=True)):
        raise ValueError("model column violates exact prediction")
    return {"seats": width, "named_people": len(people), "items": 8, "model_columns": len(judge),
            "weighted_placements_per_lottery": len(old), "permutations_per_placement": factorial(2)*factorial(6),
            "same_role_marginals_and_loads": True, "same_mixed_mean": True,
            "human_total": 4, "delta_human_variance": 0,
            "delta_mixed_variance": int(F(int(delta[2][0]), scale)),
            "delta_paired_variance": int(F(int(delta[3][0]), scale))}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.parse_args()
    start = process_time()
    out = {"examples": [check(s) for s in (5, 7, 9, 11)], "process_cpu_s": process_time()-start}
    print(json.dumps(out, indent=2))
