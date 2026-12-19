"""Reconstruct legal designs by orbits and second moments by conditional counts.

This verifier imports neither the matrix-products implementation nor an
optimization package. It reads the linked votes and checks integer witnesses.
"""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import comb
from pathlib import Path
from time import process_time, perf_counter

import numpy as np
from cohort import read


def require(ok, message):
    if not ok:
        raise ValueError(message)


def allocations(extra):
    columns = range(4 if extra else 6)
    loads = [3 if extra else 2] * len(columns)
    def generate(d, path):
        if d == 6:
            if sum(loads) == 0:
                yield path
            return
        for a, b in combinations([u for u in columns if (extra or u != d) and loads[u]], 2):
            loads[a] -= 1
            loads[b] -= 1
            yield from generate(d+1, path + ((1 << a) | (1 << b),))
            loads[a] += 1
            loads[b] += 1
    return set(generate(0, ()))


def orbit_counts():
    core = allocations(False)
    extra = allocations(True)
    index = list(permutations(range(6)))
    maps = [{mask: sum((1 << p[k]) for k in range(6) if mask >> k & 1)
             for mask in range(64)} for p in index]
    summaries = {3: Counter(), 5: Counter()}
    groups = 0
    while core:
        row = min(core)
        orbit = set()
        for p, masks in zip(index, maps, strict=True):
            compiled = [0] * 6
            for i in range(6):
                compiled[p[i]] = masks[row[i]]
            orbit.add(tuple(compiled))
        require(orbit <= core, "incomplete permutation orbit")
        core -= orbit
        groups += 1
        for seats, tail in ((3, [(0,) * 6]), (5, extra)):
            for add in tail:
                full = [a + 64 * b for a, b in zip(row, add, strict=True)]
                histogram = [0] * 15
                for i in range(6):
                    for j in range(i):
                        cross = ((full[i] >> j) & 1) + ((full[j] >> i) & 1)
                        histogram[5 * cross + (full[i] & full[j]).bit_count()] += 1
                summaries[seats][tuple(histogram)] += len(orbit)
    return summaries, groups


def drawing(good, total, chosen, successes):
    if not 0 <= successes <= chosen <= total or good < successes or total-good < chosen-successes:
        return 0
    return comb(good, successes) * comb(total-good, chosen-successes)


def other_panel(seats, label):
    # Given the first outgoing person's vote, the number of first
    # retained voters with error votes on item j, and the total number
    # of error votes on item j, count all compatible second panels.
    cross, h = divmod(label, 5)
    r = seats - 1
    outside = 10 - seats
    threshold = seats // 2
    table = np.zeros((2, r+1, 11, 3, 2), dtype=np.int64)
    sizes = set()
    for p in range(2):
        for a in range(r+1):
            for b in range(outside+1):
                whole = p + a + b
                total = 0
                for u in (0, 1):  # first outgoing sits on second as retained
                    v = cross - u  # second outgoing sits on first as retained
                    if v not in (0, 1):
                        continue
                    for z in (0, 1):  # vote of second outgoing
                        cnt = (a if z else r-a) if v else (b if z else outside-b)
                        if not cnt:
                            continue
                        for n1 in range(h+1):
                            own = drawing(a-v*z, r-v, h, n1)
                            for n2 in range(r-u-h+1):
                                other = drawing(b-(1-v)*z, outside-(1-v), r-u-h, n2)
                                ways = cnt * own * other
                                if not ways:
                                    continue
                                total += ways
                                y = u*p + n1 + n2
                                before = int(y+z > threshold)
                                for bit in (0, 1):
                                    after = int(y+bit > threshold)
                                    table[p, a, whole, :, bit] += np.array([before, after, after-before]) * ways
                sizes.add(total)
    require(len(sizes) == 1 and 0 not in sizes, "conditional panel counts changed by votes")
    return table, sizes.pop()


def moment_table(e, seats, design):
    # State enumeration by committees and then member choice.
    committees = [(s, c) for s in combinations(range(10), seats) for c in s]
    n = len(committees)
    total = e.sum(axis=1)
    c = e[:, [v for _, v in committees]].T
    original_count = e[:, np.asarray([s for s, _ in committees])].sum(axis=2).T
    rest = original_count - c
    old = np.repeat((original_count > seats//2)[..., None], 2, axis=2).astype(np.int64)
    new = (rest[..., None] + [0, 1] > seats//2).astype(np.int64)
    first = np.stack((old, new, new-old), axis=2)
    pair_products = []
    for idx, label in enumerate(design["category_codes"]):
        lookup, cardinality = other_panel(seats, label)
        require(n * cardinality == design["pair_counts"][idx], "role orbit size changed")
        second = lookup[c, rest, total]
        # Keep each original block separate. No global state cross product.
        matrix = np.einsum("nbifp,nbjfq->bfipjq", first.reshape(n,20,6,3,2),
                           second.reshape(n,20,6,3,2), dtype=np.int64)
        require(np.array_equal(matrix, matrix.transpose(0,1,4,5,2,3)), "orientation symmetry failed")
        factor = 15 * cardinality * n
        require(design["denominator"] % factor == 0, "non-integral common scale")
        pair_products.append(matrix * (2 * (design["denominator"] // factor)))
    return first.reshape(n,20,6,3,2), np.stack(pair_products)


def reconstruct(data, design, mask):
    first, joint = data
    n, den = len(first), design["denominator"]
    w = np.asarray(design["histograms"], dtype=np.int64)
    totals = first.sum(axis=0)
    diagonal = (first * first).sum(axis=0)
    cols = ((np.arange(64)[:, None] >> np.arange(6)) & 1)
    sums = np.zeros((20, 64, 3), dtype=np.int64)
    squares = np.zeros_like(sums)
    pairs = np.zeros((20, 64, 3, len(joint)), dtype=np.int64)
    for i in range(6):
        active = mask[:, i, None, None]
        sums += totals[:, i][:, :, cols[:, i]].transpose(0, 2, 1) * active
        squares += diagonal[:, i][:, :, cols[:, i]].transpose(0, 2, 1) * active
        for j in range(i):
            # Integer coefficients for the four pairs of candidate votes.
            block = joint[:, :, :, i, :, j, :]
            pair = block[:, :, :, cols[:, i], cols[:, j]].transpose(1, 3, 2, 0)
            pairs += pair * (mask[:, i] & mask[:, j])[:, None, None, None]
    base = squares * (den // n) - sums * sums * (den // (n*n))
    out = base[..., None] + pairs @ w.T
    return {name: out[:, :, field] for field, name in enumerate(("human", "mixed", "paired"))}


def equalizer(v, proof):
    require(proof["dual_status"] == 0 and proof["full_support"], "no full-support witness")
    den, common = proof["probability_denominator"], proof["common_numerator"]
    require(0 < common and 64 * common <= den, "invalid common mass")
    masses = [64 * common] * 20
    expectation = common * v.sum(axis=(0,1)).astype(object)
    for block, bits, increment in proof["increments"]:
        require(increment >= 0 and 0 <= block < 20 and 0 <= bits < 64, "invalid mass")
        masses[block] += increment
        expectation += increment * v[block, bits].astype(object)
    require(all(x == den for x in masses), "incorrect block normalizer")
    require(all(x == proof["numerator_equalized"] for x in expectation), "failed dual equality")


def exact_spread(v, weights, claim):
    # Use an integer screening bound, then test the surviving pairs
    # exactly at the claimed lower endpoint.
    a, b = claim["relative_lower"]
    w = int(weights.sum())
    u = v @ weights
    require(int(u.min(axis=1).sum()) > 0, "ratio requires a positive denominator")
    penalty = np.array((u.astype(object) * a) // (w*b), dtype=np.int64)
    first, second = np.where(~np.eye(len(weights), dtype=bool))
    screen = np.zeros(len(first), dtype=np.int64)
    for i in range(20):
        for j in range(0, len(first), 3000):
            key = slice(j, j+3000)
            screen[key] += (v[i].T[first[key]] - v[i].T[second[key]] - penalty[i]).max(axis=1)
    survivors = np.flatnonzero(screen >= 0)
    require(len(survivors) > 0, "no maximizing templates")
    best = None
    for q in survivors:
        diff = v[:, :, first[q]] - v[:, :, second[q]]
        score = (diff.astype(object) * (w*b) - u.astype(object) * a).max(axis=1).sum()
        best = score if best is None else max(best, score)
    require(best == 0, "candidate ratio is not the exact maximum")
    return {"checked_ordered_pairs": len(first), "after_integer_filter": len(survivors),
            "exact_peak_fraction": [a, b], "peak_percent": 100*a/b}


def main(root):
    start, cpu = perf_counter(), process_time()
    vote, truth, _, meta = read(root)
    raw = {name: json.loads((root / (name + ".json")).read_bytes()) for name in
           ("BALANCED", "MIXTURES", "ISOLATE", "MEASURED", "QWEN17", "QWEN06")}
    require(raw["BALANCED"]["cohort"] == json.loads(json.dumps(meta)), "source changed")
    orbits, groups = orbit_counts()
    output = {"core_orbits": groups, "inputs": {name: sha256((root / (name + ".json")).read_bytes()).hexdigest()
                                               for name in raw}}
    e = (vote != truth[..., None]).reshape(120, 10).astype(np.int64)
    for key in ("3","5"):
        design = raw["BALANCED"][key]
        counted = {tuple(row[k] for k in design["category_codes"]): count for row, count in orbits[int(key)].items()}
        require(len(counted) == len(orbits[int(key)]) and
                counted == dict(zip(map(tuple, design["histograms"]), design["multiplicities"], strict=True)),
                "orbit counts differ from table enumeration")
        data = moment_table(e, int(key), design)
        weights = np.array(design["multiplicities"])
        results = {"classes": len(counted), "raw_templates": sum(counted.values()), "checked_duals": 0,
                   "checked_model_variances": 0}
        for endpoint, mask in (("all", np.ones_like(truth)), ("low", ~truth), ("high", truth)):
            tables = reconstruct(data, design, mask)
            v = tables["paired"]
            gap = v * int(weights.sum()) - (v @ weights)[..., None]
            require(gap.min(axis=1).sum(axis=0).tolist() == design[endpoint]["min_gap_numerators"] and
                    gap.max(axis=1).sum(axis=0).tolist() == design[endpoint]["max_gap_numerators"],
                    "sharp column range mismatch")
            for source in ("QWEN17", "QWEN06"):
                trial = raw[source]
                model = trial["model"]["model"]
                column = np.array([sum(row["upper_minus_lower"]) > 0 for row in trial["records"]])
                index = (column.reshape(20,6) != truth) @ (1 << np.arange(6))
                for field, vv in tables.items():
                    expected = raw["MEASURED"][key][model][endpoint][field]["class_numerators"]
                    require(vv[np.arange(20), index].sum(axis=0).tolist() == expected, "model variance changed")
                    results["checked_model_variances"] += len(expected)
            target = raw["ISOLATE"][key][endpoint]
            equalizer(tables["mixed"], target["dual_mixed"])
            equalizer(v - tables["human"], target["dual_paired_less_human"])
            results["checked_duals"] += 2
            choice = target["rule"]
            for role, matrix in tables.items():
                delta = (sum(matrix[:, :, j].astype(object) * p for j, p in choice["weights"]) * int(weights.sum())
                         - (matrix @ weights).astype(object) * choice["denominator"])
                require(delta.min(axis=1).sum() == target[role]["min"] and
                        delta.max(axis=1).sum() == target[role]["max"], "exact mixture mismatch")
            if endpoint == "all":
                results["spread"] = exact_spread(v, weights, raw["MIXTURES"][key][endpoint]["spread"])
        output[key] = results
    output["execution"] = {"numpy": np.__version__, "elapsed_s": perf_counter()-start,
                           "process_cpu_s": process_time()-cpu}
    return output


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(main(parser.parse_args().root), indent=2))
