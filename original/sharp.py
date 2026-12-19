"""Constructive boundaries for row symmetry and committee size. No study votes."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
import json
from math import comb
from pathlib import Path
from time import process_time

import numpy as np

from verify import require


def no_symmetry():
    # Each of two coins controls two rows. The first two rows have
    # unanimous retained voters. The last two have divided voters.
    bits = np.array(list(product((0,1), repeat=4)), dtype=int)
    votes = np.array([[1,1,0,0], [1,1,0,0], [0,1,0,1], [0,1,0,1]])
    outcomes = []
    laws = []
    for coin_pairs in (((0,0),(1,1)), ((0,1),(1,0))):
        decisions, law = [], [Counter() for _ in range(4)]
        for s, t in coin_pairs:
            rows = [None] * 4
            for i, coin in enumerate((s, t)):
                rows[i] = ((0,1) if coin else (2,3), 4 + 2*i + 1-coin)
                rows[i+2] = ((2,3) if coin else (0,1), 4 + 2*i + coin)
            require(sorted(c for _, c in rows) == list(range(4,8)), "outgoing workload")
            require(Counter(x for keep,_ in rows for x in keep) == Counter({j:2 for j in range(4)}),
                    "retained workload")
            kept = np.array([votes[j, list(k)].sum() for j,(k,c) in enumerate(rows)])
            departing = np.array([1-(c%2) for k,c in rows])
            require(int(np.count_nonzero(kept+departing >= 2)) == 2, "old total differs")
            decisions.append((kept + bits >= 2).sum(axis=1))
            for j, pair in enumerate(rows):
                law[j][pair] += 1
        outcomes.append(np.asarray(decisions))
        laws.append(law)
    require(laws[0] == laws[1], "single row law changed")
    require(np.array_equal(outcomes[0].sum(axis=0), outcomes[1].sum(axis=0)), "means changed")
    require(np.all(outcomes[0].var(axis=0) - outcomes[1].var(axis=0) == 1), "unequal shifts")
    return {"items": 4, "people": 8, "columns": len(bits), "delta_paired": -1, "delta_mixed": -1}


def classify(core, extra):
    rows = np.column_stack((core, extra))
    cross = core + core.T
    same = rows @ rows.T
    return tuple(np.bincount((5*cross + same)[np.triu_indices(6, 1)], minlength=15).tolist())


def representatives(target):
    # Recover a real template for each requested histogram without selecting
    # any actual human ratings. The other verifier enumerates the family.
    from balanced import tables
    core, extras = tables(6), tables(4)
    summary = extras @ extras.transpose(0,2,1)
    unique = np.unique(summary, axis=0, return_index=True)[1]
    out = {}
    for c in core:
        for position in unique:
            x = extras[position]
            key = classify(c, x)
            if key in target:
                out[target[key]] = np.column_stack((c,x))
            if len(out) == len(target):
                return out
    raise ValueError("unattainable template")


def five(root):
    d = json.loads((root / "BALANCED.json").read_bytes())["5"]
    targets = {}
    for key in (12, 123):
        hist = np.zeros(15, dtype=int)
        hist[d["category_codes"]] = d["histograms"][key]
        targets[tuple(hist)] = key
    designs = representatives(targets)
    error_sets = np.zeros((comb(10, 5), 10), dtype=np.int64)
    error_sets[np.arange(len(error_sets))[:,None], np.asarray(list(combinations(range(10),5)))] = 1
    # Enumerate all 252 possible sets of error voters and all 720 row orders.
    # All six items have the same five error voters. Only the weight of a
    # column matters by exchangeability. Check each of the 64 columns below.
    orders = np.array(list(permutations(range(6))))
    moments = {}
    for key, r in designs.items():
        require(np.all(r.sum(axis=1)==4) and r.sum(axis=0).tolist()==[2]*6+[3]*4, "wrong loads")
        require(np.all(np.diag(r[:,:6])==0), "repeated role")
        keep = error_sets @ r.T
        old = (keep + error_sets[:,:6] >= 3).sum(axis=1)
        by_count = []
        for j in range(7):
            new = ((keep[:,orders] + (np.arange(6) < j)) >= 3).sum(axis=2)
            def var(y):
                return F(int((y*y).sum())*y.size - int(y.sum())**2, y.size**2)
            by_count.append((var(old), var(new), var(new - old[:,None])))
        moments[key] = by_count
    out = []
    for j in range(7):
        delta = [a-b for a,b in zip(moments[12][j], moments[123][j], strict=True)]
        same = comb(j, 2) + comb(6-j, 2)
        value = F(-2*same, 15*252)
        require(delta == [0,value,value], "enumeration disagrees with the five-seat identity")
        out.append({"weight": j, "columns": comb(6,j), "delta": str(value)})
    require(sum(x["columns"] for x in out) == 64, "incomplete model range")
    return {"uniform_rater_error_sets": len(error_sets), "row_orders": len(orders),
            "retained_sets": {k: [np.flatnonzero(row).tolist() for row in v] for k,v in designs.items()},
            "delta_human_variance": 0, "delta_mixed_and_paired": out}


def check_family(seats):
    # Two original groups, T and U, differ at two people each. Every
    # switch exchanges the two designated outgoing members, one per group.
    k = (seats-1)//2
    n = 2*k + 6
    eligible = list(range(n))
    core = eligible[:2*k-1]
    t = core + eligible[2*k-1:2*k+1]
    u = core + eligible[2*k+1:2*k+3]
    # Conditional on a and b voting differently, fix a's vote at 1.
    count = Counter()
    for others in combinations(eligible[2:], k+2):
        ones = {0,*others}
        first, second = (sum(x in ones for x in names) for names in (t,u))
        def modes(x,y):
            return int(x>k)+int(y>k), int(x==k)+int(y==k)
        X, Y = modes(first-1,second), modes(first,second-1)
        count[(X[0]-Y[0], X[1]-Y[1])] += 1
    C = comb(2*k-3,k-1)
    D = comb(2*k-3,k-3) if k>=3 else 0
    a, b = 10*C + 14*D, 24*C
    diffs = []
    for j in range(9):
        p = F(j,8)
        eq = sum(freq*((dg+p*dt)**2 - dt*dt*p*(1-p)/7) for (dg,dt),freq in count.items())
        closed = a*(p*p+(1-p)**2) + b*(2*p-1)**2 - (2*a+4*b)*p*(1-p)/7
        require(eq == closed and eq > 0, "symmetric construction failed")
        probability = F(n,2*(n-1))
        diffs.append(str(4*probability*eq / sum(count.values())))
    return {"seats":seats, "people":n, "a":a, "b":b, "excess_by_weight":diffs}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    opts = parser.parse_args()
    start = process_time()
    result = {"nonexchangeable_three": no_symmetry(), "same_family_five": five(opts.root),
              "uniform_renaming": [check_family(s) for s in (5,7,9,11,13)]}
    result["cpu_s"] = process_time() - start
    print(json.dumps(result, indent=2))
