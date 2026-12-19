"""Independent full-committee check, plus a post-hoc separation test across waves."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linprog
import sympy as sp

from verify import require


def reread(root):
    low = {"false", "pants-on-fire", "mostly-false"}
    with (root / "reference-pauc.csv").open(encoding="utf8",newline="") as stream:
        truth = {(r["fact_check_source"],r["fact_check_id"]):r["fact_check_ground_truth_label"] not in low
                 for r in csv.DictReader(stream)}
    people = [defaultdict(dict) for _ in range(4)]
    names = ["MedicalTask-Set-" + str(j) for j in range(1,5)]
    with (root / "worker-pauc.csv").open(encoding="utf8",newline="") as stream:
        for row in csv.DictReader(stream):
            if row["batch_name"] not in names:
                continue
            wave = names.index(row["batch_name"])
            key = row["doc_ground_truth_source"],row["doc_ground_truth_fact_check_id"]
            ratings = people[wave][row["worker_id"]]
            require(key not in ratings and key in truth,"a person-item pair is not unique")
            ratings[key] = (row["doc_overall-truthfulness_label"] not in low) != truth[key]
    require(len(set.union(*(set(v) for v in people))) == 397, "unexpected worker count")
    blocks = []
    for w,rows in enumerate(people):
        groups = defaultdict(list)
        for row in rows.values():
            groups[tuple(sorted(row))].append(row)
        seen = set()
        for ids, voter in groups.items():
            require(not seen.intersection(ids) and len(ids)==6, "bad eligibility component")
            seen.update(ids)
            blocks.append((str(w+1),np.array([truth[i] for i in ids]),
                           np.array([[r[i] for r in voter] for i in ids],dtype=np.int32)))
        require(seen == truth.keys(), "missing task")
    return blocks


def human(block, mask, s):
    # Count human majorities with undistinguished committees, independently
    # of the outgoing-voter computation. All quantities are rational.
    n = block.shape[1]
    subsets = np.array(list(combinations(range(n),s)))
    A = (block[mask][:,subsets].sum(axis=2) > s//2).astype(np.int64)
    z = (np.arange(n)[None,:,None] == subsets[:,None,:]).any(axis=2).astype(np.int16)
    match = z @ z.T
    moments = []
    for h in range(s+1):
        active = (match == h).astype(np.int64)
        totals = A @ active @ A.T
        moments.append(F(int(totals.sum() - totals.trace()),int(active.sum())*15))
    single = F(int(A.sum()),len(subsets))
    return single - single**2,moments


def fair_gap(blocks, s, design):
    n=blocks[0][2].shape[1]
    # Conditional on the roles, twice the fair-column average of the
    # difference is a signed indicator of a retained tie.
    roles = [(C, tuple(u for u in panel if u!=C)) for panel in combinations(range(n),s) for C in panel]
    c, others = (np.asarray(x) for x in zip(*roles,strict=True))
    retained = (np.arange(n)[None,:,None] == others[:,None,:]).any(axis=2).astype(np.int16)
    key = retained @ retained.T + 5 * (retained[:,c]+retained[:,c].T)
    key[c[:,None]==c[None,:]] = -1
    ballots = np.stack([b[2] for b in blocks])
    total = ballots[:,:,others].sum(axis=-1)
    avg2 = (1-2*ballots[:,:,c]) * (total == s//2)
    raw = avg2.reshape(-1,len(c)).astype(float)
    result = {}
    for category in design["category_codes"]:
        event = (key == category).astype(float)
        matrix = raw @ (event @ raw.T)
        require(np.all(matrix == np.rint(matrix)), "noninteger pair product")
        result[category] = matrix.astype(np.int64), int(event.sum())
    out = []
    for b, (_, gold, _) in enumerate(blocks):
        endpoints = {}
        for label, mask in (("all", np.ones(6,dtype=bool)),("low",~gold),("high",gold)):
            ids = b*6 + np.flatnonzero(mask)
            vector = []
            for matrix, count in result.values():
                part = matrix[np.ix_(ids,ids)]
                vector.append(F(int(part.sum()-part.trace()), 4*15*count))
            endpoints[label] = vector
        out.append(endpoints)
    return out


def separate(data):
    # Only search for an impossibility witness, never for a new policy.
    # Within each endpoint the model is averaged uniformly.
    keys = list(data)
    matrix = sp.Matrix([[sp.Rational(x.numerator,x.denominator) for x in data[key]] for key in keys])
    A = matrix.row_join(sp.ones(len(keys),1)).T
    b = sp.zeros(A.rows,1)
    b[-1]=1
    _, idx = A.T.rref()
    rows = A[list(idx),:]
    rhs = b[list(idx),:]
    arr = np.array(rows.tolist(), dtype=float)
    scale = np.maximum(1e-12,np.abs(arr).max(axis=1))
    first = arr / scale[:,None]
    problem = linprog([0]*len(keys)+[-1], A_eq=np.column_stack((first,first.sum(axis=1))),
                      b_eq=np.array(list(rhs),dtype=float)/scale,method="highs-ds")
    if not problem.success:
        return {"status":"no_fair_mixture_certificate","rank":len(idx)}
    chosen = np.flatnonzero(problem.x > 1e-10).tolist()
    support = rows.row_join(rows*sp.ones(len(keys),1))[:,chosen]
    solution, free = support.gauss_jordan_solve(rhs)
    require(free.rows == 0 and all(v>=0 for v in solution), "invalid solution")
    p = sp.zeros(len(keys),1)
    for i,x in zip(chosen,solution,strict=True):
        if i == len(keys):
            p += x*sp.ones(len(keys),1)
        else:
            p[i] += x
    if A*p != b:
        return {"status":"no_exact_extension","rank":len(idx)}
    return {"status":"exact", "rank":len(idx), "positive_all":all(v>0 for v in p),
            "weights": {key: [int(value.p),int(value.q)] for key,value in zip(keys,p,strict=True)}}


def main(root):
    start = process_time()
    benchmarks, policies, merged, raw = (json.loads((root / (name+".json")).read_bytes())
                                         for name in ("BALANCED","ISOLATE","TRADEOFF","TRANSFER"))
    blocks = reread(root)
    out = {}
    for s in (3,5):
        key = str(s)
        design = benchmarks[key]
        rows = design["histograms"]
        w = design["multiplicities"]
        uniform = [F(sum(x * y for x,y in zip(col,w,strict=True)),sum(w)) for col in zip(*rows,strict=True)]
        delta = [[k-u for k,u in zip(row,uniform,strict=True)] for row in rows]
        counts = 0
        averages, same = {}, True
        selected = {"joint": {j:F(x,y) for j,x,y in merged["three" if s==3 else "five_feasible"]["class_shares"]}}
        for rule in ("all","high"):
            info=policies[key][rule]["rule"]
            selected[rule]={j:F(x,info["denominator"]) for j,x in info["weights"]}
        for n in ((8,9,10) if s==3 else (10,)):
            pool = [b for b in blocks if b[2].shape[1]==n]
            fair = fair_gap(pool, s, design)
            for (wname, gold, block), by_end in zip(pool,fair,strict=True):
                for end,mask in (("all",np.ones(6,dtype=bool)),("low",~gold),("high",gold)):
                    offset, values = human(block,mask,s)
                    coefs = [values[q//5+q%5] for q in design["category_codes"]]
                    for group in ([wname,"4_common"] if n==10 and wname=="4" and s==3 else [wname]):
                        vector = averages.setdefault((group,end),[F(0)]*(len(coefs)*2+1))
                        for j,term in enumerate(coefs+by_end[end]+[offset]):
                            vector[j] += term
        empirical = {}
        for (wave,end), vec in averages.items():
            m=len(uniform)
            old = [sum(a*b for a,b in zip(dx,vec[:m],strict=True)) for dx in delta]
            paired = [sum(a*b for a,b in zip(dx,vec[m:2*m],strict=True)) for dx in delta]
            if wave!="4_common":
                empirical[wave+"_"+end]=paired
            same &= old == paired
            before = raw[key][wave][end]
            ref = sum(x*y for x,y in zip(uniform,vec[:m],strict=True)) + vec[-1]
            require(ref == F(*before["human"]["uniform_variance"]["fractions"][0]),"unsigned committee baseline differs")
            for rule, probs in selected.items():
                value = sum(prob*old[t] for t,prob in probs.items())
                fair_value = sum(prob*paired[t] for t,prob in probs.items())
                require(value == fair_value == F(*before["paired"][rule]["fractions"][0]),"policy comparison differs")
                counts += 1
        if s == 3:
            require(same, "three-seat identity failed")
        out[key] = {"independent_transfer_checks":counts, "all_fair_gaps_equal_human":bool(same),
                    "all_endpoints":separate(empirical),
                    "per_endpoint":{name:separate({k:v for k,v in empirical.items() if k.endswith("_"+name)})
                                    for name in ("all","low","high")}}
    out["process_cpu_s"] = process_time()-start
    return out


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(main(parser.parse_args().root), indent=2))
