"""Frozen workload policies on new workers. No optimization using their votes."""

from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from math import lcm
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd

from balanced import BITS, PAIR, products, templates

SOURCE = "https://raw.githubusercontent.com/KevinRoitero/crowdsourcingTruthfulness/4c82057ae8565322eec1d4649175dad440ca4c68/PAUC2021/"
FILES = {
    "worker-pauc.csv": "37adfb8b5d69c49b966692d052f670b6c91ba31377571ac228a9c86f9354f96e",
    "reference-pauc.csv": "e3c94630484bc8b700383065fe97fad641a6cf1168c54d8eccfc07d51de872b9",
    "BALANCED.json": "3467000e11c40778eba559242b42bb1fae8137bd383b975d82ee6b21703bc7c3",
    "ISOLATE.json": "e4b6255f1959129d2688f417f3a37deae68d141479f05bd216bf640c8c551636",
    "TRADEOFF.json": "93043b4d42444f9b544a580bda26483cdaadf634f94c0203299431b3a03d1d0f",
}
LEVELS = ["pants-on-fire","false","mostly-false","half-true","mostly-true","true"]


def read(root):
    for name, checksum in FILES.items():
        if sha256((root / name).read_bytes()).hexdigest() != checksum:
            raise ValueError("wrong transfer file " + name)
    a = pd.read_csv(root/"worker-pauc.csv", dtype=str, keep_default_na=False, usecols=[
        "worker_id","batch_name","unit_id","try_current","doc_ground_truth_value_y",
        "doc_overall-truthfulness_value","doc_overall-truthfulness_label",
        "doc_ground_truth_source","doc_ground_truth_fact_check_id"])
    g = pd.read_csv(root/"reference-pauc.csv", dtype=str, keep_default_na=False, usecols=[
        "fact_check_source","fact_check_id","fact_check_ground_truth_value","fact_check_ground_truth_label"])
    waves = ["MedicalTask-Set-" + str(i) for i in range(1,5)]
    a = a[a.batch_name.isin(waves)]
    df = a.merge(g, how="left", left_on=["doc_ground_truth_source","doc_ground_truth_fact_check_id"],
                 right_on=["fact_check_source","fact_check_id"], validate="m:1")
    if (len(df) != 2382 or len(g) != 60 or df["worker_id"].nunique()!=397 or df.isna().any().any()
            or df.duplicated(["worker_id","fact_check_id"]).any() or set(df.fact_check_source) != {"politifact"}
            or len(df[["worker_id","batch_name","unit_id","try_current"]].drop_duplicates()) != 397):
        raise ValueError("unique participant and claim links failed")
    for prefix in ("doc_overall-truthfulness", "fact_check_ground_truth"):
        x = df[prefix+"_value"].astype(float)
        if not x.isin(range(6)).all() or not (x.map(lambda i: LEVELS[int(i)]) == df[prefix+"_label"]).all():
            raise ValueError("invalid coding or scale shifted twice")
    if not (df.doc_ground_truth_value_y == df.fact_check_ground_truth_value).all():
        raise ValueError("the independent source label disagrees with stored linkage")
    df["vote"] = df["doc_overall-truthfulness_value"].astype(float) >= 3
    gold = dict(zip(g.fact_check_id,g.fact_check_ground_truth_value.astype(int)>=3,strict=True))
    blocks = []
    seen = set()
    for i, wave in enumerate(waves):
        tab = df[df.batch_name == wave].pivot(index="fact_check_id", columns="worker_id", values="vote")
        grouped = defaultdict(list)
        for key in tab.index:
            grouped[tuple(tab.loc[key].dropna().index)].append(key)
        if len(grouped) != 10 or set(tab.index) != set(gold):
            raise ValueError("incomplete wave")
        for people, keys in sorted(grouped.items(), key=lambda x:sorted(x[1])):
            if len(keys) != 6 or seen.intersection(people):
                raise ValueError("overlapping participants or incomplete task unit")
            seen.update(people)
            y = np.array([gold[k] for k in keys], dtype=bool)
            v = tab.loc[keys,list(people)].to_numpy(dtype=bool)
            blocks.append((i, y, v != y[:, None]))
    if sorted(len(row[2][0]) for row in blocks) != [8,9]+[10]*38:
        raise ValueError("unexpected component sizes")
    return blocks


def rules(root, seats):
    key = str(seats)
    prior = json.loads((root/"BALANCED.json").read_bytes())[key]
    raw = json.loads((root/"ISOLATE.json").read_bytes())[key]
    joint = json.loads((root/"TRADEOFF.json").read_bytes())["three" if seats == 3 else "five_feasible"]
    counts, weight, codes, repeat, even, *_ = templates(seats)
    if counts.tolist() != prior["histograms"] or not np.array_equal(weight, prior["multiplicities"]):
        raise ValueError("different development template family")
    def expectation(probs):
        if sum(probs.values()) != 1 or min(probs.values()) < 0:
            raise ValueError("not a template distribution")
        return [sum(p * int(counts[j,k]) for j,p in probs.items()) for k in range(len(codes))]
    def uniform(w):
        return expectation({j:F(int(x),int(sum(w))) for j,x in enumerate(w) if x})
    result = {"uniform": uniform(weight), "repeat": expectation({repeat:F(1)}),
              "even": uniform(weight*even),
              "joint": expectation({j:F(a,b) for j,a,b in joint["class_shares"]})}
    for name in ("all","high"):
        rule = raw[name]["rule"]
        result[name] = expectation({j:F(x,rule["denominator"]) for j,x in rule["weights"]})
    return codes, result


def variables(e, seats, codes):
    total, _, n = e.shape
    c, r = zip(*[(j, [int(a in keep) for a in range(n)]) for j in range(n)
                 for keep in combinations([a for a in range(n) if j != a], seats-1)], strict=True)
    c, r = np.asarray(c), np.asarray(r, dtype=np.int16)
    overlap = r @ r.T + 5 * (r[:, c] + r[:, c].T)
    overlap[c[:,None]==c[None,:]] = -1
    pairs = [int((overlap == k).sum()) for k in codes]
    if min(pairs) <= 0:
        raise ValueError("one role pattern cannot be reached on this cohort")
    P = len(c)
    den = lcm(P**2, *(15*count for count in pairs))
    table = e.reshape(-1,n).T.astype(np.int16)
    keep = r @ table
    mixed = (keep[...,None] + np.arange(2) > seats//2).astype(np.int16)
    human = np.broadcast_to((keep + table[c] > seats//2).astype(np.int16)[...,None], mixed.shape)
    for name, x in (("human",human), ("mixed",mixed), ("paired",mixed-human)):
        yield name, x.reshape(P,total,6,2), products(x, overlap, codes), pairs, den


def outcomes(v, kernel, pairs, den, mask, policy):
    P, B = v.shape[:2]
    idx = (np.arange(6)[None,:]*2+BITS)[:,None,:] + np.arange(B)[None,:,None]*12
    mean = v.sum(axis=0).ravel()[idx] * mask
    second = ((v*v).sum(axis=0).ravel()[idx] * mask).sum(axis=2)
    raw = (second * (den//P) - mean.sum(axis=2)**2 * (den//(P*P))).T
    fresh = (second * (den//P) - (mean**2).sum(axis=2) * (den//(P*P))).T
    slopes = []
    for cov, count in zip(kernel,pairs,strict=True):
        x = cov[idx[..., PAIR[0]], idx[..., PAIR[1]]]
        active = mask[:, PAIR[0]] & mask[:, PAIR[1]]
        slopes.append(((x*active).sum(axis=2) * (2*(den//(15*count)))).T)
    slopes = np.stack(slopes,axis=-1)
    result = {}
    for name, coef in policy.items():
        scale = lcm(*(x.denominator for x in coef))
        values = raw.astype(object) * scale + slopes.astype(object) @ np.array([int(x*scale) for x in coef],dtype=object)
        result[name] = (values, scale * den)
    result["fresh"] = (fresh.astype(object), den)
    ranges = []
    for block in range(B):
        row = {"mean": (F(int(mean[:,block].sum(axis=1).min()),P), F(int(mean[:,block].sum(axis=1).max()),P))}
        u, normalizer = result["uniform"]
        row["uniform_variance"] = (F(int(min(u[block])),normalizer), F(int(max(u[block])),normalizer))
        for name,(x, scale) in result.items():
            if name == "uniform":
                continue
            d = x[block]*normalizer-u[block]*scale
            if name in ("all","high","joint") and min(d)!=max(d):
                raise ValueError("model invariance did not transfer")
            row[name] = (F(int(min(d)),scale*normalizer), F(int(max(d)),scale*normalizer))
        ranges.append(row)
    return ranges


def collapse(rows):
    total = {}
    for name in rows[0]:
        a,b=(sum(r[name][j] for r in rows) for j in (0,1))
        total[name]={"min": float(a), "max": float(b),
                     "fractions": [[v.numerator,v.denominator] for v in (a,b)]}
    return total


def main(root):
    start,cpu=perf_counter(),process_time()
    blocks=read(root)
    out={"inputs":FILES,"source":SOURCE,"items":60,"new_workers":397,"votes":2382}
    for seats in (3,5):
        codes, policy = rules(root, seats)
        grouped=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        for n in ([8,9,10] if seats==3 else [10]):
            waves, gold, errors=zip(*[row for row in blocks if row[2].shape[1]==n],strict=True)
            y,e = np.stack(gold),np.stack(errors)
            for field, v, joint, pairs, den in variables(e,seats,codes):
                for t,mask in (("all",np.ones_like(y)),("low",~y),("high",y)):
                    records=outcomes(v,joint,pairs,den,mask,policy)
                    for w,row in zip(waves,records,strict=True):
                        grouped[str(w+1)][t][field].append(row)
                        if w==3 and n==10 and seats==3:
                            grouped["4_common"][t][field].append(row)
        result={}
        for wave,endpoints in sorted(grouped.items()):
            group={"blocks":len(endpoints["all"]["paired"])}
            for end, tables in endpoints.items():
                group[end]={k:collapse(v) for k,v in tables.items()}
                for p in ("joint","all","high"):
                    if (group[end]["paired"][p] != group[end]["human"][p]
                            or group[end]["mixed"][p]["fractions"] != [[0,1],[0,1]]):
                        raise ValueError("gap attribution failed")
            group["all_three_strict"] = all(group[t]["paired"]["joint"]["max"] < 0 for t in endpoints)
            result[wave]=group
        out[str(seats)] = result
    out["execution"]={"numpy":np.__version__,"pandas":pd.__version__,"elapsed_s":perf_counter()-start,
                      "process_cpu_s":process_time()-cpu}
    return out


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("root",type=Path)
    print(json.dumps(main(parser.parse_args().root),indent=2,allow_nan=False))
