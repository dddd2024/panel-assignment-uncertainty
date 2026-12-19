"""Check cross-wave rational certificates without importing any optimizer."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from fractions import Fraction as F
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from time import process_time

import numpy as np

from verify import moment_table, reconstruct, require


def collect(root):
    with (root/"reference-pauc.csv").open(encoding="utf-8-sig",newline="") as f:
        truth = {(r["fact_check_source"],r["fact_check_id"]): int(r["fact_check_ground_truth_value"])>=3
                 for r in csv.DictReader(f)}
    names = ["MedicalTask-Set-"+str(j) for j in range(1,5)]
    counts = [defaultdict(dict) for _ in names]
    with (root/"worker-pauc.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["batch_name"] not in names:
                continue
            key = (r["doc_ground_truth_source"], r["doc_ground_truth_fact_check_id"])
            j = names.index(r["batch_name"])
            person = r["worker_id"]
            value = (float(r["doc_overall-truthfulness_value"])>=3) != truth[key]
            require(person not in counts[j][key], "duplicated vote")
            counts[j][key][person] = value
    groups = []
    for w,items in enumerate(counts):
        by_people = defaultdict(list)
        for k,people in items.items():
            by_people[tuple(sorted(people))].append(k)
        for people,keys in by_people.items():
            g=np.array([truth[k] for k in keys])
            e=np.array([[items[k][p] for p in people] for k in keys],dtype=np.int64)
            groups.append((str(w+1),g,e))
    return groups


def verify_five(root, groups, design):
    witness=json.loads((root/"FIVE_EQUALIZER.json").read_bytes())["joint"]
    den=witness["denominator"]
    require(sum(row[-1] for row in witness["weights"])==den, "invalid mixture")
    coeffs=defaultdict(lambda:np.zeros(64,dtype=object))
    full=set()
    for w,endpoint,mode,x in witness["weights"]:
        require(x>0, "negative mass")
        if mode=="fair":
            full.add((w,endpoint))
        for j in range(64):
            if mode=="fair" or j.bit_count()==mode:
                coeffs[w,endpoint][j] += F(x,64 if mode=="fair" else comb(6,mode))
    require(len(full)==12, "incomplete fair component")
    scores=np.zeros(len(design["multiplicities"]),dtype=object)
    blocks=[b for b in groups if b[2].shape[1]==10]
    require(len(blocks)==38, "ineligible secondary subset")
    for start in (0,20):
        part=blocks[start:start+20]
        g=np.zeros((20,6),dtype=bool)
        E=np.zeros((20,6,10),dtype=np.int64)
        for i,(_,gold,e) in enumerate(part):
            g[i]=gold
            E[i]=e
        matrix=moment_table(E.reshape(120,10),5,design)
        for endpoint, mask in (("all",np.ones_like(g)), ("low",~g), ("high",g)):
            terms=reconstruct(matrix,design,mask)["paired"]
            for i,(w,_,_) in enumerate(part):
                q=coeffs[w,endpoint]
                # Weight all columns explicitly. Clear the common denominator
                # of the within-block probability vectors by multiplying by 960.
                q960=np.array([int(960*z) for z in q],dtype=object)
                require(all(v==960*z for v,z in zip(q960,q,strict=True)),"non-integral weight")
                scores += q960 @ terms[i].astype(object)
    require(all(a==scores[0] for a in scores), "nonzero cross-wave difference")
    return {"checks":len(scores),"eligible_blocks":len(blocks),"full_support_endpoints":len(full),
            "common_value":str(F(int(scores[0]),960*den*design["denominator"]))}


def verify_three(root, groups, design):
    # Theorem 1 reduces the uniform model average to ordinary human
    # variance differences. Count pairs of complete human committees.
    from itertools import combinations
    wts=json.loads((root/"CHECK_TRANSFER.json").read_bytes())["3"]["all_endpoints"]["weights"]
    require(len(wts)==12 and sum(F(*s) for s in wts.values())==1 and min(F(*s) for s in wts.values())>0,
            "incomplete endpoint weights")
    co=[F(0)]*4
    for wave,gold,e in groups:
        n=e.shape[1]
        panels=np.array(list(combinations(range(n),3)))
        h=(e[:,panels].sum(axis=2)>=2).astype(int)
        occurrence=np.eye(n,dtype=np.int64)[panels].sum(axis=1)
        overlaps=occurrence @ occurrence.T
        for t in range(4):
            active=(overlaps==t).astype(np.int64)
            sums=h @ active @ h.T
            for endpoint, mask in (("all",np.ones_like(gold)),("low",~gold),("high",gold)):
                y=sums[mask][:,mask]
                co[t]+=F(*wts[wave+"_"+endpoint])*F(int(y.sum()-y.trace()),15*int(active.sum()))
    values=[sum(a*co[i//5+i%5] for a,i in zip(row,design["category_codes"],strict=True))
            for row in design["histograms"]]
    require(len(set(values))==1,"three-seat dual failed")
    return {"checks":len(values),"eligible_blocks":len(groups),"full_support_endpoints":len(wts),
            "weighted_human_cross_term":str(values[0])}


def main(root):
    start=process_time()
    groups=collect(root)
    designs=json.loads((root/"BALANCED.json").read_bytes())
    output={"3":verify_three(root,groups,designs["3"]), "5":verify_five(root,groups,designs["5"])}
    output["inputs"]={p:sha256((root/p).read_bytes()).hexdigest() for p in
                      ("worker-pauc.csv","reference-pauc.csv","BALANCED.json","CHECK_TRANSFER.json","FIVE_EQUALIZER.json")}
    output["cpu_s"]=process_time()-start
    return output


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("root",type=Path)
    print(json.dumps(main(parser.parse_args().root),indent=2))
