"""Try to disprove simultaneous five-seat transfer, without fitting a new schedule."""

from argparse import ArgumentParser
from fractions import Fraction as F
from math import lcm
from pathlib import Path
from time import process_time
import json

import numpy as np
from scipy.optimize import linprog
import sympy as sp

from balanced import products, templates, states
from check_transfer import reread
from verify import require


def stress_rows(root):
    groups = [b for b in reread(root) if b[2].shape[1] == 10]
    waves = np.array([b[0] for b in groups])
    gold = np.stack([b[1] for b in groups])
    e = np.stack([b[2] for b in groups]).reshape(-1,10)
    counts, weights, codes, *_ = templates(5)
    c, r, category, pairs, den = states(5, codes)
    # Conditional on the number of positive bits among six, all
    # permutations are equally likely. Use the two-bit law directly.
    retained = r @ e.T
    original = retained + e.T[c] >= 3
    score = (retained[...,None] + np.arange(2) >= 3).astype(np.int64) - original[...,None]
    joint = products(score, category, codes)
    rows, labels = [], []
    for wave in ("1","2","3","4"):
        for end, take in (("all",np.ones_like(gold)),("low",~gold),("high",gold)):
            selected = take & (waves[:,None] == wave)
            off = selected[:, :, None] & selected[:, None, :] & ~np.eye(6,dtype=bool)
            # The diagonal and means cancel across classes, as in the
            # original controlled design.
            channel = []
            for matrix, multiplicity in zip(joint, pairs, strict=True):
                lookup=matrix.reshape(len(groups),6,2,len(groups),6,2)
                indices=np.arange(len(groups))
                same_block=lookup[indices,:,:,indices,:,:]
                conditional = np.einsum("biujv,bij->uv",same_block,off.astype(np.int64))
                channel.append(conditional * (den // (15 * int(multiplicity))))
            channel = np.stack(channel)
            for mode in ("fair", *range(7)):
                if mode == "fair":
                    law = np.full((2,2),15)
                else:
                    a,b = mode,6-mode
                    law = np.array([[2*b*(b-1),2*b*a],[2*a*b,2*a*(a-1)]])
                require(law.sum()==60, "incorrect bit mixture")
                terms = (channel*law).sum(axis=(1,2))
                rows.append(counts @ terms)
                labels.append((wave,end,mode))
    return np.stack(rows),labels


def test(values, names):
    # Include positive mass on the fair law for each chosen wave and
    # endpoint. This ensures support on all binary columns at once.
    V = values-values[:,:1]
    p = sp.Matrix(V.tolist()).rref()[1]
    A = V[:,list(p)].T
    A = np.vstack((A,np.ones(len(names),dtype=np.int64)))
    base = np.array([int(i[2]=="fair") for i in names])
    A = np.column_stack((A,A@base))
    target = np.r_[np.zeros(len(p)),1.]
    scale = np.maximum(1,np.abs(A).max(axis=1))
    fit = linprog(np.r_[np.zeros(len(names)),-1],A_eq=A/scale[:,None],
                  b_eq=target/scale,method="highs-ds",options={"primal_feasibility_tolerance":1e-9})
    report = {"rank":len(p),"families":len(names),"classes":values.shape[1]}
    if not fit.success:
        return {**report,"result":"unresolved","solver":int(fit.status)}
    ids = np.flatnonzero(fit.x>1e-10)
    basis = sp.Matrix(A[:,ids].tolist())
    solution, free = basis.gauss_jordan_solve(sp.Matrix([0]*len(p)+[1]))
    require(not free.rows and all(x>=0 for x in solution), "inexact probability recovery")
    denominator = lcm(*(int(x.q) for x in solution))
    coeff = np.zeros(len(names)+1,dtype=object)
    coeff[ids] = [int(x*denominator) for x in solution]
    num = coeff[:-1] + coeff[-1] * base.astype(object)
    require(sum(num)==denominator and all(x>=0 for x in num), "not a probability law")
    aggregates = num @ V.astype(object)
    require(not any(aggregates), "one template escaped the certificate")
    return {**report, "result":"exact", "common_fair_weight_positive":bool(coeff[-1]>0),
            "denominator":denominator,"weights":[[*name,n] for name,n in zip(names,num,strict=True) if n]}


if __name__ == "__main__":
    parser=ArgumentParser()
    parser.add_argument("root",type=Path)
    start=process_time()
    values, names=stress_rows(parser.parse_args().root)
    output={}
    for key in ("joint","all","low","high"):
        subset=[i for i,row in enumerate(names) if key=="joint" or row[1]==key]
        output[key]=test(values[subset], [names[i] for i in subset])
    output["cpu_s"]=process_time()-start
    print(json.dumps(output,indent=2))
