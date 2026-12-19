"""Verify the endpoint conflict and a shared three-objective minimax rule."""

from argparse import ArgumentParser
from fractions import Fraction as F
import json
from pathlib import Path
from time import process_time

KEYS = ("all", "low", "high")


def trace(v):
    return {"fraction": [v.numerator, v.denominator], "value": float(v)}


def line_tradeoff(table, mass):
    # mass of the total-error rule, remainder on the high-group rule
    return [mass*F(*table[k]["all"]["fraction"]) + (1-mass)*F(*table[k]["high"]["fraction"]) for k in KEYS]


def compose(solutions, p):
    shares = {}
    for k, weight in (("all", p), ("high", 1-p)):
        s = solutions[k]["rule"]
        for j, n in s["weights"]:
            shares[j] = shares.get(j, F(0)) + weight * F(n, s["denominator"])
    if sum(shares.values()) != 1 or min(shares.values()) < 0:
        raise ValueError("invalid mixture")
    return [[int(j), v.numerator, v.denominator] for j, v in sorted(shares.items())]


def main(folder):
    cpu = process_time()
    cert, raw, design, soln = (json.loads((folder / (name+".json")).read_bytes())
                               for name in ("MINIMAX", "MEASURED", "BALANCED", "ISOLATE"))
    h = {}
    for s in ("3", "5"):
        h[s] = {}
        for k in KEYS:
            target = cert[s][k][k]
            if not target["lower_witness"]["certified"]:
                raise ValueError("unverified single-endpoint minimax claim")
            values = raw[s]["Qwen3-1.7B"][k]["human"]["class_numerators"]
            if values != raw[s]["Qwen3-0.6B"][k]["human"]["class_numerators"]:
                raise ValueError("original panel changed with judge")
            count = design[s]["multiplicities"]
            mean = F(sum(a*b for a, b in zip(values, count, strict=True)), sum(count))
            h[s][k] = [(v-mean)/design[s]["denominator"] for v in values]
            if s == "3" and min(h[s][k]) != F(*target["fraction"]):
                raise ValueError("inconsistent baseline-only lower bound")
    a, b = (line_tradeoff(cert["3"], i) for i in (1, 0))
    denominator = b[0] - a[0] + a[2] - b[2]
    p = (b[0] - b[2]) / denominator
    losses = line_tradeoff(cert["3"], p)
    q = (a[2] - b[2]) / denominator
    supporting = [q*u + (1-q)*v for u,v in zip(h["3"]["all"], h["3"]["high"], strict=True)]
    if not (0 <= q <= 1 and min(supporting) == losses[0] == losses[2] == max(losses) < 0):
        raise ValueError("simultaneous minimax lower and upper witnesses do not meet")
    result = {"endpoint_order": KEYS,
              "three": {"overall_policy_weight": trace(p), "dual_overall_weight": trace(q),
                        "class_shares": compose(soln["3"], p), "gaps": list(map(trace, losses)),
                        "lower_bound": trace(min(supporting)), "classes_checked": len(supporting)}}
    # The five-seat example only certifies feasibility, not joint optimality.
    p = F(3,5)
    other = line_tradeoff(cert["5"], p)
    if max(other) >= 0:
        raise ValueError("five-seat example failed")
    result["five_feasible"] = {"overall_policy_weight": trace(p),
                               "class_shares": compose(soln["5"], p), "gaps": list(map(trace, other))}
    result["process_cpu_s"] = process_time() - cpu
    return result


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(main(parser.parse_args().root), indent=2))
