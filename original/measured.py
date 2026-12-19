"""Evaluate frozen voting columns and verify exact schedule moments."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from balanced import (BITS, features, products, states, templates, terms)
from cohort import read

FILES = {
    "BALANCED.json": "3467000e11c40778eba559242b42bb1fae8137bd383b975d82ee6b21703bc7c3",
    "QWEN17.json": "0d4b3a95d93711145a82f4cc3869e16280a3cefbb8978aeb72f66749533d385b",
    "QWEN06.json": "6f0923b3b1ecd4ac417b400d7714431128dab812b13d6d1903767c43d504c4e8",
}


def get(root, filename, meta):
    raw = (root / filename).read_bytes()
    d = json.loads(raw)
    if sha256(raw).hexdigest() != FILES[filename]:
        source = root / "archive" / filename
        if not source.is_file():
            raise ValueError("input differs from archive. Provide the original file under INPUT/archive")
        validate_replay(filename, d, source.read_bytes())
    # Source URL/checksum tuples are arrays after a JSON round trip.
    if d["cohort"] != json.loads(json.dumps(meta)):
        raise ValueError("votes refer to a different cohort")
    return d


def validate_replay(filename, observed, published):
    if sha256(published).hexdigest() != FILES[filename]:
        raise ValueError("invalid archived reference")
    original = json.loads(published)
    ignore = ("execution",) if filename == "BALANCED.json" else (
        "load_s", "scoring_s", "allocated_peak_bytes")
    if set(observed) != set(original) or any(k not in observed for k in ignore):
        raise ValueError("missing or extra fields")
    def canonical(obj):
        return json.dumps({k: v for k, v in obj.items() if k not in ignore},
                          allow_nan=False, separators=(",", ":"), sort_keys=True)
    if canonical(observed) != canonical(original):
        raise ValueError("a scientific field or pinned inference configuration changed")


def columns(root, meta, truth):
    for filename in tuple(FILES)[1:]:
        record = get(root, filename, meta)
        votes, order = [], []
        for index, row in enumerate(record["records"]):
            a, b = row["upper_minus_lower"]
            if (row["ordinal"] != index or (a + b > 0) != row["upper_vote"]
                    or ((a > 0) != (b > 0)) != row["order_disagreement"]):
                raise ValueError("logit or stimulus order changed")
            votes.append(row["upper_vote"])
            order.append(row["order_disagreement"])
        e = np.asarray(votes).reshape(20, 6) != truth
        yield record["model"]["model"], e, {"order_disagreements": sum(order), "upper_votes": sum(votes),
                                             "errors_low": int(e[~truth].sum()), "errors_high": int(e[truth].sum())}


def direct_one(e, model, retained):
    # First six claims, every ordered choice of six people. Sum the
    # 720 assignment outcomes by counting valid pairs of item positions.
    order = np.array(list(permutations(range(10), 6)), dtype=np.int16)
    group = np.stack([np.flatnonzero(row) for row in retained])
    ballots = e[:, order].transpose(1, 0, 2)
    kept = ballots[:, :, group].sum(axis=-1)
    original = (kept + ballots > 1).astype(np.int64)
    mixed = (kept + model[None, :, None] > 1).astype(np.int64)
    net = mixed - original
    total = net.sum(axis=(1, 2))
    diag = (net ** 2).sum(axis=(1, 2))
    cross = total ** 2 - (net.sum(axis=1) ** 2).sum(axis=1) - (net.sum(axis=2) ** 2).sum(axis=1) + diag
    mean = Fraction(int(total.sum()), 6 * len(order))
    moment = Fraction(int((5 * diag + cross).sum()), 30 * len(order))
    return mean, moment - mean ** 2


def resample(e, model, retained, expected_mean, expected_variance, rng):
    group = np.stack([np.flatnonzero(row) for row in retained])
    k = group.shape[1] // 2
    totals = []
    for _ in range(40):
        people = np.argsort(rng.random((500, 20, 10)), axis=-1)
        task = np.argsort(rng.random((500, 20, 6)), axis=-1)
        block = np.arange(20)[None, :, None]
        c = e[block, task, people[:, :, :6]]
        rest = e[block[..., None], task[..., None], people[:, :, group]].sum(axis=-1)
        new = (rest + model[block, task] > k).sum(axis=(1, 2))
        before = (rest + c > k).sum(axis=(1, 2))
        totals.extend((new - before).tolist())
    x = np.array(totals, dtype=float)
    variance = x.var(ddof=1)
    se = np.sqrt(max(0., np.mean((x - x.mean()) ** 4) - variance ** 2) / len(x))
    if abs(variance - expected_variance) > 6 * se or abs(x.mean() - expected_mean) > 6 * np.sqrt(variance / len(x)):
        raise ValueError("roster resampling requires diagnosis")
    return {"draws": len(x), "mean": float(x.mean()), "variance": float(variance),
            "variance_se": float(se), "p95": int(np.quantile(x, .95, method="inverted_cdf"))}


def distribution(numerators, weights, den, repeat, even, choice, second):
    def avg(w):
        return sum(int(a) * int(b) for a, b in zip(numerators, w, strict=True)) / (int(w.sum()) * den)
    return {"uniform": avg(weights), "minimum_overlap": avg(weights * even),
            "repeated": int(numerators[repeat]) / den, "preselected": int(numerators[choice]) / den,
            "endpoint_choice": int(numerators[second]) / den, "smallest": int(numerators.min()) / den,
            "largest": int(numerators.max()) / den, "class_numerators": numerators.tolist()}


def study(root):
    start, cpu = perf_counter(), process_time()
    votes, gold, _, meta = read(root)
    prior = get(root, "BALANCED.json", meta)
    models = list(columns(root, meta, gold))
    result = {"inputs": FILES, "seed": 20261216, "controls": {name: counts for name, _, counts in models}}
    rng = np.random.default_rng(20261216)
    for seats in (3, 5):
        tag, section = str(seats), {}
        counts, weight, active, repeat, even, repeated, sizes = templates(seats)
        before = prior[tag]
        if (before["enumeration"] != sizes or before["histograms"] != counts.tolist()
                or before["multiplicities"] != weight.tolist() or before["repeat_index"] != repeat):
            raise ValueError("template family changed after model scoring")
        c, r, category, size, den = states(seats, active)
        f = features(votes != gold[..., None], seats, c, r)
        all_tables = {}
        for field, values in f.items():
            joint = products(values, category, active)
            for endpoint, mask in (("all", np.ones_like(gold)), ("low", ~gold), ("high", gold)):
                all_tables[field, endpoint] = terms(values, joint, mask, size, den)
        for name, e, _ in models:
            idx = np.arange(20), e.astype(int) @ (1 << np.arange(6))
            if not np.array_equal(BITS[idx[1]], e):
                raise ValueError("bit order changed")
            rows = {}
            for endpoint in ("all", "low", "high"):
                record = {}
                for field in f:
                    base, slope, mean = all_tables[field, endpoint]
                    by_class = base[idx][:, None] + slope[idx] @ counts.T
                    num = by_class.sum(axis=0)
                    vals = distribution(num, weight, den, repeat, even, before["all"]["minimax_index"],
                                        before[endpoint]["minimax_index"])
                    vals["mean"] = int(mean[idx].sum()) / len(c)
                    if field == "paired":
                        weighted = sum(int(a) * int(b) for a, b in zip(weight, num, strict=True))
                        for t, value in enumerate(num.tolist()):
                            gap = value * int(weight.sum()) - weighted
                            if not (before[endpoint]["min_gap_numerators"][t] <= gap
                                    <= before[endpoint]["max_gap_numerators"][t]):
                                raise ValueError("model result escaped the pre-outcome interval")
                        if endpoint == "all":
                            vals["assignment_check"] = resample(votes != gold[..., None], e, repeated,
                                                                vals["mean"], vals["repeated"], rng)
                            if seats == 3:
                                u, v = direct_one(votes[0] != gold[0, :, None], e[0], repeated)
                                if (u != Fraction(int(mean[idx][0]), len(c))
                                        or v != Fraction(int(by_class[0, repeat]), den)):
                                    raise ValueError("direct calculation disagrees with joint state method")
                                vals["direct_first_block"] = {"schedules": 151200 * 720, "mean": str(u),
                                                              "variance": str(v)}
                    record[field] = vals
                if abs(record["paired"]["mean"] - record["mixed"]["mean"] + record["human"]["mean"]) > 1e-10:
                    raise ValueError("net and marginal means disagree")
                rows[endpoint] = record
            section[name] = rows
        result[tag] = section
    result["execution"] = {"numpy": np.__version__, "elapsed_s": perf_counter() - start,
                           "process_cpu_s": process_time() - cpu}
    return result


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(study(parser.parse_args().root), indent=2, allow_nan=False))
