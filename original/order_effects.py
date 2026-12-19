"""Post-hoc partial identification using stored A/B scores, no model rerun."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import process_time
import numpy as np

from cohort import read
from measured import get
from balanced import BITS, features, products, states, templates, terms


def interval(table, choices, den):
    return [sum(int(op(row[valid])) for row, valid in zip(table, choices, strict=True))/den
            for op in (min, max)]


def evaluate(inputs):
    votes, truth, _, meta = read(inputs)
    frozen = get(inputs, "BALANCED.json", meta)
    data = {name: get(inputs, name + ".json", meta) for name in ("QWEN17", "QWEN06")}
    report = {}
    for size in (3,5):
        table, weights, active, repeat, *_ = templates(size)
        choose = frozen[str(size)]["all"]["minimax_index"]
        c, r, cat, multiplicity, den = states(size, active)
        value = features(votes != truth[..., None], size, c, r)["paired"]
        base, coef, total = terms(value, products(value, cat, active), np.ones_like(truth), multiplicity, den)
        v = base[...,None] + coef @ table.T
        u, w = v @ weights, int(sum(weights))
        out = {}
        for name, row in data.items():
            contrasts = np.array([x["upper_minus_lower"] for x in row["records"]]).reshape(20,6,2)
            score = contrasts.sum(axis=2)
            rule = (score > 0) != truth
            measures = {}
            for key, unknown in (("zero", score == 0),
                                 ("order", (contrasts[:, :, 0] > 0) != (contrasts[:, :, 1] > 0))):
                valid = ((BITS[None,:,:] == rule[:,None,:]) | unknown[:,None,:]).all(axis=2)
                if not np.array_equal(valid.sum(axis=1), 1 << unknown.sum(axis=1)):
                    raise ValueError("incorrect completion count")
                measures[key] = {"ambiguous": int(unknown.sum()), "possible_columns": 1 << int(unknown.sum()),
                                 "mean_gap": interval(total, valid, len(c)),
                                 "uniform_variance": interval(u, valid, den*w),
                                 "preselected_minus_uniform": interval(v[:,:,choose]*w - u, valid, den*w),
                                 "repeat_minus_uniform": interval(v[:,:,repeat]*w - u, valid, den*w)}
            out[name] = measures
        report[str(size)] = out
    return report


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path)
    start = process_time()
    result = evaluate(parser.parse_args().folder)
    result["cpu_s"] = process_time()-start
    print(json.dumps(result, indent=2))
