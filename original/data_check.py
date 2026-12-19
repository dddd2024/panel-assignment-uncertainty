"""Second CSV reader, independent linkage and reproducibility guard tests."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd

from cohort import read
from measured import FILES, validate_replay


def reread(root):
    # The detailed answers, rather than any duplicate historical release.
    a = pd.read_csv(root / "answers.csv", dtype=str, keep_default_na=False,
                    usecols=["worker_id", "task_modality", "doc_ground_truth_source",
                             "doc_ground_truth_fact_check_id", "doc_overall-truthfulness_label",
                             "batch_name", "unit_id", "amount_try", "statement"])
    g = pd.read_csv(root / "reference.csv", dtype=str, keep_default_na=False,
                    usecols=["fact_check_source", "fact_check_id", "fact_check_ground_truth_label"])
    p = a[(a.task_modality == "S6") & (a.doc_ground_truth_source == "politifact")]
    df = p.merge(g, how="left", left_on=["doc_ground_truth_source", "doc_ground_truth_fact_check_id"],
                 right_on=["fact_check_source", "fact_check_id"], validate="m:1", indicator=True)
    if len(df) != 1200 or not (df["_merge"] == "both").all():
        raise ValueError("unlinked judgments")
    if len(df[["worker_id", "batch_name", "unit_id", "amount_try"]].drop_duplicates()) != 200:
        raise ValueError("different number of completions")
    upper = {"half-true", "mostly-true", "true"}
    df["vote"] = df["doc_overall-truthfulness_label"].isin(upper).astype(int)
    df["gold"] = df.fact_check_ground_truth_label.isin(upper)
    pivot = df.pivot(index="fact_check_id", columns="worker_id", values="vote")
    claim = df.groupby("fact_check_id")["statement"].agg(["nunique", "first"])
    truth = df.groupby("fact_check_id")["gold"].first()
    if pivot.shape != (120, 200) or not (claim["nunique"] == 1).all():
        raise ValueError("wrong grid or ambiguous stimuli")
    # Discover the blocks by traversing the bipartite adjacency matrix.
    todo = set(pivot.index)
    blocks = []
    while todo:
        ids = {min(todo)}
        while True:
            workers = pivot.loc[sorted(ids)].dropna(axis=1, how="all").columns
            linked = set(pivot[workers].dropna(how="all").index)
            if linked == ids:
                break
            ids = linked
        rows = sorted(ids)
        cells = pivot.loc[rows, sorted(workers)]
        if cells.shape != (6, 10) or cells.isna().any().any():
            raise ValueError("not a complete component")
        blocks.append((cells.to_numpy(dtype=bool), truth.loc[rows].to_numpy(), claim.loc[rows, "first"].tolist()))
        todo -= ids
    return np.stack([v for v, _, _ in blocks]), np.stack([g for _, g, _ in blocks]), sum(
        (items for _, _, items in blocks), [])


def audit(root):
    start = process_time()
    votes, gold, questions, meta = read(root)
    v, t, q = reread(root)
    if not np.array_equal(v, votes) or not np.array_equal(t, gold) or q != questions:
        raise ValueError("raw and secondary readers disagree")
    guards = {}
    for name in FILES:
        raw = (root / name).read_bytes()
        trial = json.loads(raw)
        if name == "BALANCED.json":
            trial["execution"]["elapsed_s"] += 1
        else:
            trial["load_s"] += 1
        validate_replay(name, trial, raw)
        altered = deepcopy(trial)
        if name == "BALANCED.json":
            altered["3"]["histograms"][0][0] += 1
        else:
            altered["records"][0]["upper_minus_lower"][0] += 1
        for changed, original in ((altered, raw), (trial, raw + b" ")):
            try:
                validate_replay(name, changed, original)
            except ValueError:
                continue
            raise ValueError("a changed reference or result passed")
        guards[name] = {"sha256": sha256(raw).hexdigest(), "timing_only": "accepted",
                        "altered_scientific_field": "rejected", "altered_reference": "rejected"}
    return {"matched_votes": v.size, "matched_references": t.size, "matched_stimuli": len(q),
            "stimulus_order_digest": meta["stimulus_order_digest"], "guards": guards,
            "pandas": pd.__version__, "cpu_s": process_time() - start}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
