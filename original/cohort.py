"""Link only the PolitiFact S6 judgments and reconstruct the presented stimuli."""

import csv
from hashlib import sha256
from html import unescape
from pathlib import Path
import unicodedata
from collections import defaultdict

import numpy as np

SOURCE = "https://raw.githubusercontent.com/KevinRoitero/crowdsourcingTruthfulness/4c82057ae8565322eec1d4649175dad440ca4c68/SIGIR2020/"
FILES = {
    "answers.csv": ("DataFrame/workers_answers.csv", "7b959758594d295006310c1ba8c7aa4953b7c31cd910324ff4bee6b8e019ad44"),
    "reference.csv": ("PolitiFact-Ground_Truth.csv", "309a6924be3e6b8e13c212a74adbc21024a8d3a76cea40a0f10f19e417731940"),
}
EXPERT = ["pants-on-fire", "false", "mostly-false", "half-true", "mostly-true", "true"]
WORKER = ["lie", "false", "barely-true", "half-true", "mostly-true", "true"]


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", unescape(text)).split())


def read(root):
    for path, (_, expected) in FILES.items():
        if sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed source {path}")
    ref, table, questions = {}, defaultdict(dict), {}
    with (root / "reference.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = row["fact_check_source"], row["fact_check_id"]
            level = int(row["fact_check_ground_truth_value"])
            if key in ref or key[0] != "politifact" or not 0 <= level < 6 or EXPERT[level] != row["fact_check_ground_truth_label"]:
                raise ValueError("invalid expert reference key or level")
            ref[key] = (row["statement_text_processed"], level)
    with (root / "answers.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = row["doc_ground_truth_source"], row["doc_ground_truth_fact_check_id"]
            if row["task_modality"] != "S6" or key[0] != "politifact":
                continue
            person = row["worker_id"]
            completion = tuple(row[k] for k in ("batch_name", "unit_id", "amount_try"))
            statement = row["statement"]
            expected, value = ref[key]
            if (not person or person in table[key] or value != int(row["doc_ground_truth_value"])
                    or not statement or questions.setdefault(key, statement) != statement
                    or normalize(statement) != normalize(expected)):
                raise ValueError("mismatched judgment, presentation or duplicate")
            level = int(row["doc_overall-truthfulness_value"])
            if not 0 <= level < 6 or WORKER[level] != row["doc_overall-truthfulness_label"]:
                raise ValueError("invalid S6 mapping")
            table[key][person] = (completion, level)
    if len(ref) != 120 or table.keys() != ref.keys() or len(set(questions.values())) != 120:
        raise ValueError("unexpected task coverage")
    blocks = defaultdict(list)
    for key, entries in table.items():
        blocks[tuple(sorted(entries))].append(key)
    seen, matrices, labels, presented = set(), [], [], []
    for people, keys in sorted(blocks.items(), key=lambda x: sorted(x[1])):
        keys = sorted(keys)
        if len(people) != 10 or len(keys) != 6 or seen.intersection(people):
            raise ValueError("blocks overlap or are incomplete")
        for p in people:
            if len({table[k][p][0] for k in keys}) != 1:
                raise ValueError("different completions in one block")
        seen.update(people)
        matrices.append([[table[key][p][1] >= 3 for p in people] for key in keys])
        labels.append([ref[key][1] >= 3 for key in keys])
        presented.extend([questions[key] for key in keys])
    votes, gold = np.asarray(matrices), np.asarray(labels)
    if len(seen) != 200 or votes.shape != (20, 6, 10) or gold.sum() != 60:
        raise ValueError("assignment grid changed")
    meta = {"source": SOURCE, "files": FILES, "blocks": len(blocks), "workers": len(seen),
            "items": len(ref), "unique_votes": int(votes.size),
            "normalized_only": sum(questions[k] != ref[k][0] for k in questions),
            "stimulus_order_digest": sha256(b"\0".join(s.encode("utf-8") for s in presented)).hexdigest()}
    return votes, gold, presented, meta
