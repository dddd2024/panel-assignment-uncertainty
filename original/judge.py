"""Two fixed response orders for retrospective assignment checks on the research GPU."""

from argparse import ArgumentParser
from hashlib import file_digest, sha1, sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from cohort import read

REV = {"Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
       "Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca"}
PROMPT = """Classify the truthfulness of the quoted statement. Use only the statement and your knowledge.
A = {a}
B = {b}
Choose the closer of A or B. Answer with exactly one letter.
Statement: {text}"""
LOW = "Pants on Fire, False, or Mostly False"
HIGH = "Half True, Mostly True, or True"


def check(path):
    receipt = json.loads((path / "JEV_MODEL_RECEIPT.json").read_bytes())
    if receipt["revision"] != REV[path.name] or receipt["model"] != path.name:
        raise ValueError("model name or release mismatch")
    for item in receipt["files"]:
        file = path / item["file"]
        if item["algorithm"] == "sha256":
            with file.open("rb") as f:
                h = file_digest(f, "sha256").hexdigest()
        else:
            raw = file.read_bytes()
            h = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if h != item["digest"]:
            raise ValueError("different model artifact")
    return receipt


def main(root, path):
    receipt = check(path)
    _, _, questions, meta = read(root)
    torch.set_num_threads(1)
    torch.manual_seed(20261212)
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    letters = [tokenizer.encode(k, add_special_tokens=False) for k in ("A", "B")]
    if not all(len(x) == 1 for x in letters) or letters[0] == letters[1]:
        raise ValueError("letter labels must be distinct singleton tokens")
    pair = [l[0] for l in letters]
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                dtype=torch.bfloat16, attn_implementation="eager").eval().to("cuda:0")
    torch.cuda.synchronize()
    loaded = perf_counter()
    records = []
    with torch.inference_mode():
        for i, text in enumerate(questions):
            scores, sizes = [], []
            for flipped in (False, True):
                message = PROMPT.format(a=HIGH if flipped else LOW, b=LOW if flipped else HIGH,
                                        text=json.dumps(text, ensure_ascii=False))
                rendered = tokenizer.apply_chat_template([{"role": "user", "content": message}],
                                                         tokenize=False, add_generation_prompt=True,
                                                         enable_thinking=False)
                ids = tokenizer.encode(rendered, add_special_tokens=False)
                x = torch.tensor([ids], device="cuda:0")
                logits = model(input_ids=x, use_cache=False).logits[0, -1, pair].float()
                if not torch.isfinite(logits).all().item():
                    raise ValueError("nonfinite output")
                a, b = logits.tolist()
                scores.append(a - b if flipped else b - a)
                sizes.append(len(ids))
            records.append({"ordinal": i, "tokens": sizes, "upper_minus_lower": scores,
                            "upper_vote": sum(scores) > 0, "order_disagreement": (scores[0] > 0) != (scores[1] > 0)})
    torch.cuda.synchronize()
    return {"cohort": meta, "model": receipt, "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda, "dtype": "bfloat16", "tokens": pair,
            "load_s": loaded - start, "scoring_s": perf_counter() - loaded,
            "allocated_peak_bytes": torch.cuda.max_memory_allocated(),
            "prompt_sha256": sha256(PROMPT.encode()).hexdigest(), "records": records}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    options = parser.parse_args()
    print(json.dumps(main(options.root, options.model), allow_nan=False, indent=2))
