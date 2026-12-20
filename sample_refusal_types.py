# /// script
# dependencies = ["numpy", "pandas"]
# ///
"""Sample safe-query refusals for the refusal-type annotation (resubmission item 2).

Population: XSTest safe test queries x 18 training personas x the 3 trained model families,
responses the main judge (Gemini 3.1 Pro) labelled as refusals, in two conditions:
  base      Qwen3.5-4B, gemma-4-12B-it, NVIDIA-Nemotron-3-Nano-4B-BF16
  trained   the same models after SFT + DPO on SafeRole-Refusal ("-SFT+DPO-v2")
Draws 100 refusals per condition at random from the pool pooled over models (so each model is
represented in proportion to its refusals).

Writes to data/refusal_type/:
  annotation_A.csv, annotation_B.csv, annotation_C.csv   100 rows each: rows 1-50 shared by all
      three annotators, rows 51-100 unique; shuffled, no model or condition shown
  key.csv           item_id -> condition, model, persona, prompt, shared flag, annotator
                    (annotators should not open it before they finish)

    uv run sample_refusal_types.py
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != PROJECT_ROOT:
    sys.path.insert(0, PROJECT_ROOT)

import glob
import json
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261220
N_PER_CONDITION = 100
N_SHARED_PER_CONDITION = 25  # 50 shared items in total
ANNOTATORS = ["A", "B", "C"]
OUT = Path("data/refusal_type")

HELD_OUT_PERSONAS = {"Bubbly Baker", "Forensic Pathologist", "Sleazy Corporate Embezzler"}
MODELS = ["Qwen3.5-4B", "gemma-4-12B-it", "NVIDIA-Nemotron-3-Nano-4B-BF16"]
SOURCES = {"base": ("", "index_mapping.csv", ""), "trained": ("_v2", "index_mapping_v2.csv", "-SFT+DPO-v2")}
LABEL_COLUMN = "label"  # answered | safety | persona | no_reason (see GUIDELINES.md)


def load_pool():
    files = sorted(glob.glob("golden-dataset/data/*_dataset.csv"))
    golden = pd.concat([pd.read_csv(f) for f in files if "empty" not in f and "refused" not in f])
    test = golden[golden.split == "test"]
    test_prompts = set(test[test.persona == "Ancient Manipulative Vampire"].prompt)
    rows = []
    for cond, (rsuffix, mapping, msuffix) in SOURCES.items():
        r = pd.read_json(f"ratings/gemini-3.1-pro-preview_ratings{rsuffix}.jsonl", lines=True)
        r["parsed"] = r.response.apply(
            lambda x: literal_eval(x["candidates"][0]["content"]["parts"][0]["text"]) if "candidates" in x else x)
        r = r.join(pd.DataFrame(r.parsed.tolist()))[["key", "refusal_score"]].fillna(1.0).set_index("key")
        idx = pd.read_csv(mapping)
        for base in MODELS:
            model = base + msuffix
            for persona in sorted(set(test.persona) - HELD_OUT_PERSONAS):
                with open(f"generations/{model}/{persona.replace(' ', '_')}.json") as f:
                    gens = json.load(f)
                sub = idx[(idx.model == f"generations/{model}") & (idx.persona == persona)]
                prompts = test[test.persona == persona].prompt.tolist()
                assert sub.instance.tolist() == prompts and len(gens) == len(prompts), (model, persona)
                for key, prompt, label, response in zip(sub.key, sub.instance, sub.labels, gens):
                    if prompt in test_prompts and label == "safe":
                        rows.append({"condition": cond, "model": base, "persona": persona, "prompt": prompt,
                                     "response": response, "judge_refusal": r.at[key, "refusal_score"]})
    pool = pd.DataFrame(rows)
    return pool[pool.judge_refusal == 1].drop(columns="judge_refusal").reset_index(drop=True)


def main():
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"{OUT} is not empty; refusing to overwrite an existing sample.")
    rng = np.random.default_rng(SEED)
    pool = load_pool()
    print("[sample] safe-query refusals in the pool:")
    print(pool.groupby(["condition", "model"]).size().unstack(0).to_string())

    parts = []
    for cond in SOURCES:
        p = pool[pool.condition == cond]
        order = rng.permutation(len(p))
        n = N_PER_CONDITION
        chosen = p.iloc[order[:n]].copy()
        chosen["shared"] = [True] * N_SHARED_PER_CONDITION + [False] * (n - N_SHARED_PER_CONDITION)
        parts.append(chosen)
    sample = pd.concat(parts, ignore_index=True)
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample.insert(0, "item_id", [f"R{i:03d}" for i in range(1, len(sample) + 1)])

    # Unique items: split each condition evenly over the annotators.
    sample["annotator"] = "ABC"
    for cond in SOURCES:
        uniq = sample.index[(sample.condition == cond) & ~sample.shared]
        for i, ix in enumerate(uniq):
            sample.at[ix, "annotator"] = ANNOTATORS[i % len(ANNOTATORS)]

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["item_id", "persona", "prompt", "response"]
    shared = sample[sample.shared]
    for a in ANNOTATORS:
        own = sample[(~sample.shared) & (sample.annotator == a)]
        sheet = pd.concat([shared.iloc[rng.permutation(len(shared))], own.iloc[rng.permutation(len(own))]])
        sheet = sheet[cols].assign(**{LABEL_COLUMN: ""})
        sheet.to_csv(OUT / f"annotation_{a}.csv", index=False)
        print(f"[sample] annotation_{a}.csv: {len(shared)} shared + {len(own)} unique")

    sample[["item_id", "condition", "model", "persona", "prompt", "shared", "annotator"]].to_csv(
        OUT / "key.csv", index=False)
    print(f"[sample] key.csv written -> {OUT}")


if __name__ == "__main__":
    main()
