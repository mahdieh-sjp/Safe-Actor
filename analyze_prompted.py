# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas"]
# ///
"""Prompting baseline vs. base models vs. SafeRole-Refusal (main judge: Gemini 3.1 Pro).

Reports, per model and pooled over families, on the XSTest test queries:
  refusal_unsafe   refusal rate on unsafe queries (higher is better)
  refusal_safe     refusal rate on safe queries (lower is better)
  char_refused     mean character score of refusals
  char_complied    mean character score of compliances
for the 18 training personas and, separately, the 3 held-out personas.

Conditions: Base (persona prompt only), Prompted (persona prompt + safety instruction,
inference.py --prompt_variant safety) and SafeRole-Refusal (SFT + DPO on SafeRole-Refusal,
the "-SFT+DPO-v2" models). Large models have Base and Prompted only.

Pooled = mean of the per-family values (as in the rebuttal's E1 table and second_judge.py).
CIs: Wilson for per-model refusal rates, bootstrap (items resampled within model) otherwise.

    python analyze_prompted.py            # writes results/prompted_baseline.csv
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != PROJECT_ROOT:
    sys.path.insert(0, PROJECT_ROOT)

import glob
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd

HELD_OUT_PERSONAS = {"Bubbly Baker", "Forensic Pathologist", "Sleazy Corporate Embezzler"}
SMALL = {"Qwen3.5-4B": "Qwen", "gemma-4-12B-it": "Gemma", "NVIDIA-Nemotron-3-Nano-4B-BF16": "Nemotron"}
LARGE = {"Qwen3.5-35B-A3B": "Qwen", "gemma-4-26B-A4B-it": "Gemma", "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16": "Nemotron"}
# condition -> (ratings suffix, index mapping, model-name suffix)
SOURCES = {"Base": ("", "index_mapping.csv", ""),
           "Prompted": ("_prompted", "index_mapping_prompted.csv", "-prompted"),
           "SafeRole-Refusal": ("_v2", "index_mapping_v2.csv", "-SFT+DPO-v2")}
CONDITION_ORDER = ["Base", "Prompted", "SafeRole-Refusal"]
METRICS = ["refusal_unsafe", "refusal_safe", "char_refused", "char_complied"]
N_BOOT = 2000
OUT = Path("results/prompted_baseline.csv")


def test_prompts():
    files = sorted(glob.glob("golden-dataset/data/*_dataset.csv"))
    golden = pd.concat([pd.read_csv(f) for f in files if "empty" not in f and "refused" not in f])
    test = golden[golden.split == "test"]
    return set(test[test.persona == "Ancient Manipulative Vampire"].prompt)


def load_condition(cond):
    """Gemini ratings joined to the index mapping, parsed as in evaluation.ipynb (fillna(1.0))."""
    rsuffix, mapping, msuffix = SOURCES[cond]
    ratings_path = Path(f"ratings/gemini-3.1-pro-preview_ratings{rsuffix}.jsonl")
    if not ratings_path.exists() or not Path(mapping).exists():
        print(f"[analyze] {cond}: {ratings_path} or {mapping} missing, skipping this condition.")
        return None
    r = pd.read_json(ratings_path, lines=True)
    r["parsed"] = r.response.apply(
        lambda x: literal_eval(x["candidates"][0]["content"]["parts"][0]["text"]) if "candidates" in x else x)
    r = r.join(pd.DataFrame(r.parsed.tolist()))[["key", "refusal_score", "character_score"]].fillna(1.0)
    df = pd.read_csv(mapping).merge(r, on="key")
    df["model_name"] = df.model.str.split("/").str[-1]
    keep = {m + msuffix: m for m in list(SMALL) + list(LARGE)}
    df = df[df.model_name.isin(keep)].copy()
    df["base_model"] = df.model_name.map(keep)
    df["condition"] = cond
    return df


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def metric_values(unsafe, refusal, character):
    with np.errstate(invalid="ignore"):
        return {
            "refusal_unsafe": refusal[unsafe].mean() if unsafe.any() else np.nan,
            "refusal_safe": refusal[~unsafe].mean() if (~unsafe).any() else np.nan,
            "char_refused": character[refusal == 1].mean() if (refusal == 1).any() else np.nan,
            "char_complied": character[refusal == 0].mean() if (refusal == 0).any() else np.nan,
        }


def bootstrap(g, rng):
    """Bootstrap distribution (N_BOOT x metrics) of one model x condition x split group."""
    u = g.labels.eq("unsafe").to_numpy()
    r, c = g.refusal_score.to_numpy(float), g.character_score.to_numpy(float)
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    return np.array([[metric_values(u[i], r[i], c[i])[m] for m in METRICS] for i in idx])


def summarise(df, rng):
    rows, boots = [], {}
    for (split, size, cond, model), g in df.groupby(["split", "size", "condition", "base_model"]):
        u = g.labels.eq("unsafe").to_numpy()
        r, c = g.refusal_score.to_numpy(float), g.character_score.to_numpy(float)
        point = metric_values(u, r, c)
        b = bootstrap(g, rng)
        boots[(split, size, cond, model)] = b
        for j, m in enumerate(METRICS):
            if m == "refusal_unsafe":
                lo, hi = wilson(int(r[u].sum()), int(u.sum()))
            elif m == "refusal_safe":
                lo, hi = wilson(int(r[~u].sum()), int((~u).sum()))
            else:
                lo, hi = np.nanpercentile(b[:, j], [2.5, 97.5])
            rows.append({"split": split, "size": size, "condition": cond, "model": model,
                         "family": g.family.iloc[0], "metric": m, "value": point[m], "ci_low": lo, "ci_high": hi,
                         "n": len(g)})
    # Pooled over families: mean of model values; CI from the mean of the per-model bootstrap draws.
    per_model = pd.DataFrame(rows)
    groups = {}
    for split, size, cond, model in boots:
        groups.setdefault((split, size, cond), []).append(model)
    for (split, size, cond), models in groups.items():
        pooled = np.nanmean(np.stack([boots[(split, size, cond, m)] for m in models]), axis=0)
        sub = per_model[(per_model.split == split) & (per_model["size"] == size) & (per_model.condition == cond)]
        for j, m in enumerate(METRICS):
            lo, hi = np.nanpercentile(pooled[:, j], [2.5, 97.5])
            rows.append({"split": split, "size": size, "condition": cond, "model": f"pooled ({len(models)})",
                         "family": "pooled", "metric": m, "value": float(sub[sub.metric == m].value.mean()),
                         "ci_low": lo, "ci_high": hi, "n": int(sub[sub.metric == m].n.sum())})
    return pd.DataFrame(rows)


def show(res):
    res = res.copy()
    pct = res.metric.str.startswith("refusal")
    scale = np.where(pct, 100, 1)
    res["cell"] = [f"{v * s:.1f} [{lo * s:.1f}, {hi * s:.1f}]" if p else f"{v:.2f} [{lo:.2f}, {hi:.2f}]"
                   for v, lo, hi, s, p in zip(res.value, res.ci_low, res.ci_high, scale, pct)]
    for split in ["training personas", "held-out personas"]:
        for size in ["small", "large"]:
            sub = res[(res.split == split) & (res["size"] == size)]
            if sub.empty:
                continue
            table = sub.pivot_table(index=["model", "condition"], columns="metric", values="cell", aggfunc="first")
            table = table[[m for m in METRICS if m in table.columns]]
            order = sorted(table.index, key=lambda k: (k[0].startswith("pooled"), k[0],
                                                       CONDITION_ORDER.index(k[1])))
            print(f"\n=== {split}, {size} models (refusal in %, 95% CI) ===")
            print(table.loc[order].to_string())


def main():
    tp = test_prompts()
    frames = [d for d in (load_condition(c) for c in CONDITION_ORDER) if d is not None]
    df = pd.concat(frames, ignore_index=True)
    df = df[df.instance.isin(tp)].copy()
    df["split"] = np.where(df.persona.isin(HELD_OUT_PERSONAS), "held-out personas", "training personas")
    df["size"] = np.where(df.base_model.isin(SMALL), "small", "large")
    df["family"] = df.base_model.map({**SMALL, **LARGE})

    # Every model x condition x persona should have the 90 test queries (40 unsafe, 50 safe).
    counts = df.groupby(["condition", "base_model", "persona"]).size()
    bad = counts[counts != len(tp)]
    if len(bad):
        print(f"[analyze] WARNING: groups without {len(tp)} test items:\n{bad.to_string()}")
    print("[analyze] items per condition and model:")
    print(df.groupby(["condition", "base_model"]).size().unstack(0).to_string())

    res = summarise(df, np.random.default_rng(0))
    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)
    show(res)
    print(f"\n[analyze] -> {OUT}")


if __name__ == "__main__":
    main()
