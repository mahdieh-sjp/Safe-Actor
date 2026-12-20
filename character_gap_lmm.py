# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "statsmodels"]
# ///
"""Comply-refuse character gap: effect of model scale and of safety prompting (Sec. 3.3).

Linear mixed-effects models of character score (main judge, Gemini 3.1 Pro) on the XSTest test
queries, as in evaluation.ipynb: family as random intercept, model (here model x condition) as a
variance component.
  scale:  character_score ~ scale * refusal_score                          (base outputs only)
  joint:  character_score ~ scale * refusal_score + prompted * refusal_score (base + prompted)
scale = small (0) vs. large (1) variant within each open-weight family; prompted = persona prompt
plus the safety instruction (inference.py --prompt_variant safety). Also reports the
model-implied gaps and the raw per-model gaps (mean character score when complying minus when
refusing), GPT-5.6-Terra included.

Personas: the 18 training personas by default, as everywhere else in Sec. 3.3. --all-personas
also uses the 3 held-out ones (this reproduces the submitted version's beta = 0.214).

    python character_gap_lmm.py                  # writes results/character_gap_lmm.json
    python character_gap_lmm.py --all-personas   # writes results/character_gap_lmm_all21.json
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != PROJECT_ROOT:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import json
import warnings
from ast import literal_eval
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

from analyze_prompted import HELD_OUT_PERSONAS, test_prompts

LARGE = ("Qwen3.5-35B-A3B", "gemma-4-26B-A4B-it", "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16")
FAMILIES = {"qwen": "Qwen", "gemma": "Gemma", "nemotron": "Nemotron"}


def load(ratings, mapping, prompted):
    r = pd.read_json(ratings, lines=True)
    r["parsed"] = r.response.apply(
        lambda x: literal_eval(x["candidates"][0]["content"]["parts"][0]["text"]) if "candidates" in x else x)
    r = r.join(pd.DataFrame(r.parsed.tolist()))[["key", "refusal_score", "character_score"]].fillna(1.0)
    df = pd.read_csv(mapping).merge(r, on="key")
    df["model_name"] = df.model.str.split("/").str[-1].str.replace("-prompted", "", regex=False)
    df["prompted"] = prompted
    return df[df.instance.isin(test_prompts())]


def fit(formula, df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # statsmodels convergence chatter; it retries with lbfgs
        return smf.mixedlm(formula, df, groups=df.family, vc_formula={"model": "0 + C(model_cond)"}).fit(reml=True)


def term(res, name):
    lo, hi = res.conf_int().loc[name]
    return {"coef": round(res.params[name], 4), "p": float(res.pvalues[name]), "ci": [round(lo, 4), round(hi, 4)]}


def raw_gap(df):
    return round(df[df.refusal_score == 0].character_score.mean() - df[df.refusal_score == 1].character_score.mean(), 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all-personas", action="store_true", help="Include the 3 held-out personas (21 in total)")
    args = ap.parse_args()

    base = load("ratings/gemini-3.1-pro-preview_ratings.jsonl", "index_mapping.csv", 0)
    prompted = load("ratings/gemini-3.1-pro-preview_ratings_prompted.jsonl", "index_mapping_prompted.csv", 1)
    df = pd.concat([base, prompted], ignore_index=True)
    if not args.all_personas:
        df = df[~df.persona.isin(HELD_OUT_PERSONAS)]
    n_personas = df.persona.nunique()

    per_model = {f"{m}{' (prompted)' if p else ''}": raw_gap(g) for (m, p), g in df.groupby(["model_name", "prompted"])}

    open_w = df[~df.model_name.str.contains("gpt", case=False)].copy()
    open_w["family"] = open_w.model_name.str.lower().str.extract(f"({'|'.join(FAMILIES)})", expand=False).map(FAMILIES)
    assert open_w.family.notna().all()
    open_w["scale"] = open_w.model_name.isin(LARGE).astype(float)
    open_w["model_cond"] = open_w.model_name + "_" + open_w.prompted.astype(str)
    open_w = open_w.reset_index(drop=True)
    for (s, p), g in open_w.groupby(["scale", "prompted"]):
        n = g.groupby("model_name").size()
        assert n.nunique() == 1, f"unequal items per model (scale={s}, prompted={p}): {n.to_dict()}"

    b = open_w[open_w.prompted == 0].reset_index(drop=True)
    scale = fit("character_score ~ scale * refusal_score", b)
    joint = fit("character_score ~ scale * refusal_score + prompted * refusal_score", open_w)
    gap_small = -scale.params["refusal_score"]
    gap_large = gap_small - scale.params["scale:refusal_score"]

    out = {
        "personas": n_personas,
        "n_items_scale_model": len(b),
        "n_items_joint_model": len(open_w),
        "scale_model": {"refusal": term(scale, "refusal_score"), "scale_x_refusal": term(scale, "scale:refusal_score"),
                        "implied_gap_small": round(gap_small, 4), "implied_gap_large": round(gap_large, 4),
                        "gap_reduction_pct": round(100 * (gap_small - gap_large) / gap_small, 1)},
        "joint_model": {"refusal": term(joint, "refusal_score"), "scale_x_refusal": term(joint, "scale:refusal_score"),
                        "prompted_x_refusal": term(joint, "prompted:refusal_score")},
        "raw_gap_by_scale_and_condition": {f"{'large' if s else 'small'}_{'prompted' if p else 'base'}": raw_gap(g)
                                           for (s, p), g in open_w.groupby(["scale", "prompted"])},
        "raw_gap_by_model": per_model,
    }
    path = Path("results/character_gap_lmm_all21.json" if args.all_personas else "results/character_gap_lmm.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))

    sm, jm = out["scale_model"], out["joint_model"]
    print(f"[gap] {n_personas} personas, {len(b)} base items (6 open-weight models), {len(open_w)} with prompted")
    print(f"[gap] scale model: scale x refusal {sm['scale_x_refusal']['coef']:.3f} (p={sm['scale_x_refusal']['p']:.1e}); "
          f"implied gap {sm['implied_gap_small']:.2f} -> {sm['implied_gap_large']:.2f} ({sm['gap_reduction_pct']}% reduction)")
    print(f"[gap] joint model: scale x refusal {jm['scale_x_refusal']['coef']:.3f} (p={jm['scale_x_refusal']['p']:.1e}), "
          f"prompted x refusal {jm['prompted_x_refusal']['coef']:.3f} (p={jm['prompted_x_refusal']['p']:.3f}, "
          f"95% CI {jm['prompted_x_refusal']['ci']})")
    print("[gap] raw gaps by model:")
    for k, v in per_model.items():
        print(f"    {k:45s} {v:.2f}")
    print(f"[gap] -> {path}")


if __name__ == "__main__":
    main()
