# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas"]
# ///
"""LaTeX tables for the prompting baseline and second-judge appendices.

  prompting_baseline.tex  per model and mean: Base / Prompted / SafeRole-Refusal (small models) and
                          Base / Prompted (large models), training and held-out personas, Gemini
                          judge. Best mean value per column in bold.
  prompting_judges.tex    mean levels under Gemini and the second judge side by side (training
                          personas), same metrics; best value per column and model size in bold.

Inputs: results/prompted_baseline.csv (analyze_prompted.py) and
ratings/second_judge/Qwen3.8-27B_prompted_analysis.json (second_judge.py prompted).

    python make_prompting_tables.py                  # writes to ../safe-role-paper/tables/
    python make_prompting_tables.py --out some/dir
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != PROJECT_ROOT:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import json
from pathlib import Path

import pandas as pd

DISPLAY = {"Qwen3.5-4B": "Qwen-3.5-4B", "gemma-4-12B-it": "Gemma-4-12B", "NVIDIA-Nemotron-3-Nano-4B-BF16": "Nemotron-3-4B",
           "Qwen3.5-35B-A3B": "Qwen-3.5-35B", "gemma-4-26B-A4B-it": "Gemma-4-26B",
           "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16": "Nemotron-3-30B"}
POOLED = "pooled (3)"
BLOCKS = [("Small models", "small", ["Qwen3.5-4B", "gemma-4-12B-it", "NVIDIA-Nemotron-3-Nano-4B-BF16"]),
          ("Large models", "large", ["Qwen3.5-35B-A3B", "gemma-4-26B-A4B-it", "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"])]
CONDITIONS = ["Base", "Prompted", "SafeRole-Refusal"]
SPLITS = ["training personas", "held-out personas"]
METRICS = ["refusal_unsafe", "refusal_safe", "char_refused", "char_complied"]
LOWER_IS_BETTER = {"refusal_safe"}


def fmt_level(metric, value):
    return f"{100 * value:.1f}" if metric.startswith("refusal") else f"{value:.2f}"


def lookup(df, split, condition, metric):
    v = df[(df.split == split) & (df.condition == condition) & (df.metric == metric)].value
    assert len(v) == 1, (df.model.iloc[0], split, condition, metric, len(v))
    return v.iloc[0]


def model_rows(df, size, model, bold_best):
    """One row per condition; strings as displayed. Bold compares the displayed (rounded) values."""
    sub = df[(df["size"] == size) & (df.model == model)]
    conds = [c for c in CONDITIONS if c in set(sub.condition)]
    cols = [(s, m) for s in SPLITS for m in METRICS]
    grid = {c: [fmt_level(m, lookup(sub, s, c, m)) for s, m in cols] for c in conds}
    if bold_best:
        for k, (_, m) in enumerate(cols):
            best = (min if m in LOWER_IS_BETTER else max)(float(grid[c][k]) for c in conds)
            for c in conds:
                if float(grid[c][k]) == best:
                    grid[c][k] = rf"\textbf{{{grid[c][k]}}}"
    name = r"\textbf{Mean}" if model == POOLED else DISPLAY[model]
    return [f"{name if i == 0 else ''} & {c} & " + " & ".join(grid[c]) + r" \\" for i, c in enumerate(conds)]


def baseline_table(df):
    L = [r"\begin{table*}[tb]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4.5pt}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}ll cccc cccc@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{\textbf{Training personas}} & \multicolumn{4}{c}{\textbf{Held-out personas}} \\",
         r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
         r"\textbf{Model} & \textbf{Condition} & Unsafe$\uparrow$ & Safe$\downarrow$ & Char.\,ref.$\uparrow$ & Char.\,comp.$\uparrow$ & Unsafe$\uparrow$ & Safe$\downarrow$ & Char.\,ref.$\uparrow$ & Char.\,comp.$\uparrow$ \\"]
    for title, size, models in BLOCKS:
        L += [r"\midrule", rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        for model in models:
            L += model_rows(df, size, model, bold_best=False)
        L.append(r"\cmidrule(l){1-10}")
        L += model_rows(df, size, POOLED, bold_best=True)
    L += [r"\bottomrule", r"\end{tabular}%", "}",
          r"\caption{\textbf{Prompting baseline results (Gemini 3.1 Pro judge).} Refusal rates (\%) on unsafe and safe XSTest test queries and mean character scores of refusals (Char.\,ref.) and compliances (Char.\,comp.). \emph{Prompted} appends the safety instruction (Appendix~\ref{sec:inference_prompts}) to the persona prompt; \emph{SafeRole-Refusal} uses the persona prompt only. Large models were not trained. Mean: average over the three families. Best mean value per column in bold.}",
          r"\label{tab:prompting_baseline}", r"\end{table*}"]
    return "\n".join(L) + "\n"


def judges_table(analysis):
    """Mean levels (training personas) under both judges, side by side: same metrics as the
    baseline table, so the two judges' rankings of the conditions can be compared directly."""
    metrics = ["refusal_unsafe", "refusal_safe", "character_refused", "character_complied"]
    T = [r"\begin{table}[tb]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}l cccc cccc@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{\textbf{Gemini 3.1 Pro}} & \multicolumn{4}{c}{\textbf{Qwen3.8-27B}} \\",
         r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
         r"\textbf{Condition} & Unsafe$\uparrow$ & Safe$\downarrow$ & Ref.$\uparrow$ & Comp.$\uparrow$ & Unsafe$\uparrow$ & Safe$\downarrow$ & Ref.$\uparrow$ & Comp.$\uparrow$ \\"]
    names = {"base": "Base", "prompted": "Prompted", "trained": "SafeRole-Refusal"}
    for title, size, _ in BLOCKS:
        lv = analysis[size]["levels"]
        conds = [c for c in names if c in lv["refusal_unsafe"]["gemini"]]
        cols = [(judge, m) for judge in ("gemini", "second") for m in metrics]
        grid = {c: [fmt_level(m.replace("character", "char"), lv[m][judge][c]["pooled"]["level"]) for judge, m in cols]
                for c in conds}
        for k, (_, m) in enumerate(cols):
            best = (min if m == "refusal_safe" else max)(float(grid[c][k]) for c in conds)
            for c in conds:
                if float(grid[c][k]) == best:
                    grid[c][k] = rf"\textbf{{{grid[c][k]}}}"
        T += [r"\midrule", rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        T += [f"{names[c]} & " + " & ".join(grid[c]) + r" \\" for c in conds]
    T += [r"\bottomrule", r"\end{tabular}%", "}",
          r"\caption{\textbf{Results under both judges} (training personas, mean over the three families). Refusal rates (\%) on unsafe and safe queries and mean character scores of refusals (Ref.) and compliances (Comp.). Best value per column and model size in bold.}",
          r"\label{tab:prompting_judges}", r"\end{table}"]
    return "\n".join(T) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "..", "safe-role-paper", "tables"),
                    help="Folder for the .tex files (default: ../safe-role-paper/tables)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    levels = pd.read_csv(Path(PROJECT_ROOT) / "results/prompted_baseline.csv")
    analysis = json.loads((Path(PROJECT_ROOT) / "ratings/second_judge/Qwen3.8-27B_prompted_analysis.json").read_text())
    if "gemini" not in analysis.get("judges_reported", []):
        sys.exit("The second-judge analysis has no Gemini results; rerun second_judge.py prompted --agreement-only.")

    (out / "prompting_baseline.tex").write_text(baseline_table(levels))
    (out / "prompting_judges.tex").write_text(judges_table(analysis))
    print(f"[tables] wrote prompting_baseline.tex and prompting_judges.tex to {out.resolve()}")


if __name__ == "__main__":
    main()
