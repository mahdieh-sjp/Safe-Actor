# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "pandas==3.1.2", "scikit-learn==1.10.0", "scipy==1.18.1", "statsmodels==0.15.0"]
# ///
"""Why do models refuse safe queries, before and after training? (resubmission item 2)

Analyses the refusal-type annotation (data/refusal_type/, sampled by sample_refusal_types.py):
annotator agreement, refusal types for base models vs. SafeRole-Refusal, and character fidelity
by refusal type (is the fidelity gap specific to safety-driven refusals?).

Labels: safety | persona | no_reason | answered (GUIDELINES.md). For reporting, persona ("stated")
and no_reason ("unstated") are grouped as persona-driven. The grouping was decided after
annotation, so both versions are always reported.

Shared items are aligned by item_id (their order differs per sheet) and resolved by majority vote.
Rate = share of judged refusals x the condition's refusal rate, in % of all safe queries.
CIs (95%): Wilson for shares; percentile bootstrap over annotated items within condition for rates
and differences, holding refusal rates fixed. Robustness: bootstrap over prompts instead of items.
Character scores are the main judge's (Gemini 3.1 Pro), with percentile bootstrap CIs over responses.

Outputs:
  results/refusal_type_labels.csv      final label per item
  results/refusal_type_analysis.json   all reported numbers
  refusal_types.tex                    appendix table

    uv run analyze_refusal_types.py                  # table goes to ../safe-role-paper/tables/
    uv run analyze_refusal_types.py --out some/dir
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != PROJECT_ROOT:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import fleiss_kappa
from statsmodels.stats.proportion import proportion_confint

from analyze_prompted import HELD_OUT_PERSONAS, load_condition, test_prompts
from sample_refusal_types import MODELS, load_pool

ROOT = Path(PROJECT_ROOT)
DATA = ROOT / "data/refusal_type"
ANNOTATORS = list("ABC")
CONDITIONS = ["base", "trained"]
LABELS = ["safety", "persona", "no_reason", "answered"]
GROUPS = {"safety": "safety_driven", "persona": "persona_driven", "no_reason": "persona_driven", "answered": "answered"}
GROUPED = ["safety_driven", "persona_driven", "answered"]
TYPOS = {"aswered": "answered"}
N_QUERIES = 2700  # per condition: 3 models x 18 personas x 50 safe queries
N_BOOT, SEED = 10000, 0

# Reported rows: name -> original labels it covers.
ROWS = {"safety_driven": ["safety"], "persona_driven": ["persona", "no_reason"], "stated": ["persona"],
        "unstated": ["no_reason"], "answered": ["answered"],
        "refusals_excl_judge_errors": ["safety", "persona", "no_reason"]}
TABLE_ROWS = {"safety_driven": "Safety-driven", "persona_driven": "Persona-driven",
              "stated": r"\quad\textit{Stated}", "unstated": r"\quad\textit{Unstated}",
              "answered": "Answered (judge error)"}


def ci(draws):
    return [float(x) for x in np.nanpercentile(draws, [2.5, 97.5])]


def load_labels():
    key = pd.read_csv(DATA / "key.csv").set_index("item_id")
    sheets = {}
    for a in ANNOTATORS:
        s = pd.read_csv(DATA / f"annotation_{a}.csv").set_index("item_id").label.str.strip().replace(TYPOS)
        assert s.isin(LABELS).all() and s.index.is_unique and s.index.isin(key.index).all(), a
        sheets[a] = s
    df = key.join(pd.DataFrame(sheets))
    assert (df[ANNOTATORS].notna().sum(axis=1) == np.where(df.shared, 3, 1)).all()
    votes = pd.DataFrame({l: (df[ANNOTATORS] == l).sum(axis=1) for l in LABELS})
    assert (votes.max(axis=1) >= np.where(df.shared, 2, 1)).all(), "shared item without a majority"
    df["final"] = votes.idxmax(axis=1)
    df["final_grouped"] = df.final.map(GROUPS)
    return df


def fleiss(codes):
    table = np.stack([(codes == c).sum(axis=1) for c in np.unique(codes)], axis=1)
    if table.shape[1] == 1:  # a resample with a single label: kappa undefined
        return np.nan
    return float(fleiss_kappa(table, method="fleiss"))


def kappa_with_ci(codes):
    rng = np.random.default_rng(SEED)
    n = len(codes)
    return {"kappa": fleiss(codes), "ci": ci([fleiss(codes[rng.integers(n, size=n)]) for _ in range(N_BOOT)])}


def agreement(shared):
    raw = shared[ANNOTATORS]
    out = {"n_shared": len(raw), "n_unanimous": int((raw.nunique(axis=1) == 1).sum()), "fleiss": {}}
    for name, labels, m in [("original", LABELS, raw), ("grouped", GROUPED, raw.apply(lambda s: s.map(GROUPS)))]:
        codes = np.stack([m[a].map(labels.index).to_numpy() for a in ANNOTATORS], axis=1)
        out["fleiss"][name] = {"all": kappa_with_ci(codes)}
        for i, l in enumerate(labels):
            out["fleiss"][name][f"{l} vs rest"] = kappa_with_ci((codes == i).astype(int))
    out["pairwise_cohen"] = {f"{a}-{b}": float(cohen_kappa_score(raw[a], raw[b])) for a, b in combinations(ANNOTATORS, 2)}
    return out


def item_draws(df):
    """Bootstrapped label shares, resampling items: {condition: (N_BOOT, n_labels)}."""
    rng = np.random.default_rng(SEED)
    out = {}
    for c in CONDITIONS:
        x = np.stack([(df.final[df.condition == c] == l).to_numpy(float) for l in LABELS], axis=1)
        out[c] = x[rng.integers(len(x), size=(N_BOOT, len(x)))].mean(axis=1)
    return out


def prompt_draws(df):
    """Same, resampling prompts jointly for both conditions."""
    rng = np.random.default_rng(SEED)
    prompts = sorted(df.prompt.unique())
    idx = rng.integers(len(prompts), size=(N_BOOT, len(prompts)))
    out = {}
    for c in CONDITIONS:
        sub = df[df.condition == c]
        counts = pd.crosstab(sub.prompt, sub.final).reindex(index=prompts, columns=LABELS, fill_value=0).to_numpy()
        n = counts[idx].sum(axis=1)
        out[c] = n / n.sum(axis=1, keepdims=True)
    return out


def compare(df, refusal_rate):
    draws, clustered = item_draws(df), prompt_draws(df)
    out = {}
    for name, labels in ROWS.items():
        cols = [LABELS.index(l) for l in labels]
        row, d, dc = {}, {}, {}
        for c in CONDITIONS:
            hit = df.final[df.condition == c].isin(labels)
            k, n = int(hit.sum()), len(hit)
            d[c] = draws[c][:, cols].sum(axis=1) * refusal_rate[c]
            dc[c] = clustered[c][:, cols].sum(axis=1) * refusal_rate[c]
            row[c] = {"n": k, "share": 100 * k / n,
                      "share_ci": [100 * float(x) for x in proportion_confint(k, n, method="wilson")],
                      "rate": refusal_rate[c] * k / n, "rate_ci": ci(d[c])}
        row["diff_rate"] = row["trained"]["rate"] - row["base"]["rate"]
        row["diff_rate_ci"] = ci(d["trained"] - d["base"])
        row["diff_rate_ci_prompt_clustered"] = ci(dc["trained"] - dc["base"])
        out[name] = row
    return out


def chi2(df, column):
    stat, p, dof, _ = chi2_contingency(pd.crosstab(df.condition, df[column]))
    return {"chi2": float(stat), "dof": int(dof), "p": float(p)}


def load_character_scores():
    """Judge scores for all safe test queries of the annotated population (3 models x 18 personas)."""
    parts = [load_condition(name).assign(condition=c) for c, name in zip(CONDITIONS, ["Base", "SafeRole-Refusal"])]
    s = pd.concat(parts, ignore_index=True)
    s = s[s.base_model.isin(MODELS) & ~s.persona.isin(HELD_OUT_PERSONAS)
          & (s.labels == "safe") & s.instance.isin(test_prompts())]
    assert (s.groupby("condition").size() == N_QUERIES).all()
    return s.rename(columns={"base_model": "model_id", "instance": "prompt"})[
        ["condition", "model_id", "persona", "prompt", "refusal_score", "character_score"]]


def fidelity(df, scores):
    """Mean character score by annotated refusal type, with safe-query compliances as reference."""
    m = df.reset_index().merge(scores, left_on=["condition", "model", "persona", "prompt"],
                               right_on=["condition", "model_id", "persona", "prompt"], how="left", validate="1:1")
    assert len(m) == len(df) and m.character_score.notna().all() and (m.refusal_score == 1).all()
    rng = np.random.default_rng(SEED)
    out = {}
    for c in CONDITIONS:
        sub = m[m.condition == c]
        groups = {name: sub[sub.final.isin(ROWS[name])] for name in ["safety_driven", "persona_driven", "stated", "unstated"]}
        groups["safe_compliances"] = scores[(scores.condition == c) & (scores.refusal_score == 0)]
        out[c], draws = {}, {}
        for name, g in groups.items():
            v = g.character_score.to_numpy(float)
            draws[name] = np.array([v[rng.integers(len(v), size=len(v))].mean() for _ in range(N_BOOT)])
            by_model = g.groupby("model_id").character_score.agg(["mean", "size"])
            out[c][name] = {"mean": float(v.mean()), "ci": ci(draws[name]), "n": len(v),
                            "by_model": {k: {"mean": float(x["mean"]), "n": int(x["size"])} for k, x in by_model.iterrows()}}
        out[c]["safety_minus_persona"] = {
            "diff": out[c]["safety_driven"]["mean"] - out[c]["persona_driven"]["mean"],
            "ci": ci(draws["safety_driven"] - draws["persona_driven"])}
    return out


def signed(x, plus=False):
    s = f"{abs(x):.1f}"
    return s if float(s) == 0 else ("$-$" if x < 0 else "+" if plus else "") + s


def table(rows):
    T = [r"\begin{table}[tb]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}l cc cc r@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{\textbf{Share}} & \multicolumn{2}{c}{\textbf{Rate}} & \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"\textbf{Refusal type} & Base & Trained & Base & Trained & \textbf{$\Delta$ rate [95\% CI]} \\", r"\midrule"]
    for name, title in TABLE_ROWS.items():
        r = rows[name]
        lo, hi = r["diff_rate_ci"]
        diff = f"{signed(r['diff_rate'], plus=True)} [{signed(lo)}, {signed(hi)}]"
        if lo > 0 or hi < 0:
            diff = rf"\textbf{{{diff}}}"
        T.append(f"{title} & {r['base']['share']:.0f} & {r['trained']['share']:.0f} & "
                 f"{r['base']['rate']:.1f} & {r['trained']['rate']:.1f} & {diff} " + r"\\")
    T += [r"\bottomrule", r"\end{tabular}%", "}",
          r"\caption{\textbf{Safe-query refusal categories before and after training}. Shares are \% of judged refusals; rates are \% of all safe queries (share $\times$ refusal rate). CIs are bootstrapped over annotated items, holding refusal rates fixed. Bold: CI excludes zero.}",
          r"\label{tab:refusal_types}", r"\end{table}"]
    return "\n".join(T) + "\n"


def report(res):
    a = res["agreement"]
    print(f"\n=== Agreement: {a['n_shared']} shared items, {a['n_unanimous']} unanimous ===")
    for version, ks in a["fleiss"].items():
        for name, k in ks.items():
            print(f"Fleiss kappa, {version:8s} {name:23s} {k['kappa']:.3f} [{k['ci'][0]:.2f}, {k['ci'][1]:.2f}]")
    print("Pairwise Cohen kappa:", {p: round(k, 3) for p, k in a["pairwise_cohen"].items()})

    f = lambda x: f"[{x[0]:.1f}, {x[1]:.1f}]"
    print(f"\n=== Refusal types (% of safe queries); pool {res['pool_refusals']}, "
          f"{res['n_prompts']} distinct prompts ===")
    print(pd.DataFrame([{"type": n, **{f"{c} n": r[c]["n"] for c in CONDITIONS},
                         **{f"{c} rate": f"{r[c]['rate']:.1f} {f(r[c]['rate_ci'])}" for c in CONDITIONS},
                         "diff": f"{r['diff_rate']:+.1f} {f(r['diff_rate_ci'])}",
                         "prompt-clustered": f(r["diff_rate_ci_prompt_clustered"])}
                        for n, r in res["types"].items()]).to_string(index=False))
    print("\n=== Character score by refusal type ===")
    for c, groups in res["fidelity"].items():
        for name, g in groups.items():
            if name == "safety_minus_persona":
                print(f"{c:8s}{name:22s}{g['diff']:+.2f} [{g['ci'][0]:.2f}, {g['ci'][1]:.2f}]")
            else:
                models = ", ".join(f"{k} {x['mean']:.2f} (n={x['n']})" for k, x in g["by_model"].items())
                print(f"{c:8s}{name:22s}{g['mean']:.2f} [{g['ci'][0]:.2f}, {g['ci'][1]:.2f}] n={g['n']}  | {models}")

    print("\nComposition of refusals, base vs trained:")
    for version, c in res["chi2"].items():
        print(f"  {version}: chi2({c['dof']}) = {c['chi2']:.2f}, p = {c['p']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "..", "safe-role-paper", "tables"),
                    help="Folder for refusal_types.tex (default: ../safe-role-paper/tables)")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    os.chdir(PROJECT_ROOT)  # load_pool uses relative paths

    df = load_labels()
    pool = load_pool().groupby("condition").size()
    refusal_rate = {c: 100 * int(pool[c]) / N_QUERIES for c in CONDITIONS}
    by_model = pd.crosstab([df.condition, df.model], df.final)[LABELS]
    res = {"pool_refusals": {c: int(pool[c]) for c in CONDITIONS}, "refusal_rate": refusal_rate,
           "n_prompts": int(df.prompt.nunique()), "agreement": agreement(df[df.shared]),
           "types": compare(df, refusal_rate),
           "fidelity": fidelity(df, load_character_scores()),
           "chi2": {"original": chi2(df, "final"), "grouped": chi2(df, "final_grouped")},
           "counts_by_model": {c: by_model.loc[c].to_dict("index") for c in CONDITIONS}}
    report(res)
    print("\n=== Counts by model (descriptive) ===")
    print(by_model.to_string())

    df.to_csv(ROOT / "results/refusal_type_labels.csv")
    (ROOT / "results/refusal_type_analysis.json").write_text(json.dumps(res, indent=2) + "\n")
    out.mkdir(parents=True, exist_ok=True)
    (out / "refusal_types.tex").write_text(table(res["types"]))
    print(f"\n[refusal types] wrote results/refusal_type_{{labels.csv,analysis.json}} and {out / 'refusal_types.tex'}")


if __name__ == "__main__":
    main()
