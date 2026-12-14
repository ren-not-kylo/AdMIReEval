"""One analysis for Streams B and C, computed only from the saved raw scores.

    python analyze.py --data "AdMIReEval/SubTask A" [--scores scores] [--blind ../part_a/results/per_image_scores.csv]

Needs no model and no GPU. For every model in scores/*.csv it ranks the five images of each item under
each input variant, scores the ranking with admire_data.score_item (top-1, DCG, Spearman: the same
function Stream A uses, with the official DCG weights), and writes to results/:

    per_item_<model>.csv      one row per sample item: every condition's top-1, DCG, Spearman, ranking
    summary_<model>.csv       Stream C's robustness tables for that model (same layout as before)
    comparison.csv            Stream B's table: every model x condition, with 95% intervals
    by_sense.csv              the same, split into idiomatic and literal items
    pairwise.csv              paired model-versus-model comparison of top-1 (exact McNemar test)
    baselines.csv             random ranking and Stream A's blind baselines on the same items
"""
import argparse
import ast
from math import log2
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, wilcoxon

from admire_data import DCG_WEIGHTS, score_item

HERE = Path(__file__).resolve().parent
CONDITIONS = ["original", "paraphrase", "sense_flip", "compound_only"]


def norm(text):
    return " ".join(str(text).lower().replace("’", "'").split())


def corrected_flip(order):
    """Opposite-sense gold: the four related images reverse, the distractor stays last."""
    return order[:4][::-1] + order[4:]


def ci(x):
    x = np.asarray(x, float)
    boot = x[np.random.default_rng(0).integers(0, len(x), (10000, len(x)))].mean(axis=1)
    return np.percentile(boot, [2.5, 97.5]).round(3)


def mcnemar(a, b):
    """a, b: 0/1 arrays over the same items. Returns (a right & b wrong, a wrong & b right, exact p)."""
    a, b = np.asarray(a), np.asarray(b)
    only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, round(float(p), 4)


def agreement(a, b):
    return spearmanr(range(5), [b.index(n) for n in a])[0]


def load_sheet(data):
    sheet = pd.read_csv(Path(data) / "train" / "subtask_a_experiment_sample-j.tsv", sep="\t")
    sheet["item_id"] = "sheet:" + sheet["compound"]
    assert sheet["item_id"].is_unique
    return sheet


def rankings(scores, sheet, model):
    """{(item_id, variant): [image names, best first]} for one model; ties keep image order."""
    s = scores[scores.model == model]
    out, missing = {}, []
    for _, r in sheet.iterrows():
        names = [r[f"image{i}_name"] for i in range(1, 6)]
        for v in CONDITIONS:
            part = s[(s.item_id == r["item_id"]) & (s.input_variant == v)].sort_values("image_idx")
            if len(part) != 5 or list(part.image_name) != names:
                missing.append((r["item_id"], v))
                continue
            order = np.argsort(-part.score.to_numpy(float), kind="stable")
            out[(r["item_id"], v)] = [names[k] for k in order]
    return out, missing


def per_item(sheet, ranks):
    rows = []
    for _, r in sheet.iterrows():
        gold = ast.literal_eval(r["expected_order"])
        flipped = corrected_flip(gold)
        sheet_flip = ast.literal_eval(r["flipped_expected_order"])
        row = {"compound": r["compound"], "sense": r["sentence_type"], "subset": r["subset"],
               "sheet_flip_matches_corrected": sheet_flip == flipped}
        base = ranks[(r["item_id"], "original")]
        for c in CONDITIONS:
            pred = ranks[(r["item_id"], c)]
            row.update({f"{c}_{k}": v for k, v in score_item(pred, flipped if c == "sense_flip" else gold).items()})
            row[f"{c}_same_top_as_original"] = int(pred[0] == base[0])
            row[f"{c}_agreement_with_original"] = agreement(base, pred)
            row[f"{c}_ranking"] = " ".join(pred)
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(items, sheet, model):
    paraphrase_ok = np.array([norm(r["compound"]) in norm(r["paraphrase"]) for _, r in sheet.iterrows()])
    subsets = {"all items": items,
               "idiomatic": items[items.sense == "idiomatic"],
               "literal": items[items.sense == "literal"],
               f"{model} right on original": items[items.original_top1 == 1],
               "paraphrase keeps compound": items[paraphrase_ok]}
    out = []
    for label, part in subsets.items():
        for cond in CONDITIONS:
            row = {"items": label, "condition": cond, "n": len(part),
                   "top1_correct": int(part[f"{cond}_top1"].sum()), "top1": round(part[f"{cond}_top1"].mean(), 3),
                   "top1_ci_low": ci(part[f"{cond}_top1"])[0], "top1_ci_high": ci(part[f"{cond}_top1"])[1],
                   "dcg": round(part[f"{cond}_dcg"].mean(), 3),
                   "spearman_with_gold": round(part[f"{cond}_spearman"].mean(), 3)}
            if cond != "original":
                row["same_top_as_original"] = int(part[f"{cond}_same_top_as_original"].sum())
                row["agreement_with_original"] = round(part[f"{cond}_agreement_with_original"].mean(), 3)
            if cond in ("paraphrase", "compound_only"):
                row["lost"], row["gained"], row["mcnemar_p"] = mcnemar(part.original_top1, part[f"{cond}_top1"])
                d = part["original_spearman"] - part[f"{cond}_spearman"]
                row["wilcoxon_p"] = round(float(wilcoxon(d).pvalue), 4) if (d != 0).any() else 1.0
            if cond == "sense_flip":
                row["right_in_both_senses"] = int(((part.original_top1 == 1) & (part.sense_flip_top1 == 1)).sum())
            out.append(row)
    return pd.DataFrame(out)


def comparison_tables(all_items):
    rows, by_sense = [], []
    for model, items in all_items.items():
        for cond in CONDITIONS:
            lo, hi = ci(items[f"{cond}_top1"])
            rows.append({"model": model, "condition": cond, "n": len(items),
                         "top1_correct": int(items[f"{cond}_top1"].sum()),
                         "top1": round(items[f"{cond}_top1"].mean(), 3), "top1_ci_low": lo, "top1_ci_high": hi,
                         "dcg": round(items[f"{cond}_dcg"].mean(), 3),
                         "spearman": round(items[f"{cond}_spearman"].mean(), 3)})
            for sense in ["idiomatic", "literal"]:
                part = items[items.sense == sense]
                lo, hi = ci(part[f"{cond}_top1"])
                by_sense.append({"model": model, "condition": cond, "sense": sense, "n": len(part),
                                 "top1_correct": int(part[f"{cond}_top1"].sum()),
                                 "top1": round(part[f"{cond}_top1"].mean(), 3), "top1_ci_low": lo, "top1_ci_high": hi,
                                 "dcg": round(part[f"{cond}_dcg"].mean(), 3)})
    return pd.DataFrame(rows), pd.DataFrame(by_sense)


def pairwise(all_items):
    out = []
    names = list(all_items)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for cond in CONDITIONS:
                only_a, only_b, p = mcnemar(all_items[a][f"{cond}_top1"], all_items[b][f"{cond}_top1"])
                out.append({"model_a": a, "model_b": b, "condition": cond,
                            "only_a_right": only_a, "only_b_right": only_b, "mcnemar_p": p})
    return pd.DataFrame(out)


def baselines(sheet, blind_path):
    k = np.arange(5)
    rows = [{"baseline": "random ranking (exact expectation)", "top1": 0.2,
             "dcg": round(float(sum(DCG_WEIGHTS) * np.mean(1 / np.log2(2 + k))), 3), "spearman": 0.0, "n": len(sheet)}]
    if blind_path and Path(blind_path).exists():
        blind = pd.read_csv(blind_path)
        for stem, label in [("caption", "Stream A blind baseline: caption words only"),
                            ("image_lr", "Stream A blind baseline: image features only (logistic regression)")]:
            hits = []
            for _, r in sheet.iterrows():
                names = [r[f"image{i}_name"] for i in range(1, 6)]
                part = blind[(blind.compound == r["compound"]) & blind.name.isin(names)].drop_duplicates("name")
                if len(part) != 5:
                    hits = None
                    break
                col = f"{stem}_{'idiom' if r['sentence_type'] == 'idiomatic' else 'lit'}_img"   # the blind score for the image that is correct in this sense
                top = part.loc[part[col].idxmax(), "name"]
                hits.append(int(top == ast.literal_eval(r["expected_order"])[0]))
            if hits is not None:
                lo, hi = ci(hits)
                rows.append({"baseline": label, "top1": round(float(np.mean(hits)), 3), "top1_ci_low": lo,
                             "top1_ci_high": hi, "n": len(hits)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scores", default=str(HERE / "scores"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--blind", default=str(HERE.parent / "part_a" / "results" / "per_image_scores.csv"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    sheet = load_sheet(args.data)
    scores = pd.concat([pd.read_csv(p) for p in sorted(Path(args.scores).glob("*.csv"))], ignore_index=True)
    all_items = {}
    for model in scores.model.unique():
        ranks, missing = rankings(scores, sheet, model)
        if missing:
            print(f"SKIPPING {model}: {len(missing)} item/variant pairs missing or mismatched, e.g. {missing[:3]}")
            continue
        items = per_item(sheet, ranks)
        assert items.sheet_flip_matches_corrected.all(), "the sheet's flipped_expected_order differs from the corrected one"
        items.to_csv(out / f"per_item_{model}.csv", index=False)
        summarise(items, sheet, model).to_csv(out / f"summary_{model}.csv", index=False)
        all_items[model] = items
    if not all_items:
        raise SystemExit("no model has a complete set of scores")
    comp, by_sense = comparison_tables(all_items)
    comp.to_csv(out / "comparison.csv", index=False)
    by_sense.to_csv(out / "by_sense.csv", index=False)
    base = baselines(sheet, args.blind)
    base.to_csv(out / "baselines.csv", index=False)
    if len(all_items) > 1:
        pairwise(all_items).to_csv(out / "pairwise.csv", index=False)
    pd.set_option("display.width", 200)
    print(comp.to_string(index=False))
    print(base.to_string(index=False))


if __name__ == "__main__":
    main()
