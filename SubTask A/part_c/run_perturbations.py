"""Stream C: perturbation tests with zero-shot CLIP ViT-B/32 (no training, no prompt tuning).

    python run_perturbations.py "path/to/AdMIReEval/SubTask A" "path/to/ViT-B-32.pt"

Each image is scored by cosine similarity between its CLIP embedding and the text's.
Conditions: original sentence, paraphrase, sense flip, compound only, shuffled image order.
"""
import ast
import hashlib
import sys
from math import log2
from pathlib import Path

import clip
import numpy as np
import pandas as pd
import torch
from clip.simple_tokenizer import SimpleTokenizer
from PIL import Image
from scipy.stats import binomtest, spearmanr, wilcoxon

from admire_data import score_item

DATA, WEIGHTS = Path(sys.argv[1]), Path(sys.argv[2])
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
SHEET = DATA / "train/subtask_a_experiment_sample-j.tsv"
OFFICIAL = {"train": "train/subtask_a_train.tsv", "test": "test/subtask_a_test.tsv",
            "xeval": "xeval/subtask_a_xe.tsv"}

sheet = pd.read_csv(SHEET, sep="\t")
official = pd.concat([pd.read_csv(DATA / f, sep="\t").assign(split=s) for s, f in OFFICIAL.items()])
files = {}
for p in DATA.glob("*/*/*.png"):
    files.setdefault(p.name, p)


def pixel_hash(p):
    return hashlib.md5(Image.open(p).convert("RGB").tobytes()).hexdigest()


def norm(text):
    return " ".join(str(text).lower().replace("’", "'").split())


def corrected_flip(order):
    """Opposite-sense gold: the four related images reverse, the distractor stays last."""
    return order[:4][::-1] + order[4:]


# ---------------- 1. check the sheet against the official data ----------------
tokenizer = SimpleTokenizer()
checks = []
for _, r in sheet.iterrows():
    order = ast.literal_eval(r["expected_order"])
    given_flip = ast.literal_eval(r["flipped_expected_order"])
    names = [r[f"image{i}_name"] for i in range(1, 6)]
    same = official[official["compound"] == r["compound"]]
    match = same[same["sentence"].map(norm) == norm(r["sentence"])]
    # an official item for the same compound with the opposite sense, to confirm the flipped gold
    opposite = same[same["sentence_type"] != r["sentence_type"]]
    flip_confirmed = ""
    if len(opposite):
        o = opposite.iloc[0]
        folder = DATA / o["split"] / o["compound"].replace("'", "_")
        official_flip = [pixel_hash(folder / n) for n in ast.literal_eval(o["expected_order"])]
        ours = [pixel_hash(files[n]) for n in corrected_flip(order)]
        flip_confirmed = bool(official_flip == ours)
    root = r["compound"].lower().replace("’", "'")
    checks.append({
        "compound": r["compound"],
        "images_found": all(n in files for n in names),
        "sentence_in_official_data": bool(len(match)),
        "gold_matches_official": bool(len(match)) and ast.literal_eval(match.iloc[0]["expected_order"]) == order
                                 and match.iloc[0]["sentence_type"] == r["sentence_type"],
        "compound_in_paraphrase": root in norm(r["paraphrase"]),
        "compound_in_sense_flip": root in norm(r["sense_flip"]),
        "sheet_flip_order_is_full_reversal": given_flip == order[::-1],
        "sheet_flip_order_puts_distractor_first": given_flip[0] == order[4],
        "corrected_flip_matches_official_opposite_item": flip_confirmed,
        "sense_flip_is_an_official_sentence": bool((same["sentence"].map(norm) == norm(r["sense_flip"])).any()),
        **{f"{c}_over_clip_limit": len(tokenizer.encode(str(r[c]))) > 75
           for c in ["sentence", "paraphrase", "sense_flip"]},
    })
checks = pd.DataFrame(checks)
checks.to_csv(OUT / "sheet_checks.csv", index=False)

# ---------------- 2. run CLIP ----------------
assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == (
    "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"), "not the official ViT-B-32.pt"
torch.manual_seed(0)
model, preprocess = clip.load(str(WEIGHTS), device="cpu")


def rank(text, names):
    """Filenames, best first, plus their similarities."""
    with torch.no_grad():
        images = torch.stack([preprocess(Image.open(files[n]).convert("RGB")) for n in names])
        i = model.encode_image(images)
        t = model.encode_text(clip.tokenize([str(text)], truncate=True))
        sim = ((i / i.norm(dim=1, keepdim=True)) @ (t / t.norm(dim=1, keepdim=True)).T)[:, 0].numpy()
    return [names[k] for k in np.argsort(-sim, kind="stable")], dict(zip(names, sim.round(5)))


def score(pred, gold):
    # the one scoring function shared with Streams A and B (admire_data.py, official DCG weights)
    r = score_item(pred, gold)
    return {"top1": int(r["top1"]), "dcg": r["dcg"], "spearman": r["spearman"]}


def agreement(a, b):
    return spearmanr(range(5), [b.index(n) for n in a])[0]


rng = np.random.default_rng(0)
rows, reorder = [], []
for _, r in sheet.iterrows():
    names = [r[f"image{i}_name"] for i in range(1, 6)]
    gold = ast.literal_eval(r["expected_order"])
    flipped = corrected_flip(gold)
    ranks = {c: rank(r[col], names)[0] for c, col in
             [("original", "sentence"), ("paraphrase", "paraphrase"),
              ("sense_flip", "sense_flip"), ("compound_only", "compound")]}
    row = {"compound": r["compound"], "sense": r["sentence_type"], "subset": r["subset"]}
    for cond, pred in ranks.items():
        target = flipped if cond == "sense_flip" else gold
        row.update({f"{cond}_{k}": v for k, v in score(pred, target).items()})
        row[f"{cond}_same_top_as_original"] = int(pred[0] == ranks["original"][0])
        row[f"{cond}_agreement_with_original"] = agreement(ranks["original"], pred)
        row[f"{cond}_ranking"] = " ".join(pred)
    # the sheet's own flipped order, kept only to show the effect of the error
    row["sense_flip_top1_using_sheet_order"] = int(ranks["sense_flip"][0] == ast.literal_eval(r["flipped_expected_order"])[0])
    rows.append(row)
    for k in range(5):
        shuffled = list(rng.permutation(names))
        pred = rank(r["sentence"], shuffled)[0]
        reorder.append({"compound": r["compound"], "shuffle": k, "same_ranking": int(pred == ranks["original"])})
    print(r["compound"], flush=True)
items = pd.DataFrame(rows)
items.to_csv(OUT / "per_item.csv", index=False)
pd.DataFrame(reorder).to_csv(OUT / "image_reorder.csv", index=False)


# ---------------- 3. summaries and paired tests ----------------
def ci(x):
    x = np.asarray(x, float)
    boot = x[np.random.default_rng(0).integers(0, len(x), (10000, len(x)))].mean(axis=1)
    return np.percentile(boot, [2.5, 97.5]).round(3)


def mcnemar(a, b):
    lost, gained = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = binomtest(lost, lost + gained, 0.5).pvalue if lost + gained else 1.0
    return lost, gained, round(p, 4)


good = checks["compound_in_paraphrase"].to_numpy()
subsets = {"all items": items,
           "idiomatic": items[items.sense == "idiomatic"],
           "literal": items[items.sense == "literal"],
           "CLIP right on original": items[items.original_top1 == 1],
           "paraphrase keeps compound": items[good]}
summary = []
for label, part in subsets.items():
    for cond in ["original", "paraphrase", "sense_flip", "compound_only"]:
        row = {"items": label, "condition": cond, "n": len(part),
               "top1_correct": int(part[f"{cond}_top1"].sum()),
               "top1": round(part[f"{cond}_top1"].mean(), 3),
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
        summary.append(row)
pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)

print(pd.DataFrame(summary).to_string(index=False))
print("\nreorder: same ranking in", sum(x["same_ranking"] for x in reorder), "of", len(reorder))
print("sense flip top-1 if the sheet's order is used:", int(items.sense_flip_top1_using_sheet_order.sum()), "of", len(items))
print(checks.drop(columns="compound").apply(lambda c: c.astype(str).value_counts().to_dict()).to_string())
for col in ["images_found", "sentence_in_official_data", "gold_matches_official", "compound_in_paraphrase", "compound_in_sense_flip"]:
    print("failing", col, list(checks.loc[~checks[col].astype(bool), "compound"]))
for col in [c for c in checks if c.endswith("limit")]:
    print(col, list(checks.loc[checks[col], "compound"]))
