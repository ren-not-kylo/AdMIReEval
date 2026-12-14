"""Shared loader and scorer for AdMIRe Subtask A (English). Used by Students A, B and C.

    items = load_items("path/to/SubTask A", "train")      # "train", "test" or "xeval"
    results = evaluate({item["item_id"]: ranked_names, ...}, items)
"""
import ast
from math import log2
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

FILES = {"train": "train/subtask_a_train.tsv", "test": "test/subtask_a_test.tsv",
         "xeval": "xeval/subtask_a_xe.tsv"}
ROLES = {"idiomatic": ["idiom_img", "idiom_rel", "lit_rel", "lit_img", "distractor"],
         "literal":   ["lit_img", "lit_rel", "idiom_rel", "idiom_img", "distractor"]}
DCG_WEIGHTS = [3, 1, 0, 0, 0]   # same as the official script


def load_items(data_dir, split):
    """One dict per sentence. item_id is split:compound, because compounds repeat across splits."""
    data_dir = Path(data_dir)
    table = pd.read_csv(data_dir / FILES[split], sep="\t")
    items = []
    for _, r in table.iterrows():
        folder = data_dir / split / r["compound"].replace("'", "_")
        names = [r[f"image{i}_name"] for i in range(1, 6)]
        order = ast.literal_eval(r["expected_order"])
        paths = [folder / n for n in names]
        assert set(order) == set(names) and all(p.exists() for p in paths), r["compound"]
        items.append({"item_id": f"{split}:{r['compound']}", "split": split,
                      "compound": r["compound"], "sense": r["sentence_type"],
                      "sentence": r["sentence"], "image_names": names, "image_paths": paths,
                      "captions": [r[f"image{i}_caption"] for i in range(1, 6)],
                      "expected_order": order})
    return items


def image_roles(item):
    """filename -> role, recovered from the sense label and the expected order."""
    return dict(zip(item["expected_order"], ROLES[item["sense"]]))


def score_item(predicted, expected):
    """Top-1, DCG (identical to the official script) and Spearman on rank positions."""
    assert sorted(predicted) == sorted(expected), "prediction must rank the same five images"
    dcg = sum(w / log2(2 + predicted.index(expected[i])) for i, w in enumerate(DCG_WEIGHTS))
    # NOTE: the official script correlates the filename strings, so its value changes if files
    # are renamed. This correlates each image's expected rank with its predicted rank.
    rho = spearmanr(range(5), [predicted.index(n) for n in expected])[0]
    return {"top1": float(predicted[0] == expected[0]), "dcg": dcg, "spearman": float(rho)}


def evaluate(predictions, items):
    """predictions: {item_id: [filenames, best first]}. Returns means overall and by sense."""
    rows = pd.DataFrame([{**score_item(predictions[i["item_id"]], i["expected_order"]),
                          "sense": i["sense"]} for i in items])
    out = {"n": len(rows)}
    for label, part in [("all", rows)] + list(rows.groupby("sense")):
        for m in ["top1", "dcg", "spearman"]:
            out[f"{m}_{label}"] = round(float(part[m].mean()), 3)
    return out

SHEET_NAME = "subtask_a_experiment_sample-j.tsv"


def find_sheet(data):
    """The Stream C sample sheet: next to train/test/xeval, or inside train/ (older layout), else searched for."""
    data = Path(data)
    for p in (data / SHEET_NAME, data / "train" / SHEET_NAME):
        if p.exists():
            return p
    hits = sorted(data.rglob(SHEET_NAME))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"{SHEET_NAME} not found under {data}")
