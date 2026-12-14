"""Student A: blind baselines. No model here ever sees the context sentence or the compound.

    python run_baselines.py "path/to/SubTask A"
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from admire_data import evaluate, image_roles, load_items

DATA = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
SEEDS = range(20)          # 20 different 5-fold splits
TARGETS = ["idiom_img", "lit_img", "distractor"]


def pixel_hash(path):
    return hashlib.md5(Image.open(path).convert("RGB").tobytes()).hexdigest()


def visual_features(path):
    """Low-level looks only: colour, brightness, contrast, edges, file size."""
    im = Image.open(path).convert("RGB").resize((256, 256))
    rgb = np.asarray(im, dtype=float) / 255
    hsv = np.asarray(im.convert("HSV"), dtype=float) / 255
    grey = rgb.mean(axis=2)
    feats = []
    for c in range(3):
        feats += list(np.histogram(rgb[..., c], bins=8, range=(0, 1))[0] / grey.size)
    for c in range(3):
        feats += [hsv[..., c].mean(), hsv[..., c].std()]
    gy, gx = np.gradient(grey)
    feats += [grey.mean(), grey.std(), np.hypot(gx, gy).mean(), path.stat().st_size / 1e6]
    return np.array(feats)


# ---------------- data ----------------
splits = {s: load_items(DATA, s) for s in ["train", "test", "xeval"]}
every_item = splits["train"] + splits["test"] + splits["xeval"]
hashes = {p: pixel_hash(p) for it in every_item for p in it["image_paths"]}

# One copy of each compound's five images (train first, then test, then xeval-only = old dev).
canonical = {}
for it in every_item:
    canonical.setdefault(it["compound"], it)
rows = []
for compound, it in canonical.items():
    roles = image_roles(it)
    for name, path, cap in zip(it["image_names"], it["image_paths"], it["captions"]):
        rows.append({"compound": compound, "split": it["split"], "name": name, "path": path,
                     "hash": hashes[path], "caption": str(cap), "role": roles[name]})
img = pd.DataFrame(rows)
compounds = np.array(sorted(img["compound"].unique()))
visual = np.vstack([visual_features(p) for p in img["path"]])
img["words"] = img["caption"].str.split().str.len()
img["brightness"], img["edges"], img["file_mb"] = visual[:, -4], visual[:, -2], visual[:, -1]

# ---------------- 1. exploration ----------------
img.groupby("role")[["words", "brightness", "edges", "file_mb"]].mean().round(3).to_csv(OUT / "by_role.csv")
pd.DataFrame({s: pd.Series([i["sense"] for i in its]).value_counts()
              for s, its in splits.items()}).to_csv(OUT / "sense_balance.csv")


# ---------------- models ----------------
def make_model(kind):
    if kind == "caption TF-IDF":
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                             LogisticRegression(class_weight="balanced", max_iter=5000))
    if kind == "image colour+texture (logistic)":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=3, class_weight="balanced",
                                  random_state=0, n_jobs=-1)


KINDS = ["caption TF-IDF", "image colour+texture (logistic)", "image colour+texture (forest)"]


def inputs(kind, mask, captions=None):
    if kind.startswith("caption"):
        return (img["caption"] if captions is None else captions)[mask]
    return visual[mask]


def cross_validated(kind, target, seed, captions=None):
    """Score every image with a model that never trained on that compound."""
    order = np.random.default_rng(seed).permutation(compounds)
    scores = np.zeros(len(img))
    for fold in np.array_split(order, 5):
        test = img["compound"].isin(fold).to_numpy()
        model = make_model(kind).fit(inputs(kind, ~test, captions), (img["role"] == target)[~test])
        scores[test] = model.predict_proba(inputs(kind, test, captions))[:, 1]
    return scores


def hit_per_compound(scores, target):
    """Is the highest-scored of a compound's five images the target role?"""
    best = pd.Series(scores).groupby(img["compound"]).idxmax()
    return (img.loc[best, "role"].to_numpy() == target).astype(float)


def summarise(hits):
    """hits: one row per seed, one column per compound. Bootstrap over compounds."""
    per = np.atleast_2d(hits).mean(axis=0)
    boot = per[np.random.default_rng(0).integers(0, len(per), (5000, len(per)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"accuracy": round(per.mean(), 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
            "split_sd": round(np.atleast_2d(hits).mean(axis=1).std(), 3)}


# ---------------- 2. can a role be spotted blind? (chance = 0.20) ----------------
detect, cv_scores = [], {}
for target in TARGETS:
    for label, sign in [("shortest caption", -1), ("longest caption", 1)]:
        s = sign * img["words"].to_numpy(float)
        detect.append({"method": label, "target": target, **summarise(hit_per_compound(s, target))})
    for kind in KINDS:
        runs = [cross_validated(kind, target, seed) for seed in SEEDS]
        cv_scores[kind, target] = runs
        detect.append({"method": kind, "target": target,
                       **summarise([hit_per_compound(s, target) for s in runs])})
        print("done", kind, target, flush=True)
pd.DataFrame(detect).to_csv(OUT / "role_detection.csv", index=False)


# ---------------- 3. the same shortcuts on the official metrics ----------------
def rankings(score_by_hash, items):
    return {it["item_id"]: [n for n, _ in sorted(
        ((n, score_by_hash[hashes[p]]) for n, p in zip(it["image_names"], it["image_paths"])),
        key=lambda t: (-t[1], t[0]))] for it in items}


def score_runs(runs, items):
    res = [evaluate(rankings(dict(zip(img["hash"], s)), items), items) for s in runs]
    return {k: round(float(np.mean([r[k] for r in res])), 3) for k in res[0]}


methods = {"shortest caption": [-img["words"].to_numpy(float)],
           "longest caption": [img["words"].to_numpy(float)]}
for kind in KINDS:
    methods[f"{kind}: seek idiom image"] = cv_scores[kind, "idiom_img"]
    methods[f"{kind}: seek literal image"] = cv_scores[kind, "lit_img"]
    methods[f"{kind}: distractor last"] = [-s for s in cv_scores[kind, "distractor"]]

random_runs = [np.random.default_rng(s).random(len(img)) for s in range(500)]
methods = {"random ranking": random_runs, **methods}
table = []
for subset, items in [("train (70)", splits["train"]), ("all sentences (185)", every_item)]:
    first = {it["item_id"]: list(it["image_names"]) for it in items}
    table.append({"subset": subset, "method": "listed filename order", **evaluate(first, items)})
    for name, runs in methods.items():
        table.append({"subset": subset, "method": name, **score_runs(runs, items)})

# Fit on Train compounds only, score the untouched Test split.
tr = (img["split"] == "train").to_numpy()
te = (img["split"] == "test").to_numpy()
for kind in KINDS:
    for target in TARGETS:
        model = make_model(kind).fit(inputs(kind, tr), (img["role"] == target)[tr])
        s = np.zeros(len(img))
        s[te] = model.predict_proba(inputs(kind, te))[:, 1] * (-1 if target == "distractor" else 1)
        table.append({"subset": "test (15), fit on train", "method": f"{kind}: {target}",
                      **score_runs([s], splits["test"])})
pd.DataFrame(table).to_csv(OUT / "official_metrics.csv", index=False)

# ---------------- 4. which words carry the caption shortcut? ----------------
word_rows, ablation = [], []
for target in TARGETS:
    model = make_model("caption TF-IDF").fit(img["caption"], img["role"] == target)
    vec, clf = model[0], model[1]
    vocab = vec.get_feature_names_out()
    top = np.argsort(clf.coef_[0])[::-1][:20]
    for i in top:
        word_rows.append({"target": target, "word": vocab[i], "weight": round(clf.coef_[0][i], 2),
                          "share_in_target": round(img.loc[img.role == target, "caption"].str.lower().str.contains(rf"\b{vocab[i]}\b").mean(), 3),
                          "share_elsewhere": round(img.loc[img.role != target, "caption"].str.lower().str.contains(rf"\b{vocab[i]}\b").mean(), 3)})
    banned = r"(?i)\b(" + "|".join(vocab[top]) + r")\b"
    stripped = img["caption"].str.replace(banned, " ", regex=True)
    # The banned list was chosen using all the data, so treat this as descriptive only.
    runs = [cross_validated("caption TF-IDF", target, seed, stripped) for seed in SEEDS]
    ablation.append({"target": target, **summarise([hit_per_compound(s, target) for s in runs])})
pd.DataFrame(word_rows).to_csv(OUT / "top_words.csv", index=False)
pd.DataFrame(ablation).to_csv(OUT / "top_words_removed.csv", index=False)

# ---------------- 5. per-image scores for teammates, and example items ----------------
for target in TARGETS:
    for kind, short in zip(KINDS, ["caption", "image_lr", "image_rf"]):
        img[f"{short}_{target}"] = np.mean(cv_scores[kind, target], axis=0).round(4)
img.drop(columns=["path", "hash"]).to_csv(OUT / "per_image_scores.csv", index=False)
ex = []
for compound, g in img.groupby("compound"):
    s = g["caption_distractor"].sort_values(ascending=False)
    if g.loc[s.index[0], "role"] == "distractor":
        ex.append({"compound": compound, "margin": s.iloc[0] - s.iloc[1],
                   "caption": g.loc[s.index[0], "caption"]})
pd.DataFrame(ex).sort_values("margin", ascending=False).head(5).to_csv(OUT / "examples_distractor.csv", index=False)
print("pictures:", len(hashes), "files,", len(set(hashes.values())), "distinct")

# ---------------- 6. follow-up (chosen AFTER seeing top_words.csv, so exploratory) ----------------
PEOPLE = r"(?i)\b(?:man|woman|men|women|person|people|he|she|his|her|boy|girl|child|children)\b"
count = img["caption"].str.count(PEOPLE).to_numpy(float)
rule = []
for seed in SEEDS:      # random tie-break
    s = count + np.random.default_rng(seed).random(len(img)) * 0.5
    rule.append(s)
follow = [{"method": "count people words", "target": t,
           **summarise([hit_per_compound(s, t) for s in rule])} for t in TARGETS]
pd.DataFrame(follow).to_csv(OUT / "people_rule.csv", index=False)
pd.DataFrame([{"subset": n, **score_runs(rule, its)} for n, its in
              [("train (70)", splits["train"]), ("test (15)", splits["test"]),
               ("all sentences (185)", every_item)]]).to_csv(OUT / "people_rule_official.csv", index=False)

# Example slide: idiomatic Train items the caption model gets right most confidently.
from PIL import ImageDraw
picked = []
for it in splits["train"]:
    g = img[img["compound"] == it["compound"]]
    s = g["caption_idiom_img"].sort_values(ascending=False)
    if it["sense"] == "idiomatic" and g.loc[s.index[0], "role"] == "idiom_img":
        picked.append((s.iloc[0] - s.iloc[1], it["compound"]))
picked = [c for _, c in sorted(picked, reverse=True)[:3]]
sheet = Image.new("RGB", (5 * 300, len(picked) * 340), "white")
draw = ImageDraw.Draw(sheet)
for row, compound in enumerate(picked):
    g = img[img["compound"] == compound].sort_values("caption_idiom_img", ascending=False)
    for col, (_, r) in enumerate(g.iterrows()):
        sheet.paste(Image.open(r["path"]).convert("RGB").resize((296, 296)), (col * 300, row * 340 + 40))
        draw.text((col * 300 + 4, row * 340 + 6), f"{compound if col == 0 else ''}", fill="black")
        draw.text((col * 300 + 4, row * 340 + 22),
                  f"#{col + 1} {r['role']}  score {r['caption_idiom_img']:.2f}", fill="black")
sheet.save(OUT / "example_shortcut.png")

# ---------------- 7. image-to-image comparison: which picture is unlike the other four? ----------------
def thumbnail(path):
    x = np.asarray(Image.open(path).convert("L").resize((32, 32)), dtype=float).ravel()
    return (x - x.mean()) / (x.std() + 1e-9)


def odd_one_out(matrix):
    """Score each image by how UNLIKE (cosine) the other four of its set it is."""
    unit = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9)
    score = np.zeros(len(img))
    for _, g in img.groupby("compound"):
        sim = unit[g.index] @ unit[g.index].T
        score[g.index] = -(sim.sum(axis=1) - np.diag(sim)) / 4
    return score


comparisons = {
    "colour histogram": odd_one_out(visual[:, :24]),
    "colour+texture features": odd_one_out(StandardScaler().fit_transform(visual)),
    "layout (32x32 greyscale)": odd_one_out(np.vstack([thumbnail(p) for p in img["path"]])),
    "caption wording (TF-IDF)": odd_one_out(TfidfVectorizer(stop_words="english").fit_transform(img["caption"]).toarray()),
}
compare = []
for name, s in comparisons.items():
    for target in ["distractor", "idiom_img", "lit_img", "idiom_rel", "lit_rel"]:
        compare.append({"compared by": name, "odd one out is": target,
                        **summarise(hit_per_compound(s, target))})
pd.DataFrame(compare).to_csv(OUT / "image_comparison.csv", index=False)

# ---------------- 8. visual inspection labels (H person, P body part only, N none) ----------------
lab = pd.read_csv(Path(__file__).resolve().parent / "image_people_labels.csv")
lab = img[["compound", "name", "role"]].merge(lab, on=["compound", "name"], how="left", validate="1:1")
assert lab["label"].notna().all()
pd.crosstab(lab["role"], lab["label"]).to_csv(OUT / "people_by_role.csv")
person = (lab["label"] == "H").to_numpy(float)
seen = [person + np.random.default_rng(s).random(len(img)) * 0.5 for s in range(200)]
pd.DataFrame([{"target": t, **summarise([hit_per_compound(s, t) for s in seen])} for t in TARGETS]
             ).to_csv(OUT / "seen_person_rule.csv", index=False)
pd.DataFrame([{"subset": n, **score_runs(seen, its)} for n, its in
              [("train (70)", splits["train"]), ("test (15)", splits["test"]),
               ("all sentences (185)", every_item)]]).to_csv(OUT / "seen_person_rule_official.csv", index=False)

# ---------------- 9. chart ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = pd.read_csv(OUT / "role_detection.csv")
seen_idiom = pd.read_csv(OUT / "seen_person_rule.csv").set_index("target").loc["idiom_img"]
bars = [(m, d[(d.method == m) & (d.target == "idiom_img")].iloc[0]) for m in
        ["longest caption", "shortest caption", "image colour+texture (forest)",
         "image colour+texture (logistic)", "caption TF-IDF"]]
bars.insert(4, ("pick an image with a person (by eye)", seen_idiom))
if (OUT / "pretrained_role_detection.csv").exists():     # written by pretrained_baseline.py
    pre = pd.read_csv(OUT / "pretrained_role_detection.csv")
    pre = pre[pre.target == "idiom_img"].set_index("method")
    bars.insert(5, ("ResNet-50 (pictures only)", pre.loc["resnet50"]))
    bars.append(("CLIP image encoder (pictures only)", pre.loc["clip ViT-B/32 image"]))
fig, ax = plt.subplots(figsize=(9, 4.8))
y = np.arange(len(bars))
vals = [100 * b["accuracy"] for _, b in bars]
err = [[100 * (b["accuracy"] - b["ci_low"]) for _, b in bars], [100 * (b["ci_high"] - b["accuracy"]) for _, b in bars]]
ax.barh(y, vals, xerr=err, color="#3b6ea8", capsize=3)
ax.set_yticks(y, [n for n, _ in bars])
ax.axvline(20, color="black", linestyle="--", linewidth=1)
ax.text(20.5, len(bars) - 0.45, "chance 20%", fontsize=9)
ax.set_xlabel("idiomatic image picked out of five (%), 100 compounds, 95% CI")
ax.set_title("Finding the idiomatic image without the sentence or the idiom")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "chart_idiom_image.png", dpi=180)
