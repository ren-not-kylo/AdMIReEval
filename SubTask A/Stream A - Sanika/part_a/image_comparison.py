"""Student A: image comparisons. No sentence, compound or caption is given to the image methods.

    python image_comparison.py "path/to/SubTask A"

(a) odd-one-out: compare the five images with each other; the least similar one is guessed
    to be the distractor. Nothing is trained.
(b) relative features: the same classifiers as before, but each image is described by how it
    differs from the other four.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from admire_data import image_roles, load_items

DATA = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

canonical = {}
for split in ["train", "test", "xeval"]:
    for it in load_items(DATA, split):
        canonical.setdefault(it["compound"], it)

rows, colour, layout, shape, captions = [], [], [], [], []
for compound, it in canonical.items():
    roles = image_roles(it)
    for name, path, cap in zip(it["image_names"], it["image_paths"], it["captions"]):
        im = Image.open(path).convert("RGB")
        small = np.asarray(im.resize((128, 128)))
        h = np.histogramdd(small.reshape(-1, 3), bins=(4, 4, 4), range=[(0, 256)] * 3)[0].ravel()
        colour.append(np.sqrt(h / h.sum()))
        layout.append(np.asarray(im.resize((16, 16)), float).ravel() / 255)
        shape.append(hog(small.mean(axis=2) / 255, orientations=8, pixels_per_cell=(32, 32),
                         cells_per_block=(1, 1)))
        captions.append(str(cap))
        rows.append((compound, roles[name]))
img = pd.DataFrame(rows, columns=["compound", "role"])
views = {"colour histogram": np.array(colour), "16x16 thumbnail": np.array(layout),
         "edge shapes (HOG)": np.array(shape)}
views["all three"] = np.hstack(list(views.values()))
compounds = np.array(sorted(img["compound"].unique()))
groups = [np.flatnonzero(img["compound"] == c) for c in compounds]


def unit(x):
    x = x - x.mean(axis=0)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def hits(scores, role):
    return np.array([img["role"].iat[g[np.argmax(scores[g])]] == role for g in groups], float)


def summarise(h):
    per = np.atleast_2d(h).mean(axis=0)
    boot = per[np.random.default_rng(0).integers(0, len(per), (5000, len(per)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"accuracy": round(per.mean(), 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)}


# (a) odd one out
odd = []
tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(captions).toarray()
for name, x in [*views.items(), ("captions (for contrast)", tfidf)]:
    z = unit(x)
    score = np.zeros(len(img))
    for g in groups:
        sim = z[g] @ z[g].T
        score[g] = -(sim.sum(axis=1) - np.diag(sim)) / 4
    odd.append({"method": f"odd one out: {name}", "target": "distractor",
                **summarise(hits(score, "distractor"))})
pd.DataFrame(odd).to_csv(OUT / "image_odd_one_out.csv", index=False)

# (b) supervised, relative to the other four images
rel = []
for name, x in views.items():
    r = x.copy()
    for g in groups:
        r[g] = x[g] - x[g].mean(axis=0)
    for kind in ["logistic", "forest"]:
        for target in ["idiom_img", "lit_img", "distractor"]:
            y = (img["role"] == target).to_numpy()
            runs = []
            for seed in range(5 if kind == "forest" else 20):
                s = np.zeros(len(img))
                for fold in np.array_split(np.random.default_rng(seed).permutation(compounds), 5):
                    te = img["compound"].isin(fold).to_numpy()
                    m = (make_pipeline(StandardScaler(), LogisticRegression(
                            C=0.01, class_weight="balanced", max_iter=5000)) if kind == "logistic"
                         else RandomForestClassifier(n_estimators=200, min_samples_leaf=3, n_jobs=-1,
                                                     class_weight="balanced", random_state=0))
                    s[te] = m.fit(r[~te], y[~te]).predict_proba(r[te])[:, 1]
                runs.append(hits(s, target))
            rel.append({"method": f"{name} ({kind})", "target": target, **summarise(runs)})
        print("done", name, kind, flush=True)
pd.DataFrame(rel).to_csv(OUT / "image_relative.csv", index=False)
