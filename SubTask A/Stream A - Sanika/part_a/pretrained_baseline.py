"""Pretrained image-only baselines (CLIP and ResNet-50), plus an independent check of the people labels.

    python pretrained_baseline.py "path/to/SubTask A" "folder/with/the/three/weight files"

Needs torch, torchvision and OpenAI CLIP (pip install git+https://github.com/openai/CLIP.git).
CLIP weights: ViT-B-32.pt, from the link in that repository's clip/clip.py. Only its image side
is used, so no text is seen. The other two are from download.pytorch.org/models/:
    resnet50-11ad3fa6.pth                      (ImageNet image features, no text)
    fasterrcnn_resnet50_fpn_coco-258fb6c6.pth  (object detector with a "person" class)
"""
import hashlib
import sys
from pathlib import Path

import clip
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from torchvision.models import resnet50
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as TF

from admire_data import evaluate, image_roles, load_items

DATA, WEIGHTS = Path(sys.argv[1]), Path(sys.argv[2]).expanduser()
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
torch.manual_seed(0)


def load(model, filename):
    path = WEIGHTS / filename
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    # PyTorch puts the first 8 characters of the file's SHA-256 in its name.
    expected = path.stem.split("-")[-1]
    assert digest.startswith(expected), f"{filename} is incomplete or not the official file"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


splits = {s: load_items(DATA, s) for s in ["train", "test", "xeval"]}
every_item = splits["train"] + splits["test"] + splits["xeval"]
canonical = {}
for it in every_item:
    canonical.setdefault(it["compound"], it)
rows = [{"compound": c, "name": n, "path": p, "role": image_roles(it)[n]}
        for c, it in canonical.items() for n, p in zip(it["image_names"], it["image_paths"])]
img = pd.DataFrame(rows)
compounds = np.array(sorted(img["compound"].unique()))
groups = [np.flatnonzero(img["compound"] == c) for c in compounds]


def pixel_hash(p):
    return hashlib.md5(Image.open(p).convert("RGB").tobytes()).hexdigest()


img_hash = [pixel_hash(p) for p in img["path"]]
item_hash = {p: pixel_hash(p) for it in every_item for p in it["image_paths"]}

# ---------- features and detections ----------
resnet = load(resnet50(), "resnet50-11ad3fa6.pth")
resnet.fc = torch.nn.Identity()
detector = load(fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None),
                "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth")
clip_path = WEIGHTS / "ViT-B-32.pt"
assert hashlib.sha256(clip_path.read_bytes()).hexdigest() == (
    "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
), "ViT-B-32.pt is incomplete or not the official file"
clip_model, clip_preprocess = clip.load(str(clip_path), device="cpu")
features, clip_features, person_score = [], [], []
with torch.no_grad():
    for i, path in enumerate(img["path"]):
        x = TF.to_tensor(Image.open(path).convert("RGB").resize((512, 512)))
        small = TF.normalize(TF.resize(x, [224, 224], antialias=True),
                             [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        features.append(resnet(small[None])[0].numpy())
        clip_features.append(clip_model.encode_image(
            clip_preprocess(Image.open(path).convert("RGB"))[None])[0].numpy())
        det = detector([x])[0]
        people = det["scores"][det["labels"] == 1]          # COCO class 1 = person
        person_score.append(float(people.max()) if len(people) else 0.0)
        if i % 50 == 0:
            print(f"image {i}/{len(img)}", flush=True)
encoders = {}
for key, raw in [("clip ViT-B/32 image", clip_features), ("resnet50", features)]:
    raw = np.array(raw, dtype=float)
    encoders[key] = raw / np.linalg.norm(raw, axis=1, keepdims=True)


def hits(s, role):
    return np.array([img["role"].iat[g[np.argmax(s[g])]] == role for g in groups], float)


def summarise(h):
    per = np.atleast_2d(h).mean(axis=0)
    boot = per[np.random.default_rng(0).integers(0, len(per), (5000, len(per)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"accuracy": round(per.mean(), 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)}


def score_runs(runs, items):
    res = []
    for s in runs:
        by_hash = dict(zip(img_hash, s))
        pred = {it["item_id"]: [n for _, n in sorted(
            (-by_hash[item_hash[p]], n) for n, p in zip(it["image_names"], it["image_paths"]))]
            for it in items}
        res.append(evaluate(pred, items))
    return {k: round(float(np.mean([r[k] for r in res])), 3) for k in res[0]}


# ---------- pretrained image encoders: same protocol as the other baselines ----------
table, official = [], []
for name, features in encoders.items():
    relative = features.copy()
    for g in groups:
        relative[g] -= features[g].mean(axis=0)
    for label, x in [(name, features), (f"{name} relative to its set", relative)]:
        for target in ["idiom_img", "lit_img", "distractor"]:
            y = (img["role"] == target).to_numpy()
            runs = []
            for seed in range(20):
                s = np.zeros(len(img))
                for fold in np.array_split(np.random.default_rng(seed).permutation(compounds), 5):
                    te = img["compound"].isin(fold).to_numpy()
                    m = LogisticRegression(class_weight="balanced", max_iter=5000).fit(x[~te], y[~te])
                    s[te] = m.predict_proba(x[te])[:, 1]
                runs.append(s)
            table.append({"method": label, "target": target, **summarise([hits(s, target) for s in runs])})
            ranked = [-s for s in runs] if target == "distractor" else runs
            for subset, items in [("train (70)", splits["train"]), ("all sentences (185)", every_item)]:
                official.append({"method": f"{label}: {target}", "subset": subset, **score_runs(ranked, items)})
    odd = np.zeros(len(img))
    for g in groups:
        sim = features[g] @ features[g].T
        odd[g] = -(sim.sum(axis=1) - np.diag(sim)) / 4
    table.append({"method": f"{name} odd one out", "target": "distractor", **summarise(hits(odd, "distractor"))})

# ---------- person detector vs. the by-eye labels ----------
img["person_score"] = person_score
img["detector_person"] = img["person_score"] >= 0.7        # fixed before comparing
lab = img.merge(pd.read_csv(HERE / "image_people_labels.csv"), on=["compound", "name"],
                how="left", validate="1:1")
assert lab["label"].notna().all()
full = lab["label"] != "P"                                 # body-part-only images are ambiguous
agreement = {"images_compared": int(full.sum()),
             "agreement": round(float(((lab["label"] == "H") == lab["detector_person"])[full].mean()), 3),
             "cohen_kappa": round(float(cohen_kappa_score((lab["label"] == "H")[full],
                                                          lab["detector_person"][full])), 3)}
pd.DataFrame([agreement]).to_csv(OUT / "detector_vs_labels.csv", index=False)
lab[full & ((lab["label"] == "H") != lab["detector_person"])][
    ["compound", "name", "role", "label", "person_score"]].to_csv(OUT / "detector_disagreements.csv", index=False)
img.groupby("role")["detector_person"].sum().to_csv(OUT / "detector_people_by_role.csv")
flag = img["detector_person"].to_numpy(float)
runs = [flag + np.random.default_rng(s).random(len(img)) * 0.5 for s in range(200)]
table.append({"method": "detector: pick an image with a person", "target": "idiom_img",
              **summarise([hits(s, "idiom_img") for s in runs])})

pd.DataFrame(table).to_csv(OUT / "pretrained_role_detection.csv", index=False)
pd.DataFrame(official).to_csv(OUT / "pretrained_official_metrics.csv", index=False)
print(pd.DataFrame(table).to_string(index=False))
print(agreement)
