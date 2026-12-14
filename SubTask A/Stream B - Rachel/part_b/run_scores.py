"""Score the Stream C sample with one or more models and save every raw score.

    python run_scores.py --data "AdMIReEval/SubTask A" --models clip-vit-b32 llava-1.5-7b qwen3-vl-8b

Writes scores/<model>.csv with the columns the project plan asks for:
    item_id, model, input_variant, image_idx, score        (+ image_name, text for checking)
Input variants: original, paraphrase, sense_flip, compound_only (text taken from the sample sheet).
Safe to stop and restart: finished (item, variant) pairs are skipped. Also writes run_info.json.
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import pandas as pd

import models

HERE = Path(__file__).resolve().parent
VARIANTS = {"original": "sentence", "paraphrase": "paraphrase", "sense_flip": "sense_flip", "compound_only": None}
FIELDS = ["item_id", "model", "input_variant", "image_idx", "score", "image_name", "text"]


def sheet_path(data):
    return Path(data) / "train" / "subtask_a_experiment_sample-j.tsv"


def find_images(data):
    files = {}
    for p in sorted(Path(data).glob("*/*/*.png")):
        files.setdefault(p.name, p)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help='path to the repository folder "SubTask A"')
    ap.add_argument("--models", nargs="+", default=["clip-vit-b32"], choices=list(models.REGISTRY))
    ap.add_argument("--out", default=str(HERE / "scores"))
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--load-4bit", action="store_true", help="4-bit weights (needs a CUDA GPU and bitsandbytes)")
    ap.add_argument("--clip-weights", nargs="*", default=[], metavar="MODEL=PATH",
                    help="local copy of an official CLIP file, e.g. clip-vit-b32=/path/ViT-B-32.pt")
    ap.add_argument("--limit", type=int, default=None, help="only the first N sheet rows (for a quick test)")
    args = ap.parse_args()

    import torch
    torch.manual_seed(0)
    models.configure(dtype=args.dtype, load_4bit=args.load_4bit,
                     clip_weights=dict(x.split("=", 1) for x in args.clip_weights))
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    sheet = pd.read_csv(sheet_path(args.data), sep="\t")
    if args.limit:
        sheet = sheet.head(args.limit)
    files = find_images(args.data)

    info_path = out / "run_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {"models": {}}
    info.update({"prompt_sentence": models.PROMPT_SENTENCE, "prompt_compound_only": models.PROMPT_COMPOUND,
                 "image_side_px": models.IMAGE_SIDE, "seed": 0, "variants": VARIANTS,
                 "python": platform.python_version(), "torch": torch.__version__})
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        pass

    for name in args.models:
        path = out / f"{name}.csv"
        done = set()
        if path.exists():
            old = pd.read_csv(path)
            done = set(zip(old.item_id, old.input_variant))
        new_file = not path.exists()
        t0, n = time.time(), 0
        with open(path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, FIELDS)
            if new_file:
                w.writeheader()
            for _, r in sheet.iterrows():
                item_id = f"sheet:{r['compound']}"
                names = [r[f"image{i}_name"] for i in range(1, 6)]
                paths = [files[x] for x in names]
                for variant, col in VARIANTS.items():
                    if (item_id, variant) in done:
                        continue
                    text = r[col] if col else ""
                    scores = models.score_images(name, text, r["compound"], paths)
                    for k, (img, s) in enumerate(zip(names, scores)):
                        w.writerow({"item_id": item_id, "model": name, "input_variant": variant,
                                    "image_idx": k, "score": repr(float(s)), "image_name": img,
                                    "text": text if text else r["compound"]})
                    fh.flush()
                    n += 1
                print(f"{name}: {r['compound']} done ({n} new runs, {time.time() - t0:.0f}s)", flush=True)
        info["models"][name] = models.model_info(name)
        info_path.write_text(json.dumps(info, indent=2))
    print("finished; raw scores are in", out)


if __name__ == "__main__":
    sys.exit(main())
