"""Shared model interface for Streams B and C.

    from models import score_images
    scores = score_images("qwen3-vl-8b", sentence, compound, image_paths)   # one float per image, higher = better fit

Pass sentence=None (or "") for the compound-only input. Every image is scored on its own, so
the order of the images cannot change any score. The same function and the same prompt text are
used for every condition (original, paraphrase, sense flip, compound only).

Models (the names the other scripts use):
    clip-vit-b32   OpenAI CLIP ViT-B/32, cosine similarity of image and text embeddings
    clip-vit-l14   OpenAI CLIP ViT-L/14, same scoring (optional)
    llava-1.5-7b   llava-hf/llava-1.5-7b-hf, log-odds of "Yes" versus "No"
    qwen3-vl-8b    Qwen/Qwen3-VL-8B-Instruct, log-odds of "Yes" versus "No"
"""
import hashlib
from pathlib import Path

import numpy as np

REGISTRY = {
    "clip-vit-b32": {"kind": "clip", "clip_name": "ViT-B/32"},
    "clip-vit-l14": {"kind": "clip", "clip_name": "ViT-L/14"},
    "llava-1.5-7b": {"kind": "vlm", "hf": "llava-hf/llava-1.5-7b-hf", "cls": "LlavaForConditionalGeneration"},
    "qwen3-vl-8b": {"kind": "vlm", "hf": "Qwen/Qwen3-VL-8B-Instruct", "cls": "Qwen3VLForConditionalGeneration"},
}

# Fixed in advance and never tuned on the sample. Saved with every run (run_info.json).
PROMPT_SENTENCE = ("Sentence: {sentence}\nDoes this image show the meaning of '{compound}' "
                   "as used in this sentence? Answer Yes or No.")
PROMPT_COMPOUND = "Does this image show the meaning of '{compound}'? Answer Yes or No."
IMAGE_SIDE = 448            # every image is shrunk to 448 x 448 before any model sees it
YES_TOKENS = ["Yes", "▁Yes", "ĠYes", "yes", "▁yes", "Ġyes"]
NO_TOKENS = ["No", "▁No", "ĠNo", "no", "▁no", "Ġno"]

_LOADED = {}
_OPTIONS = {"dtype": "bfloat16", "load_4bit": False, "clip_weights": {}}


def configure(dtype=None, load_4bit=None, clip_weights=None):
    """Call before the first score_images call. clip_weights: {"clip-vit-b32": "/path/ViT-B-32.pt"} (optional)."""
    if dtype is not None:
        _OPTIONS["dtype"] = dtype
    if load_4bit is not None:
        _OPTIONS["load_4bit"] = load_4bit
    if clip_weights is not None:
        _OPTIONS["clip_weights"] = dict(clip_weights)


def build_prompt(sentence, compound):
    if sentence and str(sentence).strip():
        return PROMPT_SENTENCE.format(sentence=str(sentence).strip(), compound=compound)
    return PROMPT_COMPOUND.format(compound=compound)


def token_ids(tokenizer, candidates):
    """Ids of the candidate spellings that this tokenizer really has (no unknown-token ids)."""
    unk = getattr(tokenizer, "unk_token_id", None)
    ids = []
    for c in candidates:
        i = tokenizer.convert_tokens_to_ids(c)
        if i is not None and i != unk and i not in ids:
            ids.append(int(i))
    if not ids:
        raise ValueError(f"none of {candidates} is a token of this tokenizer")
    return ids


def yes_no_score(logits, yes_ids, no_ids):
    """log P(Yes) - log P(No) from next-token logits (a 1-D numpy array)."""
    def lse(ids):
        x = logits[ids].astype(np.float64)
        m = x.max()
        return m + np.log(np.exp(x - m).sum())
    return float(lse(yes_ids) - lse(no_ids))


def load_image(path):
    from PIL import Image
    return Image.open(path).convert("RGB").resize((IMAGE_SIDE, IMAGE_SIDE), Image.LANCZOS)


# ---------------------------------------------------------------- CLIP
def _verify_clip_file(path, clip_name):
    import clip
    expected = clip.clip._MODELS[clip_name].split("/")[-2]      # the sha256 is part of OpenAI's download URL
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert got == expected, f"{path} is not the official {clip_name} weights file"


def _load_clip(model_name, spec):
    import clip
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = _OPTIONS["clip_weights"].get(model_name)       # a local copy of OpenAI's file; else clip downloads it
    if path:
        _verify_clip_file(path, spec["clip_name"])
    model, preprocess = clip.load(path or spec["clip_name"], device=device)
    return {"model": model.eval(), "preprocess": preprocess, "device": device}


def _score_clip(bundle, text, image_paths):
    import clip
    import torch
    from PIL import Image
    model, device = bundle["model"], bundle["device"]
    with torch.no_grad():
        images = torch.stack([bundle["preprocess"](Image.open(p).convert("RGB")) for p in image_paths]).to(device)
        i = model.encode_image(images).float()
        t = model.encode_text(clip.tokenize([str(text)], truncate=True).to(device)).float()
        sim = ((i / i.norm(dim=1, keepdim=True)) @ (t / t.norm(dim=1, keepdim=True)).T)[:, 0]
    return [float(x) for x in sim.cpu().numpy()]


# ---------------------------------------------------------------- vision-language models
def _load_vlm(spec):
    import torch
    import transformers
    from packaging.version import Version
    from transformers import AutoProcessor

    cls = getattr(transformers, spec["cls"])
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[_OPTIONS["dtype"]]
    kwargs = {"dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype": dtype}
    if _OPTIONS["load_4bit"]:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    model = cls.from_pretrained(spec["hf"], **kwargs).eval()
    if not torch.cuda.is_available():
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = model.to(device)
    processor = AutoProcessor.from_pretrained(spec["hf"])
    tok = processor.tokenizer
    return {"model": model, "processor": processor,
            "yes": token_ids(tok, YES_TOKENS), "no": token_ids(tok, NO_TOKENS)}


def _score_vlm(bundle, sentence, compound, image_paths):
    import torch
    model, processor = bundle["model"], bundle["processor"]
    prompt = build_prompt(sentence, compound)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    scores = []
    for p in image_paths:
        inputs = processor(images=[load_image(p)], text=[text], return_tensors="pt").to(model.device, model.dtype)  # moves tensors; casts only floating ones (pixel values) to the model precision
        with torch.no_grad():                      # one forward pass, no sampling: nothing is random
            logits = model(**inputs).logits[0, -1].float().cpu().numpy()
        scores.append(yes_no_score(logits, bundle["yes"], bundle["no"]))
    return scores


# ---------------------------------------------------------------- the shared function
def score_images(model_name, sentence, compound, image_paths):
    """One relevance score per image (higher = better fit)."""
    spec = REGISTRY[model_name]
    if model_name not in _LOADED:
        _LOADED[model_name] = _load_clip(model_name, spec) if spec["kind"] == "clip" else _load_vlm(spec)
    bundle = _LOADED[model_name]
    if spec["kind"] == "clip":
        return _score_clip(bundle, sentence if sentence and str(sentence).strip() else compound, image_paths)
    return _score_vlm(bundle, sentence, compound, image_paths)


def model_info(model_name):
    """Exact model identity for the run log (revision hash where the library gives one)."""
    spec = REGISTRY[model_name]
    info = {"model": model_name, **spec}
    bundle = _LOADED.get(model_name)
    if bundle and spec["kind"] == "vlm":
        info["revision"] = getattr(bundle["model"].config, "_commit_hash", None)
        info["dtype"] = _OPTIONS["dtype"]
        info["load_4bit"] = _OPTIONS["load_4bit"]
        info["yes_token_ids"], info["no_token_ids"] = bundle["yes"], bundle["no"]
    return info
