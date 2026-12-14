# Stream B: model comparison on the Stream C sample (AdMIRe Subtask A, English)

One pipeline serves Streams B and C. A model scores every image once per input, the raw scores are saved,
and one analysis script turns the saved scores into every table. Nothing in the analysis depends on which model
made the scores, so the models are compared under identical equations.

## Status (read this first)

| Model | Scores | Status |
|---|---|---|
| CLIP ViT-B/32 | `scores/clip-vit-b32.csv` | **Run.** Reproduces Stream C's summary table exactly (20 rows, every column). |
| LLaVA-1.5-7B (`llava-hf/llava-1.5-7b-hf`) | none yet | **Not run.** Code written, not tested end to end. Needs a GPU machine. |
| Qwen3-VL-8B-Instruct (`Qwen/Qwen3-VL-8B-Instruct`) | none yet | **Not run.** Code written, not tested end to end. Needs a GPU machine. |

The workspace this was built in could not run the two language-vision models: Hugging Face downloads are blocked
there, and it has 7 GB of memory and no GPU (the models need about 16 GB of GPU memory, or about 6 to 8 GB with 4-bit loading).
What was tested here: the CLIP path, the scoring and analysis code, the Yes/No score arithmetic (against a direct
softmax), the token lookup (with a stand-in tokenizer), the prompt text, and that the scorer is the same function Stream A uses.
What was NOT tested: loading either model, the chat templates, and the real token ids. Expect to fix a small error
on the first GPU run; run `--limit 2` first.

## Run the two models (about 30 minutes on one 16 GB or larger GPU)

```bash
# run from inside part_b; "../.." is the SubTask A folder when part_b sits in SubTask A/Stream B - Rachel/
pip install "transformers>=4.57" accelerate pillow pandas scipy torch
pip install git+https://github.com/openai/CLIP.git     # only needed for the CLIP rows
# pip install bitsandbytes                              # only with --load-4bit (a 16 GB card or smaller)

# smoke test: 2 sheet items x 4 inputs x 5 images per model
python run_scores.py --data "../.." --models llava-1.5-7b qwen3-vl-8b --limit 2 --out ../smoke

# full run: 31 items x 4 inputs x 5 images = 620 images per model; safe to stop and restart
python run_scores.py --data "../.." --models clip-vit-b32 llava-1.5-7b qwen3-vl-8b

python analyze.py --data "../.."
```
Add `--load-4bit` on a small GPU, or `--dtype float16` on a card without bfloat16. If you change the precision,
use the same for both models and say so in the write-up. Then commit `scores/` (including `run_info.json`, which records
prompts, library versions, model revisions and token ids) and `results/`.

## What makes B and C consistent

| Point | How it is fixed |
|---|---|
| Same items | Both read `subtask_a_experiment_sample-j.tsv` (31 rows). `analyze.py` stops if the sheet's `flipped_expected_order` disagrees with the corrected flip. |
| Same inputs | Four variants for every model: original sentence, paraphrase, sense flip, compound only (text taken from the sheet). |
| Same score equations | `admire_data.score_item` is the only scorer: top-1, DCG with the official weights [3, 1, 0, 0, 0], Spearman on rank positions. Stream A uses it; `part_c/run_perturbations.py` now imports it (its output files were checked byte for byte against the earlier ones). |
| Same ranking rule | Best score first, ties keep image order (`np.argsort(-score, kind="stable")`). |
| Same statistics | Bootstrap 95% intervals over items (10,000 resamples, seed 0), exact McNemar, Wilcoxon, in `analyze.py` only. |
| Same images | Every image is scored on its own. VLMs see it resized to 448 x 448 (the same for both). CLIP uses its own preprocessing. |
| Same interface | `models.score_images(model_name, sentence, compound, image_paths) -> list[float]` for every model. |

## How each model produces a score

- **CLIP:** cosine similarity of the image and the text embedding. The text is the sentence, or the compound for compound-only.
- **LLaVA, Qwen3-VL (pointwise):** one image plus the prompt below, then one forward pass. Score = log P(Yes) minus log P(No) at the first answer position
  (all spellings of Yes and No that the tokenizer has are pooled with a log-sum-exp). No sampling, no randomness.

```
Sentence: {sentence}
Does this image show the meaning of '{compound}' as used in this sentence? Answer Yes or No.
```
Compound-only drops the first line and the phrase "as used in this sentence". The prompt is fixed before any run and must not be tuned on this sample.
Because each image is scored alone, shuffling the image order cannot change a score, so the shuffle test is skipped for every model
(Stream C's CLIP shuffle result stands as a check that the code has no order bug).

## Outputs (`results/`)

| File | Content |
|---|---|
| `comparison.csv` | every model x condition: top-1 with 95% interval, DCG, Spearman |
| `by_sense.csv` | the same, idiomatic and literal items apart |
| `summary_<model>.csv` | Stream C's robustness tables for that model (same layout as `part_c/results/summary.csv`, including "right on original" and McNemar/Wilcoxon) |
| `per_item_<model>.csv` | one row per item with every condition's metrics and ranking |
| `pairwise.csv` | model-versus-model exact McNemar on top-1 (written when two or more models are present) |
| `baselines.csv` | random ranking and Stream A's blind baselines, on the same 31 items |

Raw scores (`scores/<model>.csv`) have the columns `item_id, model, input_variant, image_idx, score, image_name, text`.
Filtering to Stream B's "successful cases" later needs no rerun: pick the items from `per_item_<model>.csv` (`original_top1 == 1`) or the `right on original` rows of `summary_<model>.csv`.

## What the CLIP numbers say here (n = 31, so intervals are wide)

Top-1 on original / paraphrase / sense flip / compound only: 15, 14, 17, 14 of 31. Stream A's caption-only blind baseline gets 15 of 31 on the same
items (0.484, interval 0.323 to 0.677) and its image-only baseline 10 of 31 (0.323), against 0.200 by chance. CLIP is therefore not clearly above
the cheating floor on this sample. The two blind baselines use the Stream A scores obtained by cross-validation, so they are fair references.

`DISCUSSION_TEMPLATE.md` is the write-up skeleton for the two models. It holds no numbers; fill it from `results/` after the GPU run.
