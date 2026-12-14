# Stream B discussion (fill from results/ after the GPU run)

Nothing below holds a result. Every `[ ]` is to be filled from `results/comparison.csv`, `by_sense.csv`, `pairwise.csv` and `baselines.csv`.
Say in the first line which models actually ran, their revisions (from `scores/run_info.json`) and the precision used.

## 1. Setup
Sample: the 31 items of the Stream C sheet (15 idiomatic, 16 literal). Models: CLIP ViT-B/32, LLaVA-1.5-7B, Qwen3-VL-8B-Instruct.
Score: cosine for CLIP, Yes/No log-odds for the two VLMs. Metrics: top-1, DCG (weights 3, 1, 0, 0, 0), Spearman; 95% bootstrap intervals over items.

## 2. Headline table
Top-1 on the original sentence, with interval, for each model, beside random (0.200) and the Stream A caption-only and image-only baselines.
[ ] Does any model clear the caption-only blind baseline? Judge by the intervals, not by the point estimates (n = 31).

## 3. Does scale or training buy understanding?
[ ] Model versus model, original sentence: `pairwise.csv` (exact McNemar; only discordant items count).
[ ] Idiomatic versus literal (`by_sense.csv`): a model that only matches pictures to words should do better on literal items.

## 4. Robustness (the Stream C tests, for every model)
[ ] Paraphrase: items lost and gained, McNemar p (`summary_<model>.csv`). A model that understands the idiom should survive a paraphrase that keeps the meaning.
[ ] Compound only: how much accuracy is explained by the compound words alone.
[ ] Sense flip: top-1 on the flipped gold order, and "right in both senses" (needs the model to use the sentence).
[ ] Same-top-as-original and Spearman agreement with the original ranking.

## 5. Reading the result
[ ] Which comparison supports "genuine understanding" and which would also be produced by the Stream A shortcut (the idiomatic image looks different from the others).
[ ] Whether the VLMs' Yes/No scores are biased toward Yes (compare mean score across the five images; check that the spread across images, not the level, carries the ranking).

## 6. Limitations to state
- n = 31 items, one prompt wording, no tuning; intervals are wide, so only large differences mean anything.
- Prompt and 448 x 448 resizing are the same for both VLMs but were not validated on the official test set.
- Paraphrase meaning and idiom transparency ratings are still human tasks (Stream C).
- The shuffle test is not informative for pointwise scoring.
