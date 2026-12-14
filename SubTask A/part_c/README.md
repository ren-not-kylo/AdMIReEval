# Stream C: perturbation tests (AdMIRe Subtask A, English)

> Streams B and C share one scorer (`admire_data.py`) and one analysis. The same four inputs for LLaVA and Qwen3-VL are scored by `../part_b/run_scores.py`; their robustness tables come from `../part_b/analyze.py` in the same layout as `results/summary.csv`. This script (CLIP only) gives identical numbers.

Model: zero-shot CLIP ViT-B/32. Each of the five images is ranked by similarity to the text. No training, no prompt wording added.
Sample: the 31 items in `subtask_a_experiment_sample-j.tsv` (15 idiomatic, 16 literal).

## Results (right image ranked first)

| Test | All (31) | Idiomatic items (15) | Literal items (16) | Same top image as original |
|---|---|---|---|---|
| Original sentence | 15 | 3 | 12 | - |
| Paraphrase | 14 | 4 | 10 | 25 of 31 |
| Sense flip | 17 | 12 | 5 | 11 of 31 |
| Compound only | 14 | 2 | 12 | 17 of 31 |

Idiomatic/literal columns are grouped by the ORIGINAL sentence, so in the sense-flip row the sense is reversed.

- By the sense of the sentence actually shown (original + flipped): literal 24 of 31 right, idiomatic 8 of 31.
- Right on both the original and the flipped sentence: 5 of 31.
- Of the 15 items right at baseline: 12 stay right after paraphrase, 5 are right after the flip, 11 with the compound alone.
- Paraphrase and compound-only accuracy are not significantly different from the original (McNemar p = 1.0 for both). 31 items is small, so this is not proof of no effect.
- Image shuffle: same ranking in 152 of 155 runs. All 3 differences are *bun in the oven*, which contains the same picture twice (a tie).
  CLIP scores each image separately, so shuffling cannot matter to it; this test is only informative for a model that sees all five at once.

## Problems in the sample sheet
1. `flipped_expected_order` is the whole list reversed, which puts the DISTRACTOR first (31 of 31 rows). The correct flipped
   order reverses the first four and keeps the distractor last; this matches the official opposite-sense item in 31 of 31.
   The results above use the corrected order. With the sheet's column, sense-flip top-1 would be 1 of 31. The sheet was not edited.
2. The *green fingers* paraphrase no longer contains "green fingers". Dropping that item changes little (see `results/summary.csv`).
3. All 31 sense-flip sentences are official dataset sentences for the opposite sense.
4. The items were not limited to ones CLIP already gets right, as the protocol suggested; both views are reported.

## Still for a person
- [ ] Check each paraphrase keeps the meaning (not verified here)
- [ ] Transparency ratings: `transparency_ratings_blank.csv` (rate before looking at the per-item results)
- [ ] Correlate ratings with `results/per_item.csv`
- [ ] Human comparison

## Run it
    pip install torch torchvision pandas numpy scipy pillow git+https://github.com/openai/CLIP.git
    python run_perturbations.py "/path/to/AdMIReEval/SubTask A" "/path/to/ViT-B-32.pt"

Produced with Claude; check your course's rules on AI help.
