# Code walkthrough (Part A)

## The idea in one line
Hide the sentence and the idiom, and see how well a simple method can still guess which picture is which.

## `admire_data.py`: loading and scoring
- `load_items` reads one split and returns one entry per sentence: five image names, paths, captions and the gold order.
- `image_roles` works out which picture is which. The gold order follows a fixed pattern that depends on whether the sentence is idiomatic or literal.
- `evaluate` computes top-1 (was the first pick right?), DCG (credit for placing the two best images high) and Spearman (how similar the two orders are).

## `run_baselines.py`: the experiments
| Section | What it does |
|---|---|
| data | Keeps one copy of each compound's five pictures (100 compounds) |
| 1 | Averages caption length, brightness and so on for each role |
| 2 | Trains each model to spot one role, then checks its top pick among five |
| 3 | Turns those picks into rankings and scores them with the official metrics |
| 4 | Lists the heaviest caption words, removes them and retrains |
| 5 | Saves per-image scores and examples |
| 6 | Counts people words in captions (added after seeing section 4) |
| 7 | Finds the picture or caption least like the other four |
| 8 | Uses the person / no person labels |
| 9 | Draws the chart |

## `image_comparison.py`
Compares the five pictures by colour, small thumbnail and edge shapes, with and without training.

## `pretrained_baseline.py`
- **CLIP** and **ResNet-50** turn each picture into a list of numbers (an embedding). Logistic regression then learns which pictures tend to be idiomatic. No text goes in.
- A **person detector** (Faster R-CNN) is compared with the person / no person labels.
- **Cohen's kappa** is agreement after allowing for chance: 0 is chance, 1 is perfect.

## Terms you may be asked about
- **TF-IDF:** counts words, giving more weight to words that appear in fewer captions.
- **Logistic regression:** adds up weighted features to give a probability.
- **Random forest:** many decision trees that vote.
- **5-fold cross-validation, grouped by compound:** train on 80 compounds, test on the other 20, rotate. A compound is never in both.
- **20 seeds:** repeat with 20 different splits and average, so one lucky split does not decide the result.
- **Bootstrap interval:** resample the 100 compounds many times to see how much the number could move.

## Check yourself
1. Why is chance 20%? *Five pictures, one has the target role.*
2. Why group by compound? *The same pictures appear in more than one split, so the model could memorise them.*
3. Why is the baseline "blind"? *It never sees the sentence or the compound.*
4. Does it learn from gold labels? *Yes, from other compounds' labels.*
5. Why report idiomatic and literal separately? *Seeking the idiomatic picture helps one and hurts the other.*
