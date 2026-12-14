# Do Multimodal Models Actually Understand Idioms, or Just the Dataset?

*Draft of Student A's sections. [B] and [C] mark where teammates' results go.*

## Abstract (draft, to finish once B and C have results)
AdMIRe (SemEval-2025 Task 1) asks systems to rank five images by how well they show the sense of a potentially idiomatic noun compound in context. We test how much can be recovered without the sentence or the compound. A bag-of-words classifier over image captions picks out the idiomatic image among five for 54% of compounds (chance 20%), and a classifier over CLIP image embeddings, with no text, does the same for 54%. Visual inspection suggests one reason: a person appears in 84% of idiomatic images but only 28% of literal ones. On the official metric over the 70 training items, this blind strategy reaches 38% top-1 accuracy, well below the best submitted systems but well above chance. [B: model results] [C: robustness results]

## 1. Introduction
Idiomatic expressions are hard for language models because their meaning is not the sum of their words. AdMIRe tests this with images: given a sentence containing a compound such as *bad apple*, a system ranks five pictures by how well they match the sense used (Pickard et al., 2025). A high score is meant to show that a system understood the sense. That reading holds only if the score cannot be reached another way.

We ask three questions. (1) Can the role of an image (idiomatic, literal, distractor) be predicted without the sentence or compound? (2) If so, what cue carries the prediction? (3) How much of the official score does that cue account for? [B and C: add questions on model performance and robustness.]

## 2. Related work
Partial-input baselines withhold part of the input to see whether a dataset can be solved anyway. In natural language inference, models that see only the hypothesis do far better than chance, which exposed artifacts from how the examples were written (Gururangan et al., 2018; Poliak et al., 2018). In visual question answering, language priors let models answer without using the image well, and Goyal et al. (2017) addressed this by pairing each question with images that lead to different answers. For figurative language, Boisson et al. (2023) showed that metaphor identification datasets can be gamed by ignoring either the target expression or its context. A partial-input baseline that fails does not prove a dataset is free of artifacts (Feng et al., 2019), so we treat our results as a lower bound.

The AdMIRe overview reports strong systems and a human benchmark, but we found no blind baseline in it; the authors list reducing dataset artifacts as future work (Pickard et al., 2025).

Strong English systems combine large language or vision-language models in several steps. PALI-NLP prompts a large language model to infer the sense and then score each image's refined caption (You et al., 2025); dutir914 votes over a fine-tuned CLIP model and a vision-language model (Wang et al., 2025); AlexUNLP-NB labels the sense, paraphrases idioms and ranks images with CLIP (Badran et al., 2025); and a zero-shot pipeline over commercial models also performed well (Alfter, 2025). Their top-1 scores fall from 0.87-0.93 on the 15 Test items to 0.72-0.83 on the 100 Extended Evaluation items. Differences by sense also appear: Alfter reports 0.94 on literal and 0.65 on idiomatic Extended items.

## 3. Methods
### 3.1 Data
We use English Subtask A: 70 Train, 15 Test and 100 Extended Evaluation items, each with a sentence, five images, five captions and a gold ranking. According to the task overview, the captions were generated with LLaVA v1.6 and then checked by people. The Extended Evaluation set reuses the pictures of the other splits under new filenames: 925 image files contain 499 distinct pictures. All 85 compounds it shares with Train and Test appear there with the opposite sense. We therefore treat the data as 100 compounds with one set of five pictures each, and never let a compound appear in both training and evaluation folds.

Per-image roles are not released. We recover them from the sense label and gold order: idiomatic, idiom-related, literal-related, literal, distractor for idiomatic sentences, and the mirrored order (distractor still last) for literal ones.

### 3.2 Blind baselines
No baseline sees the sentence or the compound.
- **Heuristics:** random ranking, filename order, shortest and longest caption.
- **Caption classifier:** TF-IDF (unigrams and bigrams) with logistic regression.
- **Image classifiers:** 34 low-level features (colour histograms, hue, saturation and value statistics, brightness, contrast, edge strength, file size) with logistic regression or a random forest.
- **Pretrained image models** (`pretrained_baseline.py`): embeddings from the image encoder of CLIP ViT-B/32 (Radford et al., 2021) and from an ImageNet-trained ResNet-50 (He et al., 2016), each with logistic regression. CLIP's text encoder is not used. We also subtract each set's average embedding, and take the image least similar to the other four.
- **Within-set comparison:** the image least similar to the other four, by colour histogram, all low-level features, a 32x32 greyscale thumbnail, or caption wording. This uses no training labels.
- **Further image comparisons** (`image_comparison.py`): odd-one-out with colour, thumbnail and edge-shape (HOG) descriptions, and classifiers on each image's difference from the average of its set.

Trained models predict one role at a time (idiomatic, literal, distractor) with 5-fold cross-validation grouped by compound, repeated over 20 random splits. Intervals are 95% bootstrap intervals over compounds.

### 3.3 Visual inspection
All 500 image files were labelled as showing a person (H), only a body part (P) or neither (N), from sheets that shuffled the five images and hid their roles. Animals, including anthropomorphic ones, count as N. The labels were produced by an AI assistant (Claude); As an automated cross-check, a Faster R-CNN detector (Ren et al., 2015) pretrained on COCO marked an image as showing a person when its person score was at least 0.7. On the 485 images labelled H or N it agreed with the labels on 86.8% (Cohen's kappa 0.74). In 59 of the 64 disagreements the label was H and the detector found no person; from a look at those images, many are cartoon figures that it appears to miss. As a human check, a team member labelled a random sample of 50 of the images without being shown the AI labels; the two agreed on all 50 (24 H, 25 N, 1 P). The other 450 were not checked by a person.

### 3.4 Metrics
Top-1 accuracy and DCG with weights [3, 1, 0, 0, 0], matching the official script. Random ranking already scores about 2.36 of a possible 3.63 DCG, so DCG should be read against that floor. The repository script's rank correlation is computed on filename strings, so renaming files changes its value; we correlate rank positions instead.

## 4. Results
### 4.1 Which roles can be found blind? (chance 20%)
| Method | Idiomatic | Literal | Distractor |
|---|---|---|---|
| Caption TF-IDF | **54.2** [45.4, 63.0] | 28.8 [21.6, 35.9] | 26.6 [19.6, 33.8] |
| CLIP ViT-B/32 image embeddings | **53.8** [44.8, 62.7] | 35.9 [27.6, 44.0] | 35.3 [27.2, 43.4] |
| ResNet-50 embeddings | 40.0 [32.0, 49.2] | 30.1 [22.6, 38.1] | 32.8 [25.1, 40.1] |
| Image features, logistic | 33.4 [25.9, 41.3] | 25.4 [18.5, 32.6] | 25.5 [18.8, 32.2] |
| Image features, forest | 30.0 [23.2, 36.8] | 28.0 [21.4, 34.4] | 29.7 [23.6, 36.1] |
| Shortest caption | 22.0 | 15.0 | 19.0 |
| Longest caption | 18.0 | 22.0 | 13.0 |

Subtracting the set average changed these embedding results by under 2 points. Choosing the least similar embedding as the distractor gave 34.0% (CLIP) and 32.0% (ResNet-50).

![Idiomatic image detection](results/chart_idiom_image.png)

### 4.2 The cue: people
| Role | Person | Body part only | Neither |
|---|---|---|---|
| Idiomatic | 84 | 3 | 13 |
| Idiom-related | 73 | 4 | 23 |
| Distractor | 40 | 2 | 58 |
| Literal | 28 | 3 | 69 |
| Literal-related | 18 | 3 | 79 |

Choosing at random among the images that show a person finds the idiomatic image 36.8% of the time (36.9% using the detector's decisions instead of the labels; the detector finds a person in 69 idiomatic and 25 literal images). CLIP does better than this rule, so it may use other cues too; we did not test which. The caption classifier's heaviest words for this role are largely about people (*man, hand, shirt, holding, person, he*). Counting people words in captions alone gives 42.1%; this rule was written after reading the weights, so it is exploratory. Removing the classifier's 20 heaviest words only lowers accuracy from 54.2% to 49.6%, so the signal is spread across many words.

![Examples](results/example_shortcut.png)

*Three Train items where the caption classifier ranks the idiomatic image first. These were selected as its most confident successes and are not typical.*

### 4.3 Comparing the five images with each other
The caption least like the other four is the distractor for 43% of compounds [33, 53]. The picture least like the others by greyscale layout is the idiomatic one for 39% [29, 49]. Colour comparisons showed little. With different descriptions the picture-only odd-one-out finds the distractor 25-31% of the time (edge shapes 31% [22, 40]). The caption result depends on text settings (35% to 43%).

Describing each picture by how its colours differ from its set's average, then training a classifier, finds the idiomatic image 42.5% of the time [34.0, 51.4], higher than the 33% from absolute low-level features. Edge shapes find the literal image 36.6% [29.0, 44.2] with a random forest. We tried many combinations of features, models and targets, so the best single values are likely optimistic.

### 4.4 Effect on the official metrics
| Strategy (Train, 70 items) | Top-1 | DCG | Top-1 idiomatic | Top-1 literal |
|---|---|---|---|---|
| Random | 20.3 | 2.36 | 20.2 | 20.5 |
| Caption: seek idiomatic image | **37.8** | **2.66** | 63.4 | 7.3 |
| Caption: push distractor last | 31.4 | 2.53 | 50.9 | 8.3 |
| CLIP: seek idiomatic image | 34.9 | 2.58 | 63.4 | 0.9 |
| ResNet-50: seek idiomatic image | 23.6 | 2.51 | 42.5 | 1.1 |
| Image features: seek idiomatic image | 28.8 | 2.53 | 37.8 | 18.1 |

Over all 185 sentences the caption strategy scores 31.0% (DCG 2.54) and the CLIP strategy 29.8% (DCG 2.52). It trades literal items for idiomatic ones. On the 15 Test items, a model fitted on Train alone scored 20.0%; a sample this small cannot separate that from the cross-validated estimate.

## 5. Discussion
**The shortcut is real but limited.** Without any context, both captions and CLIP image embeddings identify the idiomatic image far more often than chance, so the cue is not only in the caption wording. The best submitted English systems reported 0.93 top-1 on Test and 0.83 on Extended Evaluation, and the average human annotator 0.71 on the latter (Pickard et al., 2025). Our blind strategies are far below these, so the shortcut cannot by itself explain top performance. It could still inflate scores on idiomatic items, which is why results should be reported separately by sense.

**Why it likely exists.** Many idiomatic meanings describe people (*night owl*, *big cheese*), while literal readings are objects or animals. Part of the imbalance therefore comes from the language itself and is not only a fault in image generation. A model can still exploit it: "if unsure, pick the picture with a person" favours the idiomatic reading without representing it.

**The distractor is only partly detectable.** Pretrained image embeddings find it about a third of the time; comparing captions within a set does somewhat better.

**Suggestions for the benchmark.** (1) Balance people across literal and idiomatic images where the meaning allows. (2) Evaluate each compound in both senses with the same images: a single context-blind ranking can then be right for at most one of the two. The Extended Evaluation set already does this for 85 compounds. (3) Report idiomatic and literal scores separately. (4) Compute rank correlation on positions.

## 6. Limitations
- The data are small: 100 compounds.
- Only two pretrained image encoders were tested (CLIP ViT-B/32 and ResNet-50). CLIP learned from image-text pairs, so it carries semantic knowledge even without the idiom or sentence.
- Captions were written by a model (LLaVA) and checked by people, so the caption signal may partly reflect how that model words things. The caption shortcut concerns the text-only setting and need not transfer to image-based systems.
- Trained baselines learn from other compounds' gold labels. A zero-shot system would not have these.
- Cross-validation uses all 100 compounds, including those from Test.
- People labels come from one AI annotator. A person checked only a random sample of 50 of the 500 images.
- The Portuguese data and Subtask B were not analysed.

## 7. Reproducibility and data notes
`run_baselines.py` and `image_comparison.py` regenerate the tables and figures from the repository data and `image_people_labels.csv`; `pretrained_baseline.py` does the pretrained-model results (run it first so that the chart includes them). In *bun in the oven*, two of the five images are the same picture.

## References
- Alfter, D. (2025). daalft at SemEval-2025 Task 1: Multi-step zero-shot multimodal idiomaticity ranking. *SemEval*, 127-140.
- Badran, M., Nawar, Y., and El-Makky, N. (2025). AlexUNLP-NB at SemEval-2025 Task 1: A pipeline for idiom disambiguation and visual representation. *SemEval*, 546-550.
- Boisson, J., Espinosa-Anke, L., and Camacho-Collados, J. (2023). Construction artifacts in metaphor identification datasets. *EMNLP*, 6581-6590.
- Feng, S., Wallace, E., and Boyd-Graber, J. (2019). Misleading failures of partial-input baselines. *ACL*, 5533-5538.
- Goyal, Y., Khot, T., Summers-Stay, D., Batra, D., and Parikh, D. (2017). Making the V in VQA matter. *CVPR*.
- Gururangan, S., Swayamdipta, S., Levy, O., Schwartz, R., Bowman, S., and Smith, N. A. (2018). Annotation artifacts in natural language inference data. *NAACL*, 107-112.
- He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep residual learning for image recognition. *CVPR*, 770-778.
- Pickard, T., Villavicencio, A., Mi, M., He, W., Phelps, D., and Idiart, M. (2025). SemEval-2025 Task 1: AdMIRe. *SemEval*, 2597-2609.
- Poliak, A., Naradowsky, J., Haldar, A., Rudinger, R., and Van Durme, B. (2018). Hypothesis only baselines in natural language inference. **SEM*, 180-191.
- Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. *ICML*, 8748-8763.
- Ren, S., He, K., Girshick, R., and Sun, J. (2015). Faster R-CNN: Towards real-time object detection with region proposal networks. *NeurIPS*, 91-99.
- Wang, Y., Li, D., Tian, Y., Zhang, B., Wang, J., and Yang, L. (2025). dutir914 at SemEval-2025 Task 1: An integrated approach for multimodal idiomaticity representations. *SemEval*, 1198-1203.
- You, R., Mei, X., and Zhou, M. (2025). PALI-NLP at SemEval 2025 Task 1: Multimodal idiom recognition and alignment. *SemEval*, 1211-1216.
