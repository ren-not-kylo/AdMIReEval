# Part A: data and blind baselines (AdMIRe Subtask A, English)

## Read in this order
1. `checkin.md` - slide, talking points, likely questions
2. `paper_sections.md` - your draft sections
3. `results/` - every table and figure

## Run it
```
pip install pandas numpy scipy scikit-learn pillow matplotlib scikit-image
python run_baselines.py "/path/to/AdMIReEval/SubTask A"
python image_comparison.py "/path/to/AdMIReEval/SubTask A"
```
It takes a few minutes and needs no GPU. Other library versions may shift numbers slightly.

## Files
| File | What it is |
|---|---|
| `admire_data.py` | Shared loader and scorer (give to B and C) |
| `run_baselines.py` | All of Part A's experiments |
| `image_comparison.py` | Comparisons between the five images of each set |
| `image_people_labels.csv` | Person / body part / neither, for all 500 images |
| `code_walkthrough.md` | What each part of the code does, in plain English |
| `pretrained_baseline.py` | CLIP and ResNet-50 baselines, person-detector check |
| `system_papers.md` | Short summaries of four competing teams' papers |
| `verify_sample.csv` | Your labels for the 50-image sample |
| `label_images.html` | The page used to label that sample |
| `results/per_image_scores.csv` | Blind-model scores per image, for C's transparency analysis |

## Tell B and C
- `item_id` is `split:compound`. The compound alone is not unique.
- Do not train on Train and then test on Extended Evaluation: same pictures.
- C: the 85 shared compounds are a ready-made sense-flip test (same pictures, opposite sense, new sentence).
- Do not use the repository script's correlation. It depends on filenames and crashed with NumPy 2.5 / SciPy 1.18. Top-1 and DCG from `admire_data.py` match it.
- *bun in the oven* contains the same picture twice.

## Still yours to do
- [x] Check a 50-image sample of the labels (done: 50 of 50 agreed)
- [ ] Read `code_walkthrough.md` and check you can answer its questions
- [ ] Merge your sections with B's and C's; finish abstract and intro
- [ ] Revise after professor feedback
- [ ] Check your course's rules on AI help and disclose it (this code, the image labels and the draft were produced with Claude)

## Citations
Checked against the paper pages or abstracts: authors, venues and the claims made about them. The four system papers were read through a tool that summarizes pages, so open them before submitting.

## Pretrained models
`pretrained_baseline.py` needs three official weight files:
- `ViT-B-32.pt` (CLIP): https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt
- `resnet50-11ad3fa6.pth` and `fasterrcnn_resnet50_fpn_coco-258fb6c6.pth`: https://download.pytorch.org/models/
```
pip install torch torchvision git+https://github.com/openai/CLIP.git
python pretrained_baseline.py "/path/to/AdMIReEval/SubTask A" "/folder/with/the/three/files"
```
Results are in `results/pretrained_*.csv` and `results/detector_*.csv`. It took about 19 minutes on two CPU cores.
