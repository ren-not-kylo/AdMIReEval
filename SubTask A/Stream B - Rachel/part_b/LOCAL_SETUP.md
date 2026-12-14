# Running the Stream B / C model tests on a laptop

Do every step in order and do not skip a check. Each CHECK says what you must see before moving on.
What was verified by the author and what was not is stated in README.md: the LLaVA and Qwen3-VL code has not been run
end to end, so the smoke test in step 8 is mandatory.

All file sizes and times below are estimates from the model cards and general experience; none were measured on your hardware.

---------------------------------------------------------------------------
## Step 0. Decide whether your laptop can run the models

Find your hardware.

- Mac: Apple menu > About This Mac. Note the chip and memory. Apple Silicon (M1 or newer) is required for GPU use; Intel Macs run CPU only.
- Windows: Task Manager > Performance. Note RAM, and GPU memory under "GPU" ("Dedicated GPU memory"). Or in PowerShell: `nvidia-smi`.
- Linux: `free -h` and `nvidia-smi`.

| Your laptop | LLaVA-1.5-7B | Qwen3-VL-8B | Notes |
|---|---|---|---|
| NVIDIA GPU, 16 GB or more | works | works | `--dtype bfloat16` (or `float16` on older cards) |
| NVIDIA GPU, 8 to 12 GB | works with `--load-4bit` | works with `--load-4bit` | 4-bit is a different precision; both models must be run the same way if you compare them |
| Apple Silicon, 32 GB or more | should work | should work | runs on the Apple GPU (MPS); slower than NVIDIA |
| Apple Silicon, 16 GB | very unlikely to fit (the weights alone are about 14 to 17 GB) | very unlikely to fit | use Google Colab or Kaggle instead (see the end) |
| No GPU, 32 GB RAM or more | runs, but very slowly | runs, but very slowly | hours per model; not measured |
| No GPU, 16 GB RAM or less | will not fit | will not fit | use Colab or Kaggle |

Also needed: about 45 GB of free disk space (models about 15 GB each plus the environment), and a charger plugged in for the whole run.

CHECK: you have written down your chip/GPU, RAM, GPU memory and free disk. If the table says "will not fit" for your laptop, skip to "If your laptop cannot run it" at the end.

Two teammates can split the work: one runs LLaVA and one runs Qwen3-VL (step 11 says how to merge). Both must use the same precision setting.

---------------------------------------------------------------------------
## Step 1. Install the base tools

1. Python 3.10, 3.11 or 3.12 (not 3.13 or newer unless you already know your PyTorch supports it).
   Check: `python --version` (on Mac/Linux you may need `python3 --version`).
2. Git. Check: `git --version`.
3. Windows only: install the "Microsoft Visual C++ Redistributable" if PyTorch later complains about a missing DLL.
4. Mac only: `xcode-select --install` if git asks for developer tools.

CHECK: both commands print a version number.

---------------------------------------------------------------------------
## Step 2. Get the project files

1. Clone the repository (skip if you already have it; then just `git pull`):
   ```
   git clone https://github.com/ren-not-kylo/AdMIReEval
   cd AdMIReEval
   git pull
   ```
2. Put the code in the project. The guide assumes this layout (it is the one the team uses):
   ```
   AdMIReEval/
     SubTask A/                                  <- the "data folder"
       train/  test/  xeval/
       subtask_a_experiment_sample-j.tsv         <- the sample sheet, same level as train/test/xeval
       Stream B - Rachel/
         part_b/                                 <- run_scores.py, analyze.py, models.py, admire_data.py, check_scores.py, scores/, results/
       Stream C - Chelsea/
         part_c/                                 <- optional: run_perturbations.py
   ```
   Unzip `part_b.zip` so that the `part_b` folder is inside `Stream B - Rachel`. Open the terminal IN `part_b`:
   ```
   cd "AdMIReEval/SubTask A/Stream B - Rachel/part_b"
   ```
   From `part_b` the data folder is two levels up, so every command below uses `--data "../.."`. If your folders are arranged differently, replace `../..` with the real path to the folder that contains `train`, `test` and `xeval` (an absolute path is fine, with quotes).
   The scripts find the sheet next to `train/`, or inside `train/` for the old layout, or anywhere below the data folder. They stop with "subtask_a_experiment_sample-j.tsv not found" if it is missing: run `git pull`.
   Everyone must use the same version of the files; use `git pull` regularly.
3. Check the data (run from `part_b`; these work on Mac/Linux and PowerShell):
   - Look at the data folder: `ls "../.."` (Windows: `dir ..\..`). You must see `train`, `test`, `xeval` and `subtask_a_experiment_sample-j.tsv`.
   - The sheet has 31 data rows:
     ```
     python -c "import pandas as pd; d=pd.read_csv('../../subtask_a_experiment_sample-j.tsv',sep='\t'); print(len(d), d.sentence_type.value_counts().to_dict())"
     ```
     Expected: `31 {'literal': 16, 'idiomatic': 15}`. (If your sheet is still inside `train/`, use `../../train/subtask_a_experiment_sample-j.tsv`.)
   - Every image in the sheet is present:
     ```
     python -c "import pandas as pd,pathlib; d=pd.read_csv('../../subtask_a_experiment_sample-j.tsv',sep='\t'); f={p.name for p in pathlib.Path('../..').glob('*/*/*.png')}; m=[d[f'image{i}_name'][j] for i in range(1,6) for j in range(len(d)) if d[f'image{i}_name'][j] not in f]; print('missing images:', len(m), m[:5])"
     ```
     Expected: `missing images: 0`. If not zero, the images did not download (try `git lfs install` then `git lfs pull`) or the clone is incomplete.
   - Check you have the fixed sheet: `git log --oneline -5` should show the flipped-order fix. `analyze.py` also stops with an error if the flipped order is wrong.

CHECK: 31 rows, 0 missing images.

---------------------------------------------------------------------------
## Step 3. Create an isolated Python environment

Create it OUTSIDE the repository (for example on your Desktop, next to the `AdMIReEval` folder) so it is never committed:

Mac / Linux:
```
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```
Windows (PowerShell):
```
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
(If PowerShell blocks the script: `Set-ExecutionPolicy -Scope Process RemoteSigned`, then retry.)

CHECK: your prompt starts with `(venv)`. `python -c "import sys; print(sys.prefix)"` prints a path inside `venv`.
Every later command is run with this environment active. Re-activate it in any new terminal.

---------------------------------------------------------------------------
## Step 4. Install PyTorch for your hardware

- NVIDIA GPU (Windows/Linux): get the exact command from https://pytorch.org/get-started/locally/ (choose Stable, your OS, Pip, CUDA). Do not use plain `pip install torch` on Windows: it installs a CPU-only build.
- Apple Silicon: `pip install torch torchvision` (the standard build includes MPS).
- CPU only: `pip install torch torchvision`.

CHECK (run it and read the line that matches your hardware):
```
python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available(), 'mps:', torch.backends.mps.is_available())"
```
- NVIDIA laptop must print `cuda: True`. If False, the wrong build is installed or the driver is old: run `nvidia-smi`; update the driver; reinstall PyTorch with the CUDA command.
- Apple Silicon must print `mps: True`.
- CPU only prints both False. That is fine, but see the warning in Step 0.

---------------------------------------------------------------------------
## Step 5. Install the other packages

```
pip install "transformers>=4.57" accelerate pillow pandas scipy numpy packaging huggingface_hub ftfy regex tqdm
pip install git+https://github.com/openai/CLIP.git
```
Only on an NVIDIA GPU, and only if you will use `--load-4bit`:
```
pip install bitsandbytes
```
(bitsandbytes does not work for this on Mac.)

CHECK:
```
python -c "import transformers; print(transformers.__version__); from transformers import Qwen3VLForConditionalGeneration, LlavaForConditionalGeneration; print('both model classes found')"
python -c "import clip; print('clip ok')"
```
Expected: version 4.57 or higher, "both model classes found", "clip ok". If the Qwen3VL import fails, your transformers is too old: `pip install -U transformers`. If it still fails, install the latest from source: `pip install git+https://github.com/huggingface/transformers` (the Qwen model card suggests this).

Write down your versions for the report: `pip freeze > my_versions.txt` (do not commit it unless asked).

---------------------------------------------------------------------------
## Step 6. Download the models (do this once, on a good connection)

Both models are public. You do not need a Hugging Face account or token.

1. Optional: choose where the models are stored. Default is `~/.cache/huggingface`. To put them on another drive with more space, set this BEFORE downloading, and set it again in every terminal that runs the test:
   - Mac/Linux: `export HF_HOME=/path/with/space/hf`
   - Windows PowerShell: `$env:HF_HOME="D:\hf"`
2. Download (each is about 14 to 18 GB; the first can take an hour on slow internet; if it stops, run the same command again and it resumes):
   ```
   hf download llava-hf/llava-1.5-7b-hf
   hf download Qwen/Qwen3-VL-8B-Instruct
   ```
   (If `hf` is not found: `pip install -U huggingface_hub` or use `huggingface-cli download <name>`.)
3. Check the downloads are complete:
   ```
   hf cache scan
   ```
   Both repositories must be listed, with sizes of roughly 14 GB (LLaVA) and 17 GB (Qwen3-VL). A repository that is only a few hundred MB means the download did not finish: run the download command again.
4. Check they load without the internet (this proves the files are complete and the later run will not try to download anything). You do this in step 8; for now just remember that setting `HF_HUB_OFFLINE=1` forces offline use.

CHECK: `hf cache scan` lists both models with the expected sizes, and your free disk space is still above 10 GB.

CLIP weights (about 340 MB) download automatically the first time CLIP runs, to `~/.cache/clip`.

---------------------------------------------------------------------------
## Step 7. Check the setup with CLIP first (cheap, and it proves your install matches the author's)

CLIP runs on any laptop in a minute or two. It reproduces the numbers already in `part_c/results/summary.csv`, so any difference means your setup differs.

From `part_b`:
```
python run_scores.py --data "../.." --models clip-vit-b32 --out ../clip_check
python analyze.py --data "../.." --scores ../clip_check --out ../clip_check_results
```
Then compare your table with the shipped one:
```
python -c "import pandas as pd; a=pd.read_csv('../clip_check_results/summary_clip-vit-b32.csv'); b=pd.read_csv('results/summary_clip-vit-b32.csv'); print('identical' if a.equals(b) else 'DIFFERENT'); print(a[a['items']=='all items'][['condition','top1_correct']])"
```
Expected: `identical`, and top1_correct of 15, 14, 17, 14 for original, paraphrase, sense_flip, compound_only.
Tiny differences in the last decimals are possible on a different CPU/GPU (for example a Mac); if `top1_correct` differs by one or two, tell the team and say which hardware you used. If the numbers differ a lot, stop and fix the setup (wrong data version is the usual cause).

CHECK: `identical`, or at most tiny floating-point differences with the same top1_correct counts.

---------------------------------------------------------------------------
## Step 8. Smoke test each language-vision model (mandatory, takes 5 to 20 minutes)

This runs 2 sheet items x 4 inputs x 5 images = 40 images per model, in a separate folder, so it cannot spoil the real results.

First force offline mode so you know nothing is downloaded during the test:
- Mac/Linux: `export HF_HUB_OFFLINE=1`
- Windows PowerShell: `$env:HF_HUB_OFFLINE="1"`
Mac only, to avoid a crash on an unsupported operation: `export PYTORCH_ENABLE_MPS_FALLBACK=1`

Run one model at a time (start with LLaVA, then Qwen3-VL). Add `--load-4bit` ONLY if the full-precision model does not fit and you are on NVIDIA. Use `--dtype float16` if bfloat16 is not supported (older NVIDIA cards, or a Mac older than macOS 14):
```
python run_scores.py --data "../.." --models llava-1.5-7b --limit 2 --out ../smoke
python run_scores.py --data "../.." --models qwen3-vl-8b  --limit 2 --out ../smoke
```
Wait for "finished". Watch for the speed: the log prints seconds elapsed after each item.

Smoke-test checks (all must pass for each model):
1. No error and no crash. (See the troubleshooting table at the end.)
2. The file has exactly 40 rows with finite scores (this replaces the one-liners; PowerShell-safe):
   ```
   python check_scores.py ../smoke --expect 40
   ```
   Expected `OK` for each model. Any non-finite score means a precision problem: try the other `--dtype`, and delete the smoke file before rerunning.
3. The scores are not all the same, and differ across the five images of an item:
   ```
   python -c "import pandas as pd; d=pd.read_csv('../smoke/qwen3-vl-8b.csv'); print(d.groupby(['item_id','input_variant']).score.agg(['min','max']).head(8))"
   ```
   If min equals max within every group, the model is ignoring the image: stop and report it.
4. `../smoke/run_info.json` lists `yes_token_ids` and `no_token_ids` for each model, each non-empty and with no overlap. Open it and look.
5. Time per image. Divide the elapsed seconds by 40. The full run is 620 images per model, so multiply the per-image time by 620. If that is more than you can leave the laptop on for, use `--load-4bit` (NVIDIA), a smaller task split (step 11), or Colab.
6. Mac only: open Activity Monitor and make sure memory pressure was not red, and nothing else heavy was running.
7. Offline worked: no download progress bars appeared during the run.

CHECK: both models pass all seven points. Delete the smoke folder afterwards (`../smoke`, which is created inside `Stream B - Rachel`), because its files must never be mixed into the real `scores/`.

---------------------------------------------------------------------------
## Step 9. The full run

Before starting:
- Plug in the charger and turn off sleep (Mac: `caffeinate -i` in front of the command; Windows: Settings > Power > Never sleep while plugged in; Linux: disable suspend). Close other heavy programs and browsers.
- Use the SAME precision flags for both models if you want to compare them, and write the flags down. Do not change them in the middle of a run.
- Decide where results go. The default is `part_b/scores/`; keep it.

Run (one command per model, or both at once on one machine). From `part_b`:
```
python run_scores.py --data "../.." --models llava-1.5-7b qwen3-vl-8b
```
(add the same `--dtype ...` / `--load-4bit` flags you used in the smoke test; Mac mini example: `caffeinate -i python run_scores.py ...`.)

It writes after every item, so if the laptop sleeps or you stop it with Ctrl+C, rerun the identical command and it continues where it stopped. Never delete half a file to "start clean" unless you also delete `run_info.json` entries for it and rerun everything for that model.

CHECK while it runs: lines of the form `llava-1.5-7b: <compound> done (N new runs, Ts)` keep appearing. The run is finished when it prints `finished; raw scores are in ...`.

---------------------------------------------------------------------------
## Step 10. Check the finished scores

For each model file in `part_b/scores/`:

1. Run the checker (from `part_b`):
   ```
   python check_scores.py scores
   ```
   Expected: one line per model ending in `OK`: 620 rows (31 items x 4 inputs x 5 images), 0 duplicates, 0 non-finite scores, 0 inputs where all five images got the same score, 31 items, and the four variants `compound_only, original, paraphrase, sense_flip`. Any `PROBLEM` line must be fixed before the analysis. For the smoke-test folder use `python check_scores.py ../smoke --expect 40`.
2. Run the analysis:
   ```
   python analyze.py --data "../.."
   ```
   Expected: no line starting with `SKIPPING`, and a table with one block per model (original, paraphrase, sense_flip, compound_only), plus the baselines table.
3. Sanity checks on the output (`results/comparison.csv`):
   - Every top1 is between 0 and 1, and the results are not all identical to CLIP's.
   - A model at or below 0.20 on the original sentence is at chance: that may be real, but first confirm Step 8 point 3 (the scores vary across images).
   - Compare with the Stream A blind baselines in `results/baselines.csv` (caption-only 0.484, image-only 0.323, chance 0.200). With 31 items the intervals are wide; do not claim a difference unless the intervals separate.
   - Yes-bias check for each VLM: the mean score across the five images may be high (always Yes). That alone is fine because the ranking uses differences between images, but write it down.
4. Check the run record: open `scores/run_info.json` and confirm it lists, for each VLM, the model name, the revision (a long hash), the precision, and the transformers and torch versions. Keep this file with the results.
5. Check that every file in `scores/` came from the same version of the sheet (`git log` shows no change to the sheet between runs). If the sheet changes, rerun everything for every model.

---------------------------------------------------------------------------
## Step 11. If two laptops share the work

1. One person runs only `--models llava-1.5-7b`, the other only `--models qwen3-vl-8b`, both with the same `--dtype` and the same 4-bit setting.
2. Each person rename `scores/run_info.json` to `scores/run_info_<yourname>.json` before sharing (the file is rewritten by each machine).
3. Copy `scores/llava-1.5-7b.csv` and `scores/qwen3-vl-8b.csv` into one `scores/` folder (the CLIP file is already there), then run `python analyze.py ...` once.
4. Do not edit the CSV files by hand. Do not commit model weights (they are in your Hugging Face cache, not in the project).

---------------------------------------------------------------------------
## Step 12. Save and share the results

```
git add scores results *.py        # run from inside part_b; never add venv, smoke or clip_check folders
git commit -m "Stream B: raw scores and results for CLIP, LLaVA, Qwen3-VL"
git push
```
Then send the `scores/` folder and `results/` folder to the person writing the report. They fill in `DISCUSSION_TEMPLATE.md` from `results/`. Also send: your hardware, your precision flags, `run_info.json`, and total run time.

---------------------------------------------------------------------------
## Troubleshooting

| Problem | What to do |
|---|---|
| `cannot import name 'Qwen3VLForConditionalGeneration'` | `pip install -U transformers`; if needed install from source (step 5). |
| `CUDA out of memory` | Close other programs; rerun with `--load-4bit` (NVIDIA only); or use a bigger machine. Delete the partial file only if its last row is incomplete (it never is, rows are written per item). |
| `Input type (float) and bias type (c10::Half/BFloat16) should be the same` | Update to the latest `part_b/models.py` (it casts pixel inputs to the model precision). If it persists, report the full error text. |
| `NaN` or `inf` scores | Try the other `--dtype`; delete the affected CSV and rerun that model fully. |
| Mac: `NotImplementedError ... MPS` | `export PYTORCH_ENABLE_MPS_FALLBACK=1` and rerun. |
| Mac: bfloat16 errors | Use `--dtype float16`. |
| `bitsandbytes` errors or "no GPU" | 4-bit only works on NVIDIA GPUs; on Mac/CPU drop `--load-4bit`. |
| Download stops or is slow | Run the same `hf download` command again; it resumes. |
| It tries to download during the test | You forgot `HF_HUB_OFFLINE=1`, or HF_HOME differs from the one used to download. Use the same value. |
| `ModuleNotFoundError: clip` | `pip install git+https://github.com/openai/CLIP.git` (needs git). |
| `FileNotFoundError` for an image | The data folder path is wrong or images are missing (step 2 check). |
| Windows: path or "filename too long" errors | Put the project close to the drive root (`C:\work\...`) and use quotes around paths with spaces. |
| `SKIPPING <model>: ... missing or mismatched` in `analyze.py` | The model's CSV is incomplete or from a different sheet. Rerun that model with the same command; do not edit the CSV. |
| The run is too slow | Check the per-image time from step 8; use 4-bit on NVIDIA, split between two laptops, or use Colab. |

---------------------------------------------------------------------------
## If your laptop cannot run it

Google Colab or Kaggle with a free T4 GPU (16 GB) can run both models with `--load-4bit` (set the runtime to GPU first).
Upload the `AdMIReEval` data and `part_b` to Drive or the notebook, run the same commands (prefix with `!` in a notebook cell), keep everything the same as above, and download `scores/` and `run_info.json` when done. Free sessions disconnect, but the run resumes from where it stopped if you save `scores/` to Drive and rerun the same command. Say in the report that 4-bit precision was used.
