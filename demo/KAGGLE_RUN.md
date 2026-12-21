# Training seed 1 (baseline and mirror) on Kaggle

The cloud platform is now Google Colab: use demo\COLAB_RUN.md. The Kaggle path below still works (`kaggle_run.py` defaults to `--platform kaggle`) but is not the one to follow.

Everything here is untested on Kaggle itself: the scripts were tested with fake data on this laptop only (demo\test_kaggle_prep.py). Do the benchmark of step 4 first.

## Rules (licence)

- The Kaggle dataset is PRIVATE and shared with nobody. No collaborators, never public, never "make public later".
- Only landmark arrays and repository code go up: the bundle holds `landmarks\chunk_*.npz`, `rows.npz` (two integer arrays per train.csv row, no participant id, no gloss name,
  no file name), `code\` (the repository's .py files for the training) and `MANIFEST.txt`. No videos, no poses, no train.csv, no vocab.json, no test or validation data, no weights.
- Trained weights stay private. When the research ends, everything on Kaggle is deleted (checklist at the end).
- The notebook's Internet switch stays off if the notebook offers one: nothing in these steps needs it.

## 1. Build the bundle (on this laptop)

Chunks are copied only when finished. Build it when the extraction has finished the clips you want to train on; the bundle is a snapshot.

```powershell
cd "D:\College\Projects - Resume\ASL-citizen-code"
```

```powershell
.venv_train\Scripts\python.exe demo\make_kaggle_bundle.py
```

It prints the number of chunk files, clips, rows, signers (as integer ranks) and the total size, and writes `data\kaggle_bundle\`. It refuses to overwrite (delete the folder yourself to
build again) and refuses any folder outside `data\`. Check it against its manifest at any time:

```powershell
.venv_train\Scripts\python.exe demo\make_kaggle_bundle.py --verify data\kaggle_bundle
```

## 2. Create the private dataset

On the Kaggle website: Datasets, New Dataset. Upload the CONTENTS of `data\kaggle_bundle\` with its folders kept (`landmarks`, `code`, and the files `rows.npz` and `MANIFEST.txt`).
Set the visibility to Private before you create it. Afterwards open the dataset page and compare the number of files and the sizes with `MANIFEST.txt`. Kaggle's limits on
dataset size and file count: check the Kaggle page.

## 3. Create the private notebook with the GPU on

Notebooks, New Notebook. Add the private dataset as its input. In the session options choose a GPU accelerator and leave Internet off. Notebooks are private by default: check that
yours is. Read the GPU quota and the session time limit on the Kaggle page (check the Kaggle page; they are not stated here).

Cell 1: check the packages and the GPU.

```
!python -c "import torch, numpy; print(torch.__version__, torch.cuda.is_available())"
```

It must print a version and `True`. If it prints `False`, the notebook has no GPU: turn it on in the session options and run the cell again.

Cell 2: check that the bundle is there.

```
!find /kaggle/input -name rows.npz
!find /kaggle/input -name kaggle_run.py
```

It must list one `rows.npz` and one `kaggle_run.py`.

## 4. Benchmark one epoch first

```
!python $(find /kaggle/input -name kaggle_run.py | head -1) --variant baseline --seed 1 --bench-epochs 1
```

It trains one epoch into `/kaggle/working/bench/baseline_seed1`, prints one line `BENCH baseline seed 1: 1 epoch(s), <n> s per epoch ... x 100 epochs is about <h> h`, and stops. The
projection is rough (the first epoch is slower than later ones). Compare it with the session limit on the Kaggle page. The trainer limits itself to 2 CPU threads and builds every batch on
the CPU, so the GPU may wait for data: the benchmark shows whether that matters. Then remove the benchmark folder so that it is not part of the saved output:

```
!rm -rf /kaggle/working/bench
```

## 5. Train (one variant per run)

Cell 3: type the session limit that the Kaggle page shows, in hours. Nothing is assumed: the runner refuses to start without it.

```
SESSION_HOURS = 
```

(write the number after the equals sign, for example `SESSION_HOURS = 9`, with the number from the page)

Cell 4:

```
!python $(find /kaggle/input -name kaggle_run.py | head -1) --variant baseline --seed 1 --session-hours {SESSION_HOURS}
```

Settings it uses: float32, batch size 32, 100 epochs, seed 1, the device `cuda`, the same as the local pipeline. The assumption it prints first: the limit you typed, a safety margin of 10
minutes (`--safety-minutes`), time already used before the cell (`--used-minutes`, default 0: set it if you ran other cells for a long time first). After each epoch, if less than 1.25 times the
longest epoch is left, it stops and prints `STOPPED FOR TIME after epoch N of 100`; `resume.pt` of that epoch is saved. When it reaches epoch 100 it prints `FINISHED`. Do the mirror the same
way afterwards (or in another session) with `--variant mirror`.

Output layout, the same as on the laptop: `/kaggle/working/weights/train/baseline_seed1/` and `.../mirror_seed1/`, each with `best.pt`, `last.pt`, `resume.pt` and `log.txt`.

## 6. After a session ends: continue

Save a version of the notebook before the session ends, so that what is in `/kaggle/working` is kept as the notebook's output (check the Kaggle page for how a session keeps its files).
In the next session add that output as an input of the notebook (Add data, your own notebook output), run Cell 1 to Cell 3 again, and run the same command with `--resume`:

```
!python $(find /kaggle/input -name kaggle_run.py | head -1) --variant baseline --seed 1 --session-hours {SESSION_HOURS} --resume
```

It finds the `baseline_seed1` folder with the furthest `resume.pt` under `/kaggle/input`, copies its four files to the new output folder and continues from that epoch. Without `--resume`
it refuses to start when it finds an earlier run (it never silently starts over). Repeat until `FINISHED` appears.

## 7. Download only the weights and logs

When both variants have printed `FINISHED`, save the last version. In the notebook's output, download only the two folders `weights/train/baseline_seed1` and `weights/train/mirror_seed1` (four files
each). Nothing else is in the output if you removed the benchmark folder in step 4. On this laptop, copy them so that they become:

```
D:\College\Projects - Resume\ASL-citizen-code\weights\train\baseline_seed1
D:\College\Projects - Resume\ASL-citizen-code\weights\train\mirror_seed1
```

## 8. Local evaluation (this laptop)

`run_training_pipeline.py` names its result files without the seed, so give seed 1 its own result and ONNX folders, otherwise stage 4 would see the seed 0 results and skip. The summary reads
the released-weights reproduction file; copy it (it does not depend on the seed):

```powershell
cd "D:\College\Projects - Resume\ASL-citizen-code"
```

```powershell
New-Item -ItemType Directory -Force data\eval_checkpoint_seed1 | Out-Null
Copy-Item data\eval_checkpoint\reproduce_released_float64.txt data\eval_checkpoint_seed1\
```

Look at the plan first. Both trainings must show SKIP (finished); if one shows RESUME, `resume.pt` is not at epoch 100:

```powershell
.venv_train\Scripts\python.exe demo\run_training_pipeline.py --seed 1 --stages 2,3,4,5,6 --eval-dir data\eval_checkpoint_seed1 --onnx-dir weights\seed1 --dry-run
```

Then the real run (stages 2 and 3 are skipped by the pipeline itself because the training is finished; stage 1 is not repeated):

```powershell
.venv_train\Scripts\python.exe demo\run_training_pipeline.py --seed 1 --stages 2,3,4,5,6 --eval-dir data\eval_checkpoint_seed1 --onnx-dir weights\seed1
```

The checkpoints of a Kaggle run are float32 plain state dicts like the local ones, so stages 4 to 6 treat them the same way.

## 9. Deletion checklist (when the research ends)

- [ ] On Kaggle: delete the private dataset.
- [ ] On Kaggle: delete every saved version of the notebook (they hold the weights as output) and then the notebook itself.
- [ ] On Kaggle: open "Your Work" (datasets, notebooks) and check that nothing of this project is left; empty any trash that Kaggle offers.
- [ ] On this laptop: delete the downloaded files if they are kept anywhere other than `weights\train\` (a browser downloads folder, a zip).
- [ ] On this laptop: delete `data\kaggle_bundle\` when it is no longer needed (it holds copies of the landmark chunks).
- [ ] No copy of the bundle or the weights on any cloud drive, chat or public link.
