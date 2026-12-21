# Training on Google Colab (baseline and mirror, any seed)

Nothing here has been run on Colab: the scripts were tested with fake data on this laptop only (demo\test_kaggle_prep.py). Wherever a step depends on how Colab or Drive works
(GPU choice, Drive mounting, session limits, disconnects, menus), this guide says "check the Colab page" and gives no numbers. Do the benchmark of step 5 first.

## Rules (licence)

- Colab is approved. The data goes into ONE private Google Drive folder that is shared with nobody: landmark arrays only (the bundle), never videos, poses, train.csv or vocab.json.
- No public link, on the folder, the zip or the notebook. Never save the notebook to GitHub (Colab offers it: do not). Do not share the notebook.
- Nothing in the notebook prints clip ids, signer ids or gloss names; the scripts print counts and seconds only. Do not add cells that print the data.
- Trained weights stay private. When the research ends, everything on Drive and Colab is deleted, including the Drive trash (checklist at the end).

## 1. Build the bundle zip (this laptop)

Build it when the extraction has finished the clips you want to train on; the bundle is a snapshot of the finished chunks.

```powershell
cd "D:\College\Projects - Resume\ASL-citizen-code"
```

```powershell
.venv_train\Scripts\python.exe demo\make_kaggle_bundle.py --zip
```

It writes `data\kaggle_bundle\`, then `data\kaggle_bundle.zip` and `data\kaggle_bundle.zip.manifest.txt`, and prints the sizes and the zip's SHA256. The manifest file holds the zip's own
SHA256 and size on its second line, followed by a copy of the manifest of the files inside. It refuses to overwrite anything. If the bundle folder already exists and you only need the zip:

```powershell
.venv_train\Scripts\python.exe demo\make_kaggle_bundle.py --zip-only
```

Check the zip's hash yourself (it must equal the first field of line 2 of the manifest file):

```powershell
(Get-FileHash -Algorithm SHA256 data\kaggle_bundle.zip).Hash
```

```powershell
(Get-Content data\kaggle_bundle.zip.manifest.txt)[1]
```

## 2. Private Drive folder and upload

In Google Drive (web), create a folder named `edusign_private`. Check that it is not shared (its sharing settings must show restricted access and no other person). Upload exactly two files into
it: `data\kaggle_bundle.zip` and `data\kaggle_bundle.zip.manifest.txt`. After the upload, open the zip's details in Drive and compare its size with the manifest. Drive storage limits and upload
limits: check the Drive page.

## 3. New notebook with a GPU runtime

Open Colab and create a new notebook. Choose a GPU runtime: where the runtime type is set and which GPUs are offered: check the Colab page. The notebook lives in your Drive: leave it unshared.
Quotas, runtime limits and what happens to idle or long sessions: check the Colab page.

## 4. Cells (paste one cell at a time)

Cell 1: mount Drive. How mounting works and what Colab asks you to allow: check the Colab page; this is its standard call.

```
from google.colab import drive
drive.mount('/content/drive')
```

Check that the folder is there (the listing must show the two files):

```
!ls /content/drive/MyDrive/edusign_private
```

If it says there is no such folder, run `!ls /content/drive` and use the folder name that Colab shows for your Drive in place of `MyDrive` in every later path.

Cell 2: the GPU and the packages.

```
!python -c "import torch, numpy; print(torch.__version__, torch.cuda.is_available())"
```

It must print a version and `True`. If it prints `False`, the runtime has no GPU: change the runtime type (check the Colab page) and run this cell again. If torch is missing, stop and report
the message: the scripts need only torch and numpy.

Cell 3: copy the zip from Drive to the Colab local disk, check its hash against the manifest, unzip to `/content/bundle`.

```
!mkdir -p /content/bundle_zip
!cp /content/drive/MyDrive/edusign_private/kaggle_bundle.zip /content/bundle_zip/
!test "$(sha256sum /content/bundle_zip/kaggle_bundle.zip | cut -c1-64)" = "$(sed -n 2p /content/drive/MyDrive/edusign_private/kaggle_bundle.zip.manifest.txt | cut -c1-64)" && echo ZIP HASH OK || echo ZIP HASH DIFFERENT
```

It must print `ZIP HASH OK`. If it prints `ZIP HASH DIFFERENT`, do not go on: upload the zip again. Then:

```
!python -c "import zipfile; zipfile.ZipFile('/content/bundle_zip/kaggle_bundle.zip').extractall('/content/bundle')"
!ls /content/bundle
```

The listing must show `MANIFEST.txt`, `code`, `landmarks` and `rows.npz`. Training reads from `/content/bundle` (the local disk, fast); only checkpoints go to Drive.

## 5. Benchmark one epoch first

```
!python /content/bundle/code/demo/kaggle_run.py --platform colab --variant baseline --seed 1 --bench-epochs 1
```

It trains one epoch on the local disk and prints one line `BENCH baseline seed 1: 1 epoch(s), <n> s per epoch ... x 100 epochs is about <h> h`, then stops. Nothing is written to Drive. The
projection is rough (the first epoch is slower than later ones). Compare it with what the Colab page says about session length. The trainer limits itself to 2 CPU threads and builds every batch on
the CPU, so the GPU may wait for data: the benchmark shows whether that matters. Remove the benchmark folder:

```
!rm -rf /content/work/bench
```

## 6. Start a training (any variant, any seed)

Cell 5: set the variant and the seed.

```
VARIANT = "baseline"
SEED = 1
```

Cell 6: train.

```
!python /content/bundle/code/demo/kaggle_run.py --platform colab --variant {VARIANT} --seed {SEED} --drive-dir /content/drive/MyDrive/edusign_private
```

What it does: float32, batch size 32, 100 epochs (the local pipeline's settings). Training runs on the local disk. After EVERY epoch it copies `best.pt`, `last.pt`, `resume.pt` and `log.txt` to
`/content/drive/MyDrive/edusign_private/weights/train/<variant>_seed<seed>/` (the same layout as `weights\train\` on this laptop). A disconnect loses at most the epoch in progress. When it reaches
epoch 100 it prints `FINISHED`. Run the mirror afterwards by changing `VARIANT` to `"mirror"` and running Cell 5 and Cell 6 again (one variant at a time: the GPU is the limit).

Session limits are not assumed. If you want the run to stop cleanly before a limit that the Colab page tells you, add `--session-hours <that number>` to the command (and `--used-minutes` for
time already used); otherwise it simply runs until Colab ends the session.

## 7. After a disconnect: resume

If the runtime was recycled, the files under `/content` are gone (check the Colab page for what a disconnect keeps). Run Cell 1, Cell 2 and Cell 3 again, then Cell 5 and Cell 6 with the same
variant and seed. Nothing else: the resume is automatic when the Drive folder holds a `resume.pt`. The runner prints `resuming from the Drive folder: resume.pt is at epoch N of 100`.

It refuses (and changes nothing on Drive) when the `resume.pt` in the Drive folder was made with another variant, seed, number of epochs, batch size or dtype than the command: use the same
settings. If the run is already complete it prints `ALREADY FINISHED` and does nothing. If you only stopped the cell in a runtime that is still alive, running Cell 6 again also works: it restarts
from what Drive holds.

## 8. Keeping the session alive

Do only what the Colab page allows: keep the notebook tab open while a cell runs, and read the Colab page for how it treats idle sessions, background execution, long cells and usage limits. Do not
use scripts, extensions or tricks to disguise activity: this guide does not give any, and the per-epoch copy to Drive means that a disconnect costs one epoch, not the run.

## 9. Download only the weights and logs

When both variants have printed `FINISHED`, in Drive (web) open `edusign_private\weights\train` and download the two folders `baseline_seed1` and `mirror_seed1` (four files each; how Drive packs a
folder download: check the Drive page). Do not download the zip. Make them end up as:

```
D:\College\Projects - Resume\ASL-citizen-code\weights\train\baseline_seed1
D:\College\Projects - Resume\ASL-citizen-code\weights\train\mirror_seed1
```

Check each folder holds `best.pt`, `last.pt`, `resume.pt` and `log.txt`.

## 10. Local evaluation (this laptop)

`run_training_pipeline.py` names its result files without the seed, so give each seed its own result and ONNX folders (otherwise stage 4 would see the seed 0 results and skip). The summary reads the
released-weights reproduction file; copy it (it does not depend on the seed). For seed 1:

```powershell
cd "D:\College\Projects - Resume\ASL-citizen-code"
```

```powershell
New-Item -ItemType Directory -Force data\eval_checkpoint_seed1 | Out-Null
Copy-Item data\eval_checkpoint\reproduce_released_float64.txt data\eval_checkpoint_seed1\
```

First the plan; both trainings must show SKIP (finished). RESUME means the `resume.pt` is not at epoch 100:

```powershell
.venv_train\Scripts\python.exe demo\run_training_pipeline.py --seed 1 --stages 2,3,4,5,6 --eval-dir data\eval_checkpoint_seed1 --onnx-dir weights\seed1 --dry-run
```

Then the real run (stages 2 and 3 are skipped by the pipeline itself because the training is finished):

```powershell
.venv_train\Scripts\python.exe demo\run_training_pipeline.py --seed 1 --stages 2,3,4,5,6 --eval-dir data\eval_checkpoint_seed1 --onnx-dir weights\seed1
```

For another seed N, use `--seed N`, `--eval-dir data\eval_checkpoint_seedN` and `--onnx-dir weights\seedN`.

## 11. Deletion checklist (when the research ends)

- [ ] Drive: delete `kaggle_bundle.zip`, `kaggle_bundle.zip.manifest.txt` and the `weights` folder, or the whole `edusign_private` folder.
- [ ] Drive: empty the Drive trash (deleted files stay in the trash until it is emptied; how: check the Drive page) and check that the folder is gone from "Shared with me" and "Recent" lists.
- [ ] Colab: delete the notebook file (it lives in your Drive; delete it from Drive too) and empty the trash again. Check the notebook was never saved to GitHub or shared.
- [ ] Colab: disconnect and delete the runtime so that `/content` (the bundle, the work folder, the zip copy) is removed (the menu: check the Colab page).
- [ ] This laptop: delete `data\kaggle_bundle\`, `data\kaggle_bundle.zip` and `data\kaggle_bundle.zip.manifest.txt` when no longer needed, and any downloaded copy outside `weights\train\` (a downloads folder, a Drive zip).
- [ ] No copy of the bundle or the weights on any other cloud drive, chat or public link.
