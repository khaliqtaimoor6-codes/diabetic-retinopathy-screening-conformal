# DR Screening: step-by-step guide (Google Colab + Drive → Streamlit)

## How the project is organised

All data, checkpoints and results live in **one Drive folder**, `MyDrive/dr-screening/`. Each notebook builds it up:

```
MyDrive/dr-screening/
├── data/                    ← put your APTOS zip here (IDRiD zip too, optional)
├── cache/dr_cache_384.zip   ← notebook 01 (preprocessed images + splits.csv)   CHECKPOINT 1
├── cache/dr_cache_512.zip   ← notebook 01 (for the optional 512 px run)
├── figures/                 ← notebook 01 (EDA figures for the report)
├── runs/<RUN_NAME>/         ← notebook 02 (last.pth, best_model.pth, run_summary.json)   CHECKPOINT 2
└── export.zip               ← notebook 03 (model + conformal.json + results + samples)   CHECKPOINT 3
```

### Why this layout fixes slow Colab loading
Colab reads files on Drive over the network, one at a time. Thousands of images therefore take a very long time to load.
The fix is to **copy one zip file from Drive to Colab's local disk (`/content`) and unzip it there**. A single big file copies quickly, and after that every image read is a local SSD read.
- Notebook 01 does this for the raw APTOS zip. It then saves the preprocessed images back to Drive as one zip, `dr_cache_384.zip`.
- Notebooks 02 and 03 start by copying and unzipping that cache to `/content/data`. This takes about 1–2 min per session, and epochs then run at full GPU speed.
- Nothing ever trains from `/content/drive/...` directly.

| Phase | Notebook | Runtime | Time |
|---|---|---|---|
| 1 | `01_data_prep.ipynb` | CPU | 30–45 min, **once** |
| 2 | `02_train.ipynb` | T4 GPU | 40–80 min **per experiment** |
| 3 | `03_evaluate_conformal_export.ipynb` | T4 GPU | ~10 min |
| 4 | Streamlit app | your laptop, then Streamlit Cloud | — |
| 5 | Report and slides | — | — |

---

## Phase 0: put the data on Drive (once)

1. **APTOS: let Colab download it from Kaggle (recommended).** Nothing gets uploaded from your laptop.
   1. Go to kaggle.com → APTOS 2019 competition → **Rules** → *I understand and accept*.
   2. Go to kaggle.com → your profile → **Settings → API → Create New Token**. This downloads `kaggle.json`.
   3. Open `kaggle.json` in Notepad. It looks like `{"username":"…","key":"…"}`.
   4. In Colab, open the 🔑 **Secrets** panel (left sidebar). Add `KAGGLE_USERNAME` = your username and `KAGGLE_KEY` = your key, and turn on *Notebook access* for both.
      - Alternative: upload `kaggle.json` to `MyDrive/dr-screening/`.
   5. Keep `APTOS_SOURCE = 'kaggle'` in notebook 01. The ~10 GB download takes about 3–5 minutes inside Colab.
   - If you prefer a Drive copy instead, set `APTOS_SOURCE` to its path. A zip loads quickly; an extracted folder works too, but the first copy to Colab is slow.
2. IDRiD (optional external test set). Download the **"B. Disease Grading"** part. Sources: Kaggle (search "IDRiD"), or IEEE Dataport/the official IDRiD site. Upload the zip to `MyDrive/dr-screening/data/`. Without it the IDRiD sections are skipped; everything else still works.
3. Go to colab.research.google.com and choose **File → Upload notebook**. Upload the 3 notebooks from `dr-screening/notebooks/`. Colab saves them in `MyDrive/Colab Notebooks/`.

## Phase 1: data preparation (`01_data_prep.ipynb`)

1. Open the notebook. Go to **Runtime → Change runtime type → CPU**. This step doesn't use the GPU, which saves your GPU quota.
2. Run the first cell. A pop-up asks for Drive access; allow it.
3. In the second code cell, set `APTOS_SOURCE` to your zip path. To get the path, open the 📁 panel on the left, go to `drive/MyDrive/…`, right-click the zip → *Copy path*. You can also leave it as `None` and let the notebook auto-search.
   - Same for `IDRID_SOURCE`, or leave it `None`.
4. **Runtime → Run all.** Check these outputs as it runs:
   - *Copy to local disk*: `aptos… -> /content/aptos in X min`.
   - *Labels cell*: one `… labeled rows` line per CSV, then `labeled images: 3662 | … missing images: 0` (a few missing are OK; they are skipped).
   - *IDRiD cell*: `IDRiD rows: 516 | missing images: 0`, or "not available" if you skipped it.
   - *Sample grid*: normal **colour** fundus photos, with each image's size in its title.
   - *Preprocessing figure*: the retina is round, greyish, with visible vessels.
   - *Resolution line*: `APTOS resolution (width): … median …`. If you see a WARNING about small images, stop and tell me.
   - *Duplicate cell*: `duplicate groups: N` and `CONFLICTING grades: M -> dropping K images`. Write these numbers in your report's dataset limitations.
   - *Split table*: about 70 / 10 / 10 / 10 %.
   - *Zip cell*: `dr_cache_384.zip (… images) saved to Drive`.
5. **Checkpoint 1:** on drive.google.com, check that `dr-screening/cache/` holds `dr_cache_384.zip`, `dr_cache_512.zip`, `splits.csv` and `manifest.json`, and that `figures/` holds the EDA PNGs. Run notebook 01 **once**. The only reason to run it again is adding IDRiD later; a built-in check makes sure the APTOS split stays identical.
   - If you ever completed a run with an **older** version of this notebook, delete `cache/splits.csv` on Drive first. Otherwise the re-run check will (correctly) stop the notebook.

## Phase 2: training (`02_train.ipynb`)

The notebook holds a **queue** of experiments and trains them all in one *Run all*. You don't edit anything.

1. Open the notebook. **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
2. Watch these outputs:
   - `SKIP <run>: already finished` for runs that are done.
   - `==== <run>: <model> @ 384px … ====` when a run starts, followed by one line per epoch: `ep  1 | loss … | val QWK raw … ema … | 1.0 min *BEST* saved`.
   - `DONE <run>: val QWK …` when a run finishes.
   - At the end, a table of **all** runs sorted by validation QWK, also saved as `runs/experiments_val.csv`.
3. **Keep the browser tab open.** Free Colab stops idle or background sessions.
4. **If Colab disconnects or you hit the GPU limit:** reconnect and **Run all** again. Finished runs are skipped, and the interrupted run prints `RESUMED at epoch N`.
5. **If the GPU runs out of memory:** nothing to do. The run retries automatically with half the batch size.
6. **Checkpoint 2:** `MyDrive/dr-screening/runs/` has one folder per experiment (`best_model.pth`, `run_summary.json`, `curves.png`, …).

**What's in the queue.** Every run uses the tuned recipe (LR 3e-4, weight decay 0.02, 10 epochs), so each differs from the main model in one thing only:

| RUN_NAME | Difference | ≈ time on T4 |
|---|---|---|
| `b3_384` | no class weights | 10 min |
| `resnet50_384` | ResNet-50 baseline (no class weights) | 10 min |
| `b4ns_cw_384` | bigger model: EfficientNet-B4 Noisy-Student | 25 min |
| `b3_cw_512` *(commented out)* | 512 px input | 25 min |

**Tuning log** (already done; it's also at the top of the notebook):

| Run | LR | WD | Epochs | Best val QWK | Outcome |
|---|---|---|---|---|---|
| `b3_cw_384` | 3e-4 | 1e-4 | 20 | 0.893 | overfitted late (fell to 0.68) |
| `b3_cw_384_v2` | 1e-4 | 0.02 | 15 | 0.860 | underfitted |
| `b3_cw_384_v3` | 3e-4 | 0.02 | 10 | 0.889 | stable: chosen recipe |

**To add an experiment later:** add one line to `QUEUE`, e.g. `dict(RUN_NAME='b3_cw_sampler', WEIGHTED_SAMPLER=True)`, and **Run all**. Only the new line trains.

**If something goes wrong**
- `No GPU` assertion → Runtime → Change runtime type → T4 GPU. If Colab says no GPU is available, you've hit the daily quota; try again later. Resuming is automatic.
- `<run> FAILED: …` → that run is skipped and the others continue. Send me the message.
- Drive full → in each **finished** run, delete `last.pth` (about 4× the model size). It is only needed to resume.

## Phase 3: evaluation, conformal, Grad-CAM, export (`03_evaluate_conformal_export.ipynb`)

1. Choose a T4 GPU, then **Run all**. Each section produces a part of the report:
   1. **Predictions from every run** in `runs/`. They are cached on Drive as `probs_views.npz`, so re-running is quick.
   2. **TTA and ensemble, chosen on validation.** TTA is kept if it helps. A greedy search then starts from the best single run and adds whichever run raises validation QWK most, stopping when the gain is under 0.002 (max 4 members). It prints `ENSEMBLE MEMBERS: [...]`, and the experiment table gets an `ENSEMBLE` row.
      - Override with `FORCE_MEMBERS = [...]`, or leave runs out with `EXCLUDE = [...]`.
   3. **Test metrics**: QWK, accuracy, per-grade recall, referable sensitivity/specificity/AUC, confusion matrix, ROC, ECE and reliability diagram.
   4. **Conformal**: q̂ from the calibration split, then LAC vs APS at α = 0.05 / 0.10. Coverage should be about ≥ 0.90 at α = 0.10.
   5. **α sweep**: referral rate vs accuracy on auto-handled cases. This is the headline figure.
   6. **IDRiD**: the same metrics on external data. Report the drop honestly.
   7. **Grad-CAM**: 8 examples. Look at them and check whether the heat sits on lesions.
   8. **Failure analysis**: errors caught by referral, and the remaining errors grouped by cause.
   9. **Export**: writes `MyDrive/dr-screening/export.zip`.
2. **Checkpoint 3:** download `export.zip` from Drive.

The test split is used only here. If you retrain because of the test numbers, the test results are no longer honest, so make all decisions on validation.

## Phase 4: Streamlit app

### Run locally (your demo backup)
1. Unzip `export.zip` into the `dr-screening/` folder, next to `app.py`. You should now have `models/` (one `.pth` + `.json` per ensemble member, `ensemble.json`, `conformal.json`), `results/` and `samples/`.
2. Open PowerShell in `dr-screening/` and run:
```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt
```
```powershell
streamlit run app.py
```
3. Check that:
   - each sample gives a sensible result, and the `uncertain_case` sample shows **Refer (uncertain)**;
   - the α slider changes the prediction set and the decision;
   - the Grad-CAM heatmap appears;
   - the *Model performance* page shows its tables and figures.

If timm complains when loading the weights, pin the timm version listed in `models/model_config.json` in `requirements.txt` (e.g. `timm==1.0.x`).

### Deploy on Streamlit Community Cloud (free)
1. Create a GitHub repo `dr-screening` and push the folder, including `models/`. Every model file is under GitHub's 100 MB limit (B3 ≈ 45 MB, B4 ≈ 70 MB).
2. Go to share.streamlit.io → **New app** → choose the repo, `main` branch and `app.py` → Deploy.

## Phase 5: report and slides
Everything you need is in `results/` (inside export.zip):
- **EDA**: `class_distribution.png`, `samples_per_grade.png`, `quality_examples.png`, `preprocessing_steps.png`
- **Experiments**: `experiments.csv`, `train_curves.png`
- **Quantitative results**: `summary_metrics.csv`, `conformal_table.csv`, `test_metrics.png`, `alpha_sweep.png`
- **Qualitative results**: `gradcam_examples.png`
- **Failure analysis**: `failure_analysis.json`

**Justification points (Path A):**
- **CNN with transfer learning.** DR lesions (microaneurysms, exudates, haemorrhages) are local visual patterns, and ImageNet features give a strong start with only about 2.5k training images.
- **Classification, not regression.** Conformal prediction needs a probability for every grade. Mention regression with thresholds as the alternative you considered.
- **Conformal prediction.** It gives a distribution-free guarantee that the true grade is in the set at least 1−α of the time. That uncertainty becomes a referral decision, which cuts specialist workload.

**Limitations to state:**
- training data comes from a single source;
- there are few grade 3–4 images;
- the coverage guarantee holds on average, and only for data like the calibration set;
- APTOS contains some duplicate images;
- the system is not clinically validated.

---

### Regenerating the notebooks
The notebooks embed `src/*.py` with `%%writefile`, so training, evaluation and the app all use byte-identical preprocessing. If you edit `src/`, run `python tools/build_notebooks.py` and re-upload the notebooks. If you edit `preprocess.py`, also re-run Phase 1 and retrain.
