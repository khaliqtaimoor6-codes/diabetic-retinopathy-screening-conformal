"""
Builds the three Google Colab notebooks in ../notebooks from the cell definitions below.
The src/*.py files are embedded with %%writefile so the notebooks and the app ALWAYS
use byte-identical preprocessing / model / conformal / Grad-CAM code.

Drive layout the notebooks create (PROJECT = MyDrive/dr-screening):
    data/                     <- you put the APTOS zip (and optionally IDRiD) here
    cache/dr_cache_384.zip    <- notebook 01: splits.csv + preprocessed 384px images + raw test photos
    cache/dr_cache_512.zip    <- notebook 01: preprocessed 512px images (optional experiment)
    figures/                  <- notebook 01: EDA figures
    runs/<RUN_NAME>/          <- notebook 02: last.pth (resume), best_model.pth, run_summary.json ...
    export/ + export.zip      <- notebook 03: everything the Streamlit app needs

Speed trick: Colab reads Drive files one by one over the network (very slow for 3,662
images). So we only ever copy ONE zip from Drive to the local disk /content and unzip it there.

Run:  python tools/build_notebooks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "notebooks"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.strip("\n")}


def writefile(name):
    body = (SRC / name).read_text(encoding="utf-8")
    return code(f"%%writefile /content/src/{name}\n{body}")


def notebook(cells, gpu):
    meta = {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
    }
    if gpu:
        meta["accelerator"] = "GPU"
        meta["colab"]["gpuType"] = "T4"
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}


# ---- shared cells ---------------------------------------------------------------------
MOUNT = code("""
# 1) Mount Google Drive (a pop-up asks for permission)
from google.colab import drive
drive.mount('/content/drive')

import os
from pathlib import Path
PROJECT = Path('/content/drive/MyDrive/dr-screening')     # <- change only if you want another Drive folder
for d in ['data', 'cache', 'figures', 'runs', 'export']:
    (PROJECT / d).mkdir(parents=True, exist_ok=True)
os.makedirs('/content/src', exist_ok=True)
open('/content/src/__init__.py', 'w').close()
print('Project folder on Drive:', PROJECT)
""")

GET_LOCAL_DATA = '''
import shutil, subprocess, time
DATA = Path('/content/data')          # LOCAL disk: fast. Never train from /content/drive directly.

def get_local_data(sizes=(384,)):
    """Copy dr_cache_<size>.zip from Drive to local disk and unzip (~1-2 min, once per session)."""
    DATA.mkdir(exist_ok=True)
    for s in sorted(set([384, *sizes])):          # the 384 zip also holds splits.csv and raw_test/
        if (DATA / f'cache_{s}').exists():
            continue
        src = PROJECT / 'cache' / f'dr_cache_{s}.zip'
        assert src.exists(), f'{src} not found - run notebook 01 first'
        t = time.time()
        shutil.copy(src, f'/content/dr_cache_{s}.zip')
        subprocess.run(['unzip', '-q', '-o', f'/content/dr_cache_{s}.zip', '-d', str(DATA)], check=True)
        os.remove(f'/content/dr_cache_{s}.zip')
        print(f'cache_{s} ready on local disk in {time.time()-t:.0f}s')
'''

# =====================================================================================
# 01 - DATA PREP
# =====================================================================================
nb1 = [
md("""
# 01 · Data preparation, EDA and preprocessing cache (Colab)
**Project:** Diabetic Retinopathy screening with conformal referral (APTOS 2019 + IDRiD)

Run this notebook **once** (again only if you add IDRiD later). It:
1. copies APTOS from Drive to Colab's local disk (parallel copy – Drive is slow per file),
2. merges all labeled CSVs and validates them (ids, grades 0–4, missing/unreadable images),
3. makes the EDA figures for the report,
4. preprocesses every image once (crop → square → resize → fill background → Ben Graham → mask) at 384 and 512 px,
5. finds duplicate photos (image-correlation fingerprint) so copies never end up in both train and test,
6. makes a duplicate-aware stratified split 70 / 10 / 10 / 10 → train / val / **cal** / **test** (seed 42),
7. saves everything to Drive as **one zip per size** + `splits.csv` + `manifest.json` (checkpoint 1).
   Notebooks 02 and 03 only unzip this cache → epochs are fast and nothing is lost when Colab disconnects.

**Runtime:** *Runtime → Change runtime type → CPU* is enough (saves your GPU quota).
"""),
MOUNT,
md("""
## Where does the data come from?
**Recommended: `APTOS_SOURCE = 'kaggle'`** – Colab downloads the competition zip straight from Kaggle (~10 GB in 3–5 min),
nothing has to be uploaded from your laptop. Needs your Kaggle API token, either
* Colab **🔑 Secrets** (left sidebar): add `KAGGLE_USERNAME` and `KAGGLE_KEY` (values from kaggle.json), toggle *Notebook access* on, **or**
* the file `kaggle.json` placed at `MyDrive/dr-screening/kaggle.json`.

You must also have clicked *"I understand and accept"* on the competition's Rules/Data page once.

Alternatively set a Drive path (a **.zip file** or an **extracted folder**), or `None` to auto-search your Drive for *aptos*.
IDRiD is optional (external test set). If you don't have it, leave `IDRID_SOURCE = None` and it will be skipped.
"""),
code("""
APTOS_SOURCE = None       # None = auto-search Drive for 'aptos' (finds 'APTOS 19') | a Drive path | 'kaggle'
IDRID_SOURCE = None       # e.g. '/content/drive/MyDrive/B. Disease Grading.zip'   (optional)

if APTOS_SOURCE == 'kaggle':
    import subprocess
    try:                                          # 1) Colab Secrets
        from google.colab import userdata
        os.environ['KAGGLE_USERNAME'] = userdata.get('KAGGLE_USERNAME')
        os.environ['KAGGLE_KEY'] = userdata.get('KAGGLE_KEY')
    except Exception:                             # 2) kaggle.json on Drive
        tok = PROJECT / 'kaggle.json'
        assert tok.exists(), 'No Kaggle token: add Colab Secrets KAGGLE_USERNAME/KAGGLE_KEY or put kaggle.json in MyDrive/dr-screening/'
        os.makedirs('/root/.kaggle', exist_ok=True)
        import shutil; shutil.copy(tok, '/root/.kaggle/kaggle.json')
        os.chmod('/root/.kaggle/kaggle.json', 0o600)
    if not Path('/content/aptos2019-blindness-detection.zip').exists():
        subprocess.run(['pip', '-q', 'install', '-U', 'kaggle'], check=True)
        r = subprocess.run(['kaggle', 'competitions', 'download', '-c', 'aptos2019-blindness-detection', '-p', '/content'],
                           capture_output=True, text=True)
        print(r.stdout[-500:], r.stderr[-1000:])
        assert r.returncode == 0, 'Download failed: 403 = accept the competition rules on kaggle.com; 401 = wrong token'
    APTOS_SOURCE = '/content/aptos2019-blindness-detection.zip'   # local file -> unzipped below

def guess(keyword):
    root, hits = Path('/content/drive/MyDrive'), []
    for pattern in ['*', '*/*', '*/*/*']:
        for p in root.glob(pattern):
            generated = any(str(p).startswith(str(PROJECT / d)) for d in ['cache', 'runs', 'export', 'figures'])
            if keyword in p.name.lower() and (p.suffix.lower() == '.zip' or p.is_dir()) and not generated:
                hits.append(p)
    return hits

if APTOS_SOURCE is None:
    hits = guess('aptos'); print('APTOS candidates:', hits)
    assert hits, 'Could not find APTOS on Drive - set APTOS_SOURCE by hand'
    APTOS_SOURCE = hits[0]
if IDRID_SOURCE is None:
    hits = guess('idrid') + guess('disease grading'); print('IDRiD candidates:', hits)
    IDRID_SOURCE = hits[0] if hits else None
APTOS_SOURCE = Path(APTOS_SOURCE); IDRID_SOURCE = Path(IDRID_SOURCE) if IDRID_SOURCE else None
print('Using APTOS:', APTOS_SOURCE, '\\nUsing IDRiD:', IDRID_SOURCE)
"""),
code("""
# Copy to local disk and unzip. A zip copies in ~1-3 min; an extracted folder takes much longer (one file at a time).
import shutil, subprocess, time

def to_local(src, dst, exclude=()):
    dst = Path(dst)
    if dst.exists() and any(dst.iterdir()):
        print(dst, 'already on local disk'); return dst
    dst.mkdir(parents=True, exist_ok=True); t = time.time()
    if src.is_file() and src.suffix.lower() == '.zip':
        on_drive = str(src).startswith('/content/drive')
        zp = '/content/tmp.zip' if on_drive else str(src)      # Drive zip: copy first (one big fast read)
        if on_drive: shutil.copy(src, zp)
        cmd = ['unzip', '-q', '-o', zp, '-d', str(dst)]
        if exclude: cmd += ['-x', *exclude]
        subprocess.run(cmd, check=True); os.remove(zp)
        for inner in list(dst.rglob('*.zip')):          # zips inside the zip (e.g. train_images.zip)
            if not any(e.strip('*') in str(inner) for e in exclude):
                subprocess.run(['unzip', '-q', '-o', str(inner), '-d', str(inner.parent)], check=True); inner.unlink()
    else:
        # Folder on Drive: copy with 32 parallel threads (Drive is slow per file, not per byte),
        # skipping excluded folders (APTOS test_images have no labels, we don't need them).
        from concurrent.futures import ThreadPoolExecutor
        from tqdm.auto import tqdm
        pairs = []
        for r, dirs, files in os.walk(src):
            dirs[:] = [d for d in dirs if not any(e.strip('*') in d for e in exclude)]
            for f in files:
                rel = Path(r).relative_to(src) / f
                pairs.append((Path(r) / f, dst / rel))
        def cp1(p):
            p[1].parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy(p[0], p[1]); return None
            except Exception as e:
                return f'{p[0]}: {e}'
        with ThreadPoolExecutor(32) as ex:
            errs = [e for e in tqdm(ex.map(cp1, pairs), total=len(pairs), desc='copying from Drive') if e]
        print(f'{len(pairs) - len(errs)} files copied, {len(errs)} failed', *errs[:5], sep='\\n')
    print(f'{src.name} -> {dst} in {(time.time()-t)/60:.1f} min')
    return dst

# The official competition zip has an UNLABELED test_images folder -> skip it. A Drive folder (e.g. 'APTOS 19'
# with train_1/valid/test.csv) has LABELED test images -> copy everything.
is_competition_zip = 'blindness-detection' in str(APTOS_SOURCE)
LOCAL_APTOS = to_local(APTOS_SOURCE, '/content/aptos', exclude=('*test_images*',) if is_competition_zip else ())
LOCAL_IDRID = to_local(IDRID_SOURCE, '/content/idrid') if IDRID_SOURCE else None
!du -sh /content/aptos
"""),
writefile("preprocess.py"),
code("""
import sys, json, random
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

sys.path.insert(0, '/content')
from src.preprocess import (preprocess_image, read_rgb, quality_stats, crop_black_border, pad_to_square,
                            retina_mask, fill_outside, ben_graham, apply_mask)

SEED = 42
random.seed(SEED); np.random.seed(SEED)
WORK = Path('/content/work'); WORK.mkdir(exist_ok=True)       # local build folder, zipped to Drive at the end
FIG = PROJECT / 'figures'
SIZES = [384, 512]          # 384 = main size; 512 only for the optional experiment
GRADES = ['0 No DR', '1 Mild', '2 Moderate', '3 Severe', '4 Proliferative']
print('CPUs:', os.cpu_count())
"""),
md("## 1. Read the labels and find the image files"),
code("""
# Works for both layouts:
#  - original competition: train.csv (+ unlabeled test.csv without 'diagnosis', ignored)
#  - re-split upload:      train_1.csv + valid.csv + test.csv, all labeled, images in train/val/test_images
# We merge EVERY labeled csv and make our own split below (we need a calibration split anyway).
ID_COLS, LABEL_COLS = ['id_code', 'image', 'image_id'], ['diagnosis', 'level', 'label']
frames = []
for p in sorted(LOCAL_APTOS.rglob('*.csv')):
    d = pd.read_csv(p)
    idc = next((c for c in ID_COLS if c in d.columns), None)
    lab = next((c for c in LABEL_COLS if c in d.columns), None)
    if idc and lab:
        print(f'{p.name}: {len(d)} labeled rows')
        frames.append(pd.DataFrame({'image_id': d[idc].astype(str).str.replace(r'\\.(png|jpe?g)$', '', regex=True),
                                    'label': d[lab].astype(int)}))
    else:
        print(f'{p.name}: skipped (no id/label columns: {list(d.columns)[:5]})')
assert frames, 'No labeled CSV found in the APTOS folder'
aptos = pd.concat(frames, ignore_index=True)
conflict_ids = aptos.groupby('image_id')['label'].nunique().loc[lambda s: s > 1].index
assert len(conflict_ids) == 0, f'Same image id with different labels in the CSVs: {list(conflict_ids)[:5]}'
# sort -> the seeded split is identical on every re-run, whatever order the files were listed in
aptos = aptos.drop_duplicates('image_id').sort_values('image_id').reset_index(drop=True)
assert set(aptos.label.unique()) <= set(range(5)), 'labels must be grades 0-4'

img_index = {p.stem: str(p) for ext in ('*.png', '*.jpg', '*.jpeg') for p in LOCAL_APTOS.rglob(ext)}
aptos['raw_path'] = aptos['image_id'].map(img_index)
n_missing = int(aptos['raw_path'].isna().sum())
print(f'labeled images: {len(aptos)} | found on disk: {len(aptos) - n_missing} | missing images: {n_missing}')
if n_missing:
    print('  e.g.', aptos.loc[aptos.raw_path.isna(), 'image_id'].head().tolist(), '-> probably failed to upload to Drive')
assert n_missing < 0.02 * len(aptos), 'Too many images missing - check the Drive upload finished'
aptos = aptos.dropna(subset=['raw_path']).reset_index(drop=True)
aptos['dataset'] = 'aptos'
aptos.head()
"""),
code("""
# ---- IDRiD (external test set, optional) ----
def split_of(path):
    return 'test' if 'test' in str(path).lower() else 'train'

def find_idrid(root):
    csvs = []
    for r, dirs, files in os.walk(root):
        for f in files:
            if f.lower().endswith('.csv'):
                try:
                    cols = [c.strip().lower() for c in pd.read_csv(os.path.join(r, f), nrows=1).columns]
                except Exception:
                    continue
                if 'retinopathy grade' in cols:
                    csvs.append(Path(r) / f)
    if not csvs:
        return None
    img_index = {}       # train and test both use IDRiD_001... -> key by (train/test, name)
    for r, dirs, files in os.walk(root):
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() in ('.jpg', '.jpeg', '.png') and stem.upper().startswith('IDRID_') and len(stem) == 9:
                img_index.setdefault((split_of(r), stem), os.path.join(r, f))
    frames = []
    for c in sorted(csvs):
        d = pd.read_csv(c); d.columns = [x.strip() for x in d.columns]
        d = d.dropna(subset=['Image name']); sp = split_of(c.name)
        frames.append(pd.DataFrame({'image_id': sp + '_' + d['Image name'].str.strip(),
                                    'label': d['Retinopathy grade'].astype(int),
                                    'raw_path': [img_index.get((sp, n.strip())) for n in d['Image name']]}))
    d = pd.concat(frames, ignore_index=True)
    print('IDRiD rows:', len(d), '| missing images:', d['raw_path'].isna().sum())
    d = d.dropna(subset=['raw_path']).sort_values('image_id').reset_index(drop=True)
    d['dataset'] = 'idrid'
    return d

idrid = find_idrid(LOCAL_IDRID) if LOCAL_IDRID else None
if idrid is None:
    print('IDRiD not available - the external test will be skipped (you can add it later and re-run this notebook).')
else:
    # IDRiD already uses the same international 0-4 scale (ICDR) as APTOS -> no remapping needed.
    print(idrid['label'].value_counts().sort_index())
meta = pd.concat([aptos, idrid] if idrid is not None else [aptos], ignore_index=True)
"""),
md("""
## 2. EDA – class balance and sample images
**Look at the sample grid:** the images must be normal *colour* fundus photos. If they already look grey/high-contrast,
your copy of the dataset was preprocessed by someone else – tell me before continuing (we would skip Ben Graham).
"""),
code("""
fig, axes = plt.subplots(1, 2 if idrid is not None else 1, figsize=(12, 4), squeeze=False)
vc = aptos['label'].value_counts().sort_index()
axes[0, 0].bar(GRADES, vc.values, color='#4C72B0')
for i, v in enumerate(vc.values):
    axes[0, 0].text(i, v, f'{v}\\n({v/len(aptos):.0%})', ha='center', va='bottom', fontsize=9)
axes[0, 0].set_title(f'APTOS 2019 - images per grade (n={len(aptos)})'); axes[0, 0].tick_params(axis='x', rotation=20)
if idrid is not None:
    vc2 = idrid['label'].value_counts().reindex(range(5), fill_value=0)
    axes[0, 1].bar(GRADES, vc2.values, color='#DD8452')
    axes[0, 1].set_title(f'IDRiD - images per grade (n={len(idrid)})'); axes[0, 1].tick_params(axis='x', rotation=20)
plt.tight_layout(); plt.savefig(FIG / 'class_distribution.png', dpi=150); plt.show()

fig, axes = plt.subplots(5, 4, figsize=(12, 15))
for g in range(5):
    for j, (_, r) in enumerate(aptos[aptos.label == g].sample(4, random_state=SEED).iterrows()):
        img = read_rgb(r.raw_path)
        axes[g, j].imshow(cv2.resize(img, (300, int(300 * img.shape[0] / img.shape[1]))))
        axes[g, j].set_title(f'{GRADES[g]}  ({img.shape[1]}x{img.shape[0]})', fontsize=9); axes[g, j].axis('off')
plt.tight_layout(); plt.savefig(FIG / 'samples_per_grade.png', dpi=120); plt.show()
"""),
code("""
# The preprocessing pipeline, step by step (figure for the report)
r = aptos[aptos.label == 2].sample(1, random_state=1).iloc[0]
raw = read_rgb(r.raw_path)
c = crop_black_border(raw); s = cv2.resize(pad_to_square(c), (384, 384), interpolation=cv2.INTER_AREA)
mask = retina_mask(s); f = fill_outside(s, mask); b = ben_graham(f, 10.0); m = apply_mask(b, mask)
steps = [('raw', raw), ('crop black border', c), ('pad + resize 384', s), ('fill background (mean colour)', f),
         ('Ben Graham', b), ('mask outside retina (final)', m)]
fig, axes = plt.subplots(1, 6, figsize=(24, 4.5))
for ax, (t, im) in zip(axes, steps):
    ax.imshow(im); ax.set_title(t); ax.axis('off')
plt.tight_layout(); plt.savefig(FIG / 'preprocessing_steps.png', dpi=130); plt.show()
assert np.array_equal(m, preprocess_image(raw, 384))   # the function == the steps shown
"""),
md("""
## 3. One pass over every raw photo (≈15–30 min with Colab's 2 CPUs)
For each image: preprocess at every size → PNG cache, quality numbers (brightness, sharpness), original resolution,
a small raw JPEG (for Grad-CAM display / app samples) and a 32x32 fingerprint (for duplicate detection in step 4).
"""),
code("""
for s in SIZES:
    for ds in meta['dataset'].unique():
        (WORK / f'cache_{s}' / ds).mkdir(parents=True, exist_ok=True)
for ds in meta['dataset'].unique():
    (WORK / 'raw_small' / ds).mkdir(parents=True, exist_ok=True)

def fingerprint(prep):
    # 32x32 grey thumbnail of the Ben-Graham image, zero-mean / unit-norm. The dot product of two fingerprints is
    # their correlation: re-saved / re-sized copies of one photo score ~0.99+, different eyes < ~0.7.
    g = cv2.cvtColor(cv2.resize(prep, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    g = g.astype(np.float32).ravel(); g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-8)

def process(args):
    raw_path, ds, image_id = args
    try:
        img = read_rgb(raw_path)
    except Exception as e:
        return {'error': f'{raw_path}: {e}'}
    out = {'error': None, 'height': img.shape[0], 'width': img.shape[1], **quality_stats(img)}
    for s in SIZES:
        prep = preprocess_image(img, s)
        if s == SIZES[0]:
            out['fp'] = fingerprint(prep)
        cv2.imwrite(str(WORK / f'cache_{s}' / ds / f'{image_id}.png'), cv2.cvtColor(prep, cv2.COLOR_RGB2BGR))
    sc = 1024 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else img
    cv2.imwrite(str(WORK / 'raw_small' / ds / f'{image_id}.jpg'), cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out

jobs = list(zip(meta['raw_path'], meta['dataset'], meta['image_id']))
t0 = time.time()
with Pool(os.cpu_count()) as pool:
    res = list(tqdm(pool.imap(process, jobs, chunksize=8), total=len(jobs), desc='preprocessing'))
print(f'done in {(time.time()-t0)/60:.1f} min')

errors = [r['error'] for r in res if r['error']]
print(f'unreadable images: {len(errors)}', *errors[:5], sep='\\n')
ok = [r['error'] is None for r in res]
meta = meta[ok].reset_index(drop=True)
res = [r for r in res if r['error'] is None]
for k in ['height', 'width', 'brightness', 'sharpness']:
    meta[k] = [r[k] for r in res]
FP = np.stack([r['fp'] for r in res])           # (n, 1024) fingerprints, row-aligned with meta

a = meta[meta.dataset == 'aptos']
print('APTOS resolution (width): min', a.width.min(), '| median', int(a.width.median()), '| max', a.width.max())
if a.width.median() < 600:
    print('WARNING: images are small - upscaling to 384 adds no detail. Tell me the median size above; '
          'we may lower SIZES to the native size.')
"""),
md("""
## 4. Duplicate check (prevents train/test leakage)
APTOS is known to contain the same eye photographed/uploaded more than once – sometimes with **different grades**.
If one copy lands in train and the other in test, the test score is inflated. We group near-identical photos
(correlation of their 32×32 Ben-Graham thumbnails ≥ 0.95; copies score ~0.99+, different eyes < ~0.7), keep every group inside ONE split, and drop groups whose
grades disagree (their true label is unknown). Report these numbers in the *Dataset limitations* section.
"""),
code("""
DUP_MIN_CORR = 0.95        # tested: copies of one photo ~0.995+, different eyes < ~0.7
apt_idx = np.where(meta.dataset == 'aptos')[0]
F = FP[apt_idx]
C = F @ F.T                                            # (n, n) correlation between all APTOS images

def make_groups(min_corr):
    parent = list(range(len(F)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, j in zip(*np.nonzero(np.triu(C >= min_corr, k=1))):
        parent[find(j)] = find(i)
    return np.array([find(i) for i in range(len(F))])

off = C[np.triu_indices(len(F), k=1)]
print('pairwise correlation: median %.3f | 99.9th pct %.3f | max %.3f' % (np.median(off), np.percentile(off, 99.9), off.max()))
groups_arr = make_groups(DUP_MIN_CORR)
involved = (pd.Series(groups_arr).map(pd.Series(groups_arr).value_counts()) > 1).mean()
if involved > 0.10:      # real APTOS has a few % duplicates; far more means the threshold is too loose
    print(f'WARNING: {involved:.0%} of images flagged as duplicates - implausible. Tightening to 0.99.')
    DUP_MIN_CORR = 0.99; groups_arr = make_groups(DUP_MIN_CORR)
meta['group'] = -1
meta.loc[apt_idx, 'group'] = groups_arr
plt.figure(figsize=(6, 3)); plt.hist(off, bins=100, log=True); plt.axvline(DUP_MIN_CORR, c='r', ls='--')
plt.title('pairwise image correlation (log count) – right of red line = duplicate'); plt.tight_layout()
plt.savefig(FIG / 'duplicate_correlation_hist.png', dpi=120); plt.show()

a = meta[meta.dataset == 'aptos']
gsize = a.groupby('group')['image_id'].transform('size')
glabels = a.groupby('group')['label'].transform('nunique')
n_dup_groups = int((a.groupby('group').size() > 1).sum())
conflict = a[glabels > 1]
print(f'duplicate groups: {n_dup_groups} ({int((gsize > 1).sum())} images involved)')
print(f'groups with CONFLICTING grades: {conflict.group.nunique()} -> dropping {len(conflict)} images')

# show a few conflicting duplicates for the report
ex = conflict.groupby('group').head(2).head(8)
if len(ex):
    fig, axes = plt.subplots(1, len(ex), figsize=(2.6 * len(ex), 3))
    for ax, (_, r) in zip(np.atleast_1d(axes), ex.iterrows()):
        ax.imshow(cv2.cvtColor(cv2.imread(str(WORK / 'raw_small' / 'aptos' / f'{r.image_id}.jpg')), cv2.COLOR_BGR2RGB))
        ax.set_title(f'group {r.group}\\ngrade {r.label}', fontsize=8); ax.axis('off')
    plt.tight_layout(); plt.savefig(FIG / 'duplicate_conflicts.png', dpi=120); plt.show()

for _, r in conflict.iterrows():                 # remove their cached files so the zip matches splits.csv
    for s in SIZES:
        (WORK / f'cache_{s}' / 'aptos' / f'{r.image_id}.png').unlink(missing_ok=True)
meta = meta.drop(index=conflict.index).reset_index(drop=True)
dup_report = {'duplicate_groups': n_dup_groups, 'images_in_duplicate_groups': int((gsize > 1).sum()),
              'conflicting_groups': int(conflict.group.nunique()), 'images_dropped_conflicting': int(len(conflict))}
"""),
md("""
## 5. Group-aware stratified split 70 / 10 / 10 / 10
Calibration and test images are **never** used for training or tuning – otherwise the conformal guarantee breaks.
The split is made on duplicate *groups* (one row per group, stratified by grade), so copies never cross splits.
"""),
code("""
a = meta[meta.dataset == 'aptos']
groups = a.groupby('group').agg(label=('label', 'first')).reset_index().sort_values('group')
g_train, g_rest = train_test_split(groups, test_size=0.30, stratify=groups['label'], random_state=SEED)
g_val, g_rest = train_test_split(g_rest, test_size=2/3, stratify=g_rest['label'], random_state=SEED)
g_cal, g_test = train_test_split(g_rest, test_size=0.5, stratify=g_rest['label'], random_state=SEED)
group_split = {g: name for df_, name in [(g_train, 'train'), (g_val, 'val'), (g_cal, 'cal'), (g_test, 'test')]
               for g in df_['group']}
meta['split'] = np.where(meta.dataset == 'aptos', meta['group'].map(group_split), 'idrid')

# sanity checks
a = meta[meta.dataset == 'aptos']
assert a.groupby('group')['split'].nunique().max() == 1, 'a duplicate group crosses splits'
assert a['split'].notna().all()
print(pd.crosstab(meta['split'], meta['label'], margins=True))
print((a['split'].value_counts(normalize=True) * 100).round(1))

# RE-RUN SAFETY: if a split already exists on Drive, the APTOS assignment must be identical,
# otherwise models trained on the old split would be evaluated on images they were trained on.
old_path = PROJECT / 'cache' / 'splits.csv'
if old_path.exists():
    old = pd.read_csv(old_path)
    old = old[old.dataset == 'aptos'].set_index('image_id')['split']
    new = a.set_index('image_id')['split']
    same = old.reindex(new.index).eq(new).all() and len(old) == len(new)
    assert same, ('The APTOS split differs from the one on Drive (cache/splits.csv). Trained models would leak. '
                  'Only continue if you will retrain everything: delete cache/splits.csv and re-run.')
    print('Re-run check passed: APTOS split identical to the existing one on Drive.')
"""),
md("## 6. Save the cache to Drive as single zips  →  CHECKPOINT 1"),
code("""
# raw test photos (for Grad-CAM display + app demo samples in notebook 03)
(WORK / 'raw_test').mkdir(exist_ok=True)
for iid in meta.loc[meta.split == 'test', 'image_id']:
    shutil.copy(WORK / 'raw_small' / 'aptos' / f'{iid}.jpg', WORK / 'raw_test' / f'{iid}.jpg')

for s in SIZES:
    meta[f'path_{s}'] = f'cache_{s}/' + meta['dataset'] + '/' + meta['image_id'] + '.png'
meta['raw_small'] = np.where(meta['split'] == 'test', 'raw_test/' + meta['image_id'] + '.jpg', '')
cols = ['dataset', 'image_id', 'label', 'split', 'group', 'raw_path', 'height', 'width', 'brightness', 'sharpness',
        'raw_small'] + [f'path_{s}' for s in SIZES]
meta[cols].to_csv(WORK / 'splits.csv', index=False)

# integrity: every row has its cached PNGs
for s in SIZES:
    missing = [p for p in meta[f'path_{s}'] if not (WORK / p).exists()]
    assert not missing, f'{len(missing)} cached {s}px files missing, e.g. {missing[:3]}'

manifest = {
    'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'seed': SEED, 'sizes': SIZES,
    'aptos_source': str(APTOS_SOURCE), 'idrid_source': str(IDRID_SOURCE) if IDRID_SOURCE else None,
    'counts': meta.groupby(['dataset', 'split']).size().rename('n').reset_index().to_dict('records'),
    'label_counts': {sp: meta[meta.split == sp].label.value_counts().sort_index().to_dict() for sp in meta.split.unique()},
    'unreadable_images': errors, 'duplicates': dup_report,
    'versions': {'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__,
                 'opencv': cv2.__version__},
}
json.dump(manifest, open(WORK / 'manifest.json', 'w'), indent=2, default=str)

for s in SIZES:
    extra = 'raw_test splits.csv manifest.json' if s == 384 else ''
    t = time.time()
    !cd /content/work && rm -f /content/dr_cache_{s}.zip && zip -0 -qr /content/dr_cache_{s}.zip cache_{s} {extra}
    n_in_zip = int(subprocess.run(f'unzip -Z1 /content/dr_cache_{s}.zip | grep -c "cache_{s}/.*png$"', shell=True,
                                  capture_output=True, text=True).stdout.strip())
    assert n_in_zip == len(meta), f'zip has {n_in_zip} images, expected {len(meta)}'
    shutil.copy(f'/content/dr_cache_{s}.zip', PROJECT / 'cache' / f'dr_cache_{s}.zip')
    print(f'dr_cache_{s}.zip ({n_in_zip} images) saved to Drive in {time.time()-t:.0f}s')
for f in ['splits.csv', 'manifest.json']:          # readable copies next to the zips
    shutil.copy(WORK / f, PROJECT / 'cache' / f)
!ls -lh "{PROJECT}/cache"
"""),
md("## 7. EDA – image quality (bad photos the model will have to cope with)"),
code("""
a = meta[meta.dataset == 'aptos']
picks = [('darkest', a.nsmallest(4, 'brightness')), ('blurriest', a.nsmallest(4, 'sharpness')),
         ('brightest / over-exposed', a.nlargest(4, 'brightness'))]
fig, axes = plt.subplots(3, 4, figsize=(14, 11))
for i, (title, d) in enumerate(picks):
    for j, (_, r) in enumerate(d.iterrows()):
        img = cv2.cvtColor(cv2.imread(str(WORK / 'raw_small' / 'aptos' / f'{r.image_id}.jpg')), cv2.COLOR_BGR2RGB)
        axes[i, j].imshow(img); axes[i, j].set_title(f'{title}\\ngrade {r.label}', fontsize=9); axes[i, j].axis('off')
plt.tight_layout(); plt.savefig(FIG / 'quality_examples.png', dpi=120); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(17, 3.5))
ax[0].hist(a.brightness, bins=50); ax[0].set_title('brightness (mean grey inside retina)')
ax[1].hist(np.log10(a.sharpness + 1), bins=50); ax[1].set_title('log10 sharpness (Laplacian variance)')
ax[2].hist(a.width, bins=50); ax[2].set_title('original image width (px)')
plt.tight_layout(); plt.savefig(FIG / 'quality_hist.png', dpi=120); plt.show()

fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
for g in range(5):
    r = a[a.label == g].iloc[0]
    axes[g].imshow(cv2.cvtColor(cv2.imread(str(WORK / r.path_384)), cv2.COLOR_BGR2RGB))
    axes[g].set_title(GRADES[g]); axes[g].axis('off')
plt.tight_layout(); plt.savefig(FIG / 'preprocessed_per_grade.png', dpi=120); plt.show()
print(json.dumps(manifest['duplicates'], indent=2))
"""),
code("""
drive.flush_and_unmount()      # force Drive to finish uploading before you close the tab
print('All saved. You can close this notebook.')
"""),
md("""
### ✅ Checkpoint 1
On drive.google.com, `MyDrive/dr-screening/cache/` must hold `dr_cache_384.zip`, `dr_cache_512.zip`, `splits.csv`
and `manifest.json`; `figures/` holds the EDA PNGs.
You run this notebook **once**. The only reason to run it again is adding IDRiD later – the re-run check above
guarantees the APTOS split stays identical, so trained models remain valid.
"""),
]

# =====================================================================================
# 02 - TRAIN
# =====================================================================================
nb2 = [
md("""
# 02 · Fine-tune the CNNs – all experiments in one go (Colab)
**Runtime:** *Runtime → Change runtime type → T4 GPU*, then **Runtime → Run all**. Nothing to edit.

The notebook trains every experiment in `QUEUE` one after another (~50 min total) and saves each to
`MyDrive/dr-screening/runs/<RUN_NAME>/`:
* a run that already has `run_summary.json` is **skipped** (finished runs are never redone),
* a run that was cut off **resumes** from its last finished epoch (`last.pth`),
* if a model doesn't fit in GPU memory, the batch size is halved automatically and the run retried.

**If Colab disconnects:** reconnect and *Run all* again – it continues where it stopped. Keep the tab open.

### Tuning log (B3, 384 px, class weights) – rows for the report's experiment table
| Run | LR | WD | Epochs | Best val QWK | What happened |
|---|---|---|---|---|---|
| `b3_cw_384` | 3e-4 | 1e-4 | 20 | 0.893 (ep 9) | learned fast, then overfitted while LR was still high (→ 0.68) |
| `b3_cw_384_v2` | 1e-4 | 0.02 | 15 | 0.860 (ep 13) | no collapse but too slow – underfits |
| `b3_cw_384_v3` | 3e-4 | 0.02 | 10 | 0.889 (ep 6) | **chosen recipe**: stable 0.86–0.89 from epoch 3 on |

Run 0's 0.893 is a single spike (±0.02 is noise on 359 val images); v3 is as good and reliable.
Every experiment in the queue uses the v3 recipe, so they differ in **one** thing each.
"""),
MOUNT,
code(GET_LOCAL_DATA),
code("""
# ---- the chosen recipe (b3_cw_384_v3) ----
BASE = dict(
    MODEL_NAME      = 'efficientnet_b3.ra2_in1k',
    IMG_SIZE        = 384,
    BATCH_SIZE      = 16,       # halved automatically on CUDA out-of-memory
    EPOCHS          = 10,       # cosine over 10 epochs: LR is already low around epoch 8-9
    LR              = 3e-4,     # 1e-4 (v2) learned too slowly
    WEIGHT_DECAY    = 0.02,     # 1e-4 (run 0) gave almost no regularisation for AdamW
    WARMUP_EPOCHS   = 1,
    CLASS_WEIGHTS   = True,     # inverse-frequency weights in the loss
    CW_POWER        = 0.5,      # 1.0 = full inverse frequency, 0.5 = softened (more stable)
    LABEL_SMOOTHING = 0.05,
    WEIGHTED_SAMPLER= False,
    USE_EMA         = True,     # exponential moving average of weights
    EMA_DECAY       = 0.998,
    DROP_RATE       = 0.3,
    PATIENCE        = 6,        # early stopping on validation QWK
    NUM_WORKERS     = os.cpu_count(),
    SEED            = 42,
)

# ---- experiments: each changes ONE thing vs the recipe ----
QUEUE = [
    dict(RUN_NAME='b3_384',       CLASS_WEIGHTS=False),                                  # do class weights help?
    dict(RUN_NAME='resnet50_384', MODEL_NAME='resnet50.a1_in1k', CLASS_WEIGHTS=False),   # classic baseline CNN
    dict(RUN_NAME='b4ns_cw_384',  MODEL_NAME='tf_efficientnet_b4.ns_jft_in1k'),          # bigger model (best-score attempt)
    # dict(RUN_NAME='b3_cw_512', IMG_SIZE=512),                                          # optional: higher resolution (~25 min)
]
RUNS = [{**BASE, **q} for q in QUEUE]
get_local_data(tuple(sorted({r['IMG_SIZE'] for r in RUNS})))
"""),
writefile("preprocess.py"),
writefile("model.py"),
code("""
!pip -q install timm
import sys, json, math, copy, random, warnings, gc
# harmless: with AMP the very first optimizer step can be skipped (inf grads while the loss scale calibrates)
warnings.filterwarnings('ignore', message='Detected call of')    # (message is a regex: keep it plain text)
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import cohen_kappa_score, confusion_matrix, recall_score
import timm
from tqdm.auto import tqdm

sys.path.insert(0, '/content')
from src.preprocess import normalize
from src.model import build_model

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
assert DEVICE == 'cuda', 'No GPU: Runtime -> Change runtime type -> T4 GPU'
print(torch.cuda.get_device_name(0), '| torch', torch.__version__, '| timm', timm.__version__)

meta = pd.read_csv(DATA / 'splits.csv')
meta = meta[meta.dataset == 'aptos']
train_df = meta[meta.split == 'train'].reset_index(drop=True)
val_df = meta[meta.split == 'val'].reset_index(drop=True)
print('train', len(train_df), '| val', len(val_df), '|', train_df.label.value_counts().sort_index().to_dict())
"""),
md("## Building blocks: augmentation, dataset, EMA, evaluation, safe checkpointing"),
code("""
def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True

def augment(img):          # training only: flips, ±180° rotation, slight zoom, brightness/contrast
    if random.random() < 0.5: img = img[:, ::-1]
    if random.random() < 0.5: img = img[::-1, :]
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-180, 180), random.uniform(0.95, 1.10))
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
    c, b = random.uniform(0.9, 1.1), random.uniform(-10, 10)       # contrast / brightness around grey 128
    return np.clip((img.astype(np.float32) - 128) * c + 128 + b, 0, 255).astype(np.uint8)

class DRDataset(Dataset):
    def __init__(self, df, size, train):
        self.paths = [str(DATA / p) for p in df[f'path_{size}']]     # LOCAL disk paths
        self.labels = df['label'].values
        self.train = train
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i]), cv2.COLOR_BGR2RGB)
        if self.train:
            img = augment(img)
        return torch.from_numpy(normalize(img)), int(self.labels[i])

def worker_init(wid):
    s = torch.initial_seed() % 2**32
    random.seed(s + wid); np.random.seed((s + wid) % 2**32)

class EMA:
    def __init__(self, model, decay):
        self.decay, self.updates = decay, 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])

@torch.no_grad()
def predict(net, dl):
    net.eval(); P, Y = [], []
    for x, y in dl:
        with torch.autocast('cuda', dtype=torch.float16):
            P.append(torch.softmax(net(x.to(DEVICE, non_blocking=True)).float(), 1).cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()

def qwk(y, p):
    return cohen_kappa_score(y, p, weights='quadratic')

def safe_save(obj, path):
    tmp = path.with_suffix('.tmp')               # write then rename: a disconnect never leaves a broken file
    torch.save(obj, tmp); os.replace(tmp, path)

# sanity check: one augmented batch
dl = DataLoader(DRDataset(train_df, RUNS[0]['IMG_SIZE'], True), batch_size=6, shuffle=True)
x, y = next(iter(dl))
fig, axes = plt.subplots(1, 6, figsize=(18, 3.5))
for i in range(6):
    im = x[i].numpy().transpose(1, 2, 0) * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    axes[i].imshow(np.clip(im, 0, 1)); axes[i].set_title(f'grade {y[i].item()}'); axes[i].axis('off')
plt.show()
"""),
md("## One experiment = one call of `train_one(cfg)` (resumes from `last.pth`, writes `run_summary.json`)"),
code("""
def train_one(CFG):
    OUT = PROJECT / 'runs' / CFG['RUN_NAME']; OUT.mkdir(parents=True, exist_ok=True)   # on Drive
    if (OUT / 'run_summary.json').exists():
        s = json.load(open(OUT / 'run_summary.json'))
        print(f"SKIP {CFG['RUN_NAME']}: already finished (val QWK {s['val_qwk']:.4f})"); return s
    print(f"\\n{'='*20} {CFG['RUN_NAME']}: {CFG['MODEL_NAME']} @ {CFG['IMG_SIZE']}px, batch {CFG['BATCH_SIZE']}, "
          f"class weights {CFG['CLASS_WEIGHTS']} {'='*20}")
    seed_everything(CFG['SEED'])

    counts = np.bincount(train_df.label, minlength=5)
    if CFG['WEIGHTED_SAMPLER']:
        w = (1.0 / counts)[train_df.label.values]
        sampler, shuffle = WeightedRandomSampler(w, len(w), replacement=True), False
    else:
        sampler, shuffle = None, True
    train_dl = DataLoader(DRDataset(train_df, CFG['IMG_SIZE'], True), batch_size=CFG['BATCH_SIZE'],
                          shuffle=shuffle, sampler=sampler, num_workers=CFG['NUM_WORKERS'],
                          pin_memory=True, drop_last=True, worker_init_fn=worker_init)
    val_dl = DataLoader(DRDataset(val_df, CFG['IMG_SIZE'], False), batch_size=CFG['BATCH_SIZE'] * 2,
                        shuffle=False, num_workers=CFG['NUM_WORKERS'], pin_memory=True)

    model = build_model(CFG['MODEL_NAME'], 5, pretrained=True, drop_rate=CFG['DROP_RATE']).to(DEVICE)
    print(f"{sum(p.numel() for p in model.parameters())/1e6:.1f} M parameters")
    cw = None
    if CFG['CLASS_WEIGHTS']:
        cw = (counts.sum() / (5 * counts)) ** CFG['CW_POWER']
        cw = torch.tensor(cw / cw.mean(), dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=CFG['LABEL_SMOOTHING'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG['LR'], weight_decay=CFG['WEIGHT_DECAY'])
    steps_per_epoch = len(train_dl)
    total_steps, warm_steps = CFG['EPOCHS'] * steps_per_epoch, CFG['WARMUP_EPOCHS'] * steps_per_epoch
    def lr_lambda(step):
        if step < warm_steps:
            return (step + 1) / warm_steps
        p = (step - warm_steps) / max(1, total_steps - warm_steps)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler('cuda')
    ema = EMA(model, CFG['EMA_DECAY']) if CFG['USE_EMA'] else None
    with open(OUT / 'model_config.json', 'w') as f:
        json.dump({'model_name': CFG['MODEL_NAME'], 'img_size': CFG['IMG_SIZE'], 'num_classes': 5,
                   'timm_version': timm.__version__, 'torch_version': torch.__version__}, f, indent=2)

    # ---- resume ----
    start_epoch, best_qwk, bad_epochs, history = 0, -1.0, 0, []
    if (OUT / 'last.pth').exists():
        ck = torch.load(OUT / 'last.pth', map_location=DEVICE, weights_only=False)
        if ck.get('batch_size', CFG['BATCH_SIZE']) == CFG['BATCH_SIZE']:
            model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])
            scheduler.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler'])
            if ema is not None and ck.get('ema') is not None:
                ema.module.load_state_dict(ck['ema']); ema.updates = ck['ema_updates']
            start_epoch, best_qwk, bad_epochs, history = ck['epoch'] + 1, ck['best_qwk'], ck['bad_epochs'], ck['history']
            print(f'RESUMED at epoch {start_epoch + 1}, best val QWK so far {best_qwk:.4f}')
        del ck

    # ---- train ----
    for epoch in range(start_epoch, CFG['EPOCHS']):
        if bad_epochs >= CFG['PATIENCE']:
            break
        model.train(); t0 = time.time(); run_loss = 0.0
        for x, y in tqdm(train_dl, desc=f'epoch {epoch+1}/{CFG["EPOCHS"]}', leave=False):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer); scaler.update(); scheduler.step()
            if ema is not None: ema.update(model)
            run_loss += loss.item()

        results = {}       # validate raw and EMA weights, keep whichever is better
        for tag, net in [('raw', model)] + ([('ema', ema.module)] if ema is not None else []):
            p, yv = predict(net, val_dl)
            results[tag] = (qwk(yv, p.argmax(1)), (p.argmax(1) == yv).mean(), p)
        tag = max(results, key=lambda k: results[k][0])
        v_qwk, v_acc, v_probs = results[tag]
        row = {'epoch': epoch + 1, 'train_loss': run_loss / steps_per_epoch, 'val_qwk_raw': results['raw'][0],
               'val_qwk_ema': results['ema'][0] if 'ema' in results else np.nan, 'val_acc': v_acc,
               'lr': scheduler.get_last_lr()[0], 'min': (time.time() - t0) / 60}
        history.append(row)
        improved = v_qwk > best_qwk
        if improved:
            best_qwk, bad_epochs = v_qwk, 0
            safe_save((model if tag == 'raw' else ema.module).state_dict(), OUT / 'best_model.pth')
            np.save(OUT / 'val_probs_best.npy', v_probs)
        else:
            bad_epochs += 1
        print(f"ep {epoch+1:2d} | loss {row['train_loss']:.4f} | val QWK raw {row['val_qwk_raw']:.4f} "
              f"ema {row['val_qwk_ema']:.4f} | acc {v_acc:.3f} | {row['min']:.1f} min {'*BEST* saved' if improved else ''}")
        safe_save({'model': model.state_dict(), 'ema': ema.module.state_dict() if ema else None,
                   'ema_updates': ema.updates if ema else 0, 'optimizer': optimizer.state_dict(),
                   'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch,
                   'best_qwk': best_qwk, 'bad_epochs': bad_epochs, 'history': history,
                   'batch_size': CFG['BATCH_SIZE']}, OUT / 'last.pth')
        pd.DataFrame(history).to_csv(OUT / 'history.csv', index=False)
        if bad_epochs >= CFG['PATIENCE']:
            print('early stopping')

    # ---- report ----
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
    ax[0].plot(h.epoch, h.train_loss, 'o-'); ax[0].set_title(f"{CFG['RUN_NAME']} - train loss")
    ax[1].plot(h.epoch, h.val_qwk_raw, 'o-', label='raw'); ax[1].plot(h.epoch, h.val_qwk_ema, 's-', label='EMA')
    ax[1].set_title('validation QWK'); ax[1].legend()
    plt.tight_layout(); plt.savefig(OUT / 'curves.png', dpi=130); plt.show()

    vp = np.load(OUT / 'val_probs_best.npy'); yv = val_df.label.values; pred = vp.argmax(1)
    per_class = recall_score(yv, pred, average=None, labels=range(5))
    print('per-class recall:', per_class.round(3)); print(confusion_matrix(yv, pred))
    summary = {'run_name': CFG['RUN_NAME'], **{k: v for k, v in CFG.items() if k != 'RUN_NAME'},
               'best_epoch': int(h.loc[h[['val_qwk_raw', 'val_qwk_ema']].max(axis=1).idxmax(), 'epoch']),
               'val_qwk': float(qwk(yv, pred)), 'val_acc': float((pred == yv).mean()),
               'val_recall_per_class': per_class.round(4).tolist(), 'epochs_run': int(len(h)),
               'minutes': float(h['min'].sum())}
    json.dump(summary, open(OUT / 'run_summary.json', 'w'), indent=2)
    print(f"DONE {CFG['RUN_NAME']}: val QWK {summary['val_qwk']:.4f} (epoch {summary['best_epoch']})")
    del model, ema, optimizer, train_dl, val_dl
    return summary
"""),
md("## Run the whole queue"),
code("""
for cfg in RUNS:
    cfg = dict(cfg)
    while True:
        oom = False
        try:
            train_one(cfg); break
        except torch.cuda.OutOfMemoryError:
            oom = True                              # handled below, after the exception (and its GPU tensors) is released
        except Exception as e:                      # one broken run must not stop the others
            print(f"{cfg['RUN_NAME']} FAILED: {type(e).__name__}: {e}"); break
        finally:
            gc.collect(); torch.cuda.empty_cache()
        if oom:
            gc.collect(); torch.cuda.empty_cache()
            if cfg['BATCH_SIZE'] <= 4:
                print(f"{cfg['RUN_NAME']}: out of memory even at batch 4 - skipped"); break
            cfg['BATCH_SIZE'] //= 2
            print(f"{cfg['RUN_NAME']}: CUDA out of memory -> retrying with batch {cfg['BATCH_SIZE']}")
"""),
md("## All runs so far (validation set) – the experiment table for the report"),
code("""
rows = [json.load(open(p)) for p in sorted((PROJECT / 'runs').glob('*/run_summary.json'))]
table = pd.DataFrame(rows).reindex(columns=['run_name', 'MODEL_NAME', 'IMG_SIZE', 'BATCH_SIZE', 'LR', 'WEIGHT_DECAY',
                                            'EPOCHS', 'CLASS_WEIGHTS', 'val_qwk', 'val_acc', 'val_recall_per_class',
                                            'best_epoch', 'minutes'])
table = table.sort_values('val_qwk', ascending=False).reset_index(drop=True)
table.to_csv(PROJECT / 'runs' / 'experiments_val.csv', index=False)
pd.set_option('display.width', 200); display(table.round(4))
drive.flush_and_unmount()
print('All runs saved to Drive.')
"""),
md("""
### ✅ Checkpoint 2
`MyDrive/dr-screening/runs/` holds one folder per experiment (`best_model.pth`, `model_config.json`, `run_summary.json`,
`history.csv`, `curves.png`) and `experiments_val.csv` with all of them. Next: notebook 03.
"""),
]

# =====================================================================================
# 03 - EVALUATE, CONFORMAL, GRAD-CAM, EXPORT
# =====================================================================================
nb3 = [
md("""
# 03 · Evaluation, conformal referral, Grad-CAM, failure analysis, export (Colab)
**Runtime:** T4 GPU (CPU also works, just slower).

Every run in `runs/` is evaluated; TTA and the ensemble are chosen on the **validation** set. The **test** split is used exactly once, here.
The **calibration** split is used only to compute the conformal threshold q̂.
At the end `MyDrive/dr-screening/export.zip` contains everything the Streamlit app needs (`models/`, `results/`, `samples/`).
"""),
MOUNT,
code(GET_LOCAL_DATA + """
get_local_data((384, 512) if (PROJECT / 'cache' / 'dr_cache_512.zip').exists() else (384,))
"""),
writefile("preprocess.py"),
writefile("model.py"),
writefile("conformal.py"),
writefile("gradcam.py"),
code("""
!pip -q install timm
import sys, json, glob, random
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, ConfusionMatrixDisplay, recall_score,
                             roc_auc_score, roc_curve, classification_report, accuracy_score)
from tqdm.auto import tqdm

sys.path.insert(0, '/content')
from src.preprocess import normalize
from src.model import load_model, tta_views, GRADE_NAMES
from src import conformal as cp
from src.gradcam import GradCAM, overlay

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
ALPHA = 0.10
EXP = Path('/content/export')          # built locally, then zipped to Drive
for d in ['models', 'results', 'samples']:
    (EXP / d).mkdir(parents=True, exist_ok=True)
RES = EXP / 'results'
np.random.seed(42); random.seed(42)
meta = pd.read_csv(DATA / 'splits.csv')
print(meta.groupby(['dataset', 'split']).size())
"""),
md("""
## 1. Predict val / cal / test (/ IDRiD) with **every** trained run
4 flip views are stored per image, so TTA on/off can be compared. Predictions are cached on Drive
(`runs/<run>/probs_views.npz`), so re-running this notebook doesn't predict again.
"""),
code("""
EXCLUDE = []            # runs never to use in the ensemble, e.g. ['b3_cw_384_v2']
FORCE_MEMBERS = None    # e.g. ['b3_cw_384_v3', 'b4ns_cw_384'] to fix the ensemble by hand; None = greedy search
MAX_MEMBERS, MIN_GAIN = 4, 0.002

runs = []
for p in glob.glob(str(PROJECT / 'runs' / '*' / 'run_summary.json')):
    if not (Path(p).parent / 'best_model.pth').exists():
        print('skipping (no best_model.pth):', Path(p).parent.name); continue
    s = json.load(open(p)); s['dir'] = str(Path(p).parent); runs.append(s)
assert runs, 'No finished runs in Drive/dr-screening/runs - run notebook 02 first'
exp = pd.DataFrame(runs).sort_values('val_qwk', ascending=False).reset_index(drop=True)
cols = ['run_name', 'MODEL_NAME', 'IMG_SIZE', 'LR', 'WEIGHT_DECAY', 'EPOCHS', 'CLASS_WEIGHTS', 'val_qwk', 'val_acc',
        'val_recall_per_class', 'best_epoch', 'minutes']
exp = exp.reindex(columns=cols + ['dir'])

frames, labels = {}, {}
for split in ['val', 'cal', 'test', 'idrid']:
    d = meta[meta.split == split].reset_index(drop=True)
    if len(d):
        frames[split], labels[split] = d, d.label.values

@torch.no_grad()
def predict_views(model, size, df, bs=32):
    out = []
    for i in range(0, len(df), bs):
        imgs = [cv2.cvtColor(cv2.imread(str(DATA / p)), cv2.COLOR_BGR2RGB) for p in df[f'path_{size}'].iloc[i:i+bs]]
        x = torch.from_numpy(np.stack([normalize(im) for im in imgs])).to(DEVICE)
        with torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE == 'cuda'):
            out.append(torch.stack([torch.softmax(model(v).float(), 1) for v in tta_views(x)], 1).cpu())
    return torch.cat(out).numpy()          # (N, 4 views, 5)

VIEWS = {}
for _, r in tqdm(exp.iterrows(), total=len(exp), desc='runs'):
    cache = Path(r['dir']) / 'probs_views.npz'
    if cache.exists() and set(np.load(cache).files) >= set(frames):
        VIEWS[r.run_name] = dict(np.load(cache)); continue
    model, mcfg = load_model(Path(r['dir']) / 'best_model.pth', Path(r['dir']) / 'model_config.json', DEVICE)
    VIEWS[r.run_name] = {sp: predict_views(model, mcfg['img_size'], d) for sp, d in frames.items()}
    np.savez(cache, **VIEWS[r.run_name])
    del model; torch.cuda.empty_cache()
print('predicted:', list(VIEWS))
"""),
md("""
## 2. Choose TTA and the ensemble – on the **validation** set only
* **TTA:** kept if averaging the 4 flip views improves validation QWK on average over the runs.
* **Ensemble (greedy forward selection):** start from the best single run; repeatedly add the run that raises
  validation QWK the most; stop when the gain is < 0.002 or there are 4 members. Members must share the input size.
  The averaged probabilities then go through conformal calibration on the separate **cal** split as before,
  so the coverage guarantee still holds.
"""),
code("""
qwk = lambda y, p: cohen_kappa_score(y, p, weights='quadratic')
yv = labels['val']
gain = [qwk(yv, V['val'].mean(1).argmax(1)) - qwk(yv, V['val'][:, 0].argmax(1)) for V in VIEWS.values()]
USE_TTA = float(np.mean(gain)) >= 0
print(f'mean val QWK gain from TTA: {np.mean(gain):+.4f} -> USE_TTA = {USE_TTA}')

def P(run, split):
    v = VIEWS[run][split]
    return v.mean(1) if USE_TTA else v[:, 0]
def ens(members, split):
    return np.mean([P(m, split) for m in members], axis=0)

single = {r: qwk(yv, P(r, 'val').argmax(1)) for r in VIEWS}
size_of = dict(zip(exp.run_name, exp.IMG_SIZE))
if FORCE_MEMBERS:
    members = list(FORCE_MEMBERS)
else:
    best_run = max((r for r in single if r not in EXCLUDE), key=single.get)
    members, score, steps = [best_run], single[best_run], [(best_run, single[best_run])]
    while len(members) < MAX_MEMBERS:
        cands = [r for r in VIEWS if r not in members and r not in EXCLUDE and size_of[r] == size_of[best_run]]
        if not cands:
            break
        trial = {c: qwk(yv, ens(members + [c], 'val').argmax(1)) for c in cands}
        c = max(trial, key=trial.get)
        if trial[c] < score + MIN_GAIN:
            break
        members.append(c); score = trial[c]; steps.append((c, score))
    print('greedy selection:')
    for m, sc in steps:
        print(f'  + {m:16s} -> val QWK {sc:.4f}')
print('ENSEMBLE MEMBERS:', members)
SIZE = int(size_of[members[0]])
probs = {sp: ens(members, sp) for sp in frames}
np.savez(RES / 'probs_final.npz', **probs, **{f'y_{k}': v for k, v in labels.items()})

# experiment table for the report: every run (+TTA column) and the ensemble, all on VALIDATION
exp['val_qwk_tta'] = [single[r] for r in exp.run_name]
pe = probs['val'].argmax(1)
ens_row = {'run_name': 'ENSEMBLE: ' + ' + '.join(members), 'IMG_SIZE': SIZE, 'val_qwk': qwk(yv, pe),
           'val_qwk_tta': qwk(yv, pe), 'val_acc': float((pe == yv).mean()),
           'val_recall_per_class': recall_score(yv, pe, average=None, labels=range(5)).round(4).tolist()}
exp_table = pd.concat([exp.drop(columns='dir'), pd.DataFrame([ens_row])], ignore_index=True)
exp_table.to_csv(RES / 'experiments.csv', index=False)
pd.set_option('display.width', 220); display(exp_table.round(4))

run_dir = exp.set_index('run_name')['dir']
model = load_model(Path(run_dir[members[0]]) / 'best_model.pth', Path(run_dir[members[0]]) / 'model_config.json', DEVICE)[0]
print('Grad-CAM model:', members[0])
"""),
md("## 3. Test-set metrics (touched once)"),
code("""
def ece_score(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1); ece, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, c = (pred[m] == y[m]).mean(), conf[m].mean()
            ece += m.mean() * abs(acc - c); rows.append((c, acc, m.sum()))
    return ece, rows

def full_metrics(p, y, name):
    pred = p.argmax(1)
    ref_true, ref_score = (y >= 2).astype(int), p[:, 2:].sum(1)
    tn, fp, fn, tp = confusion_matrix(ref_true, (pred >= 2).astype(int), labels=[0, 1]).ravel()
    ece, _ = ece_score(p, y)
    return {'set': name, 'n': int(len(y)), 'QWK': qwk(y, pred), 'accuracy': accuracy_score(y, pred),
            'recall_per_grade': recall_score(y, pred, average=None, labels=range(5), zero_division=0).round(3).tolist(),
            'referable_sensitivity': tp / (tp + fn) if tp + fn else np.nan,
            'referable_specificity': tn / (tn + fp) if tn + fp else np.nan,
            'referable_AUC': roc_auc_score(ref_true, ref_score) if 0 < ref_true.sum() < len(y) else np.nan,
            'ECE': ece}

pt, yt = probs['test'], labels['test']
test_m = full_metrics(pt, yt, 'APTOS test')
print(json.dumps(test_m, indent=2, default=float))
print(classification_report(yt, pt.argmax(1), target_names=GRADE_NAMES, digits=3))

fig, ax = plt.subplots(1, 3, figsize=(19, 5.2))
ConfusionMatrixDisplay(confusion_matrix(yt, pt.argmax(1), labels=range(5)), display_labels=range(5)).plot(ax=ax[0], colorbar=False, cmap='Blues')
ax[0].set_title(f"APTOS test confusion matrix (QWK {test_m['QWK']:.3f})")
fpr, tpr, _ = roc_curve((yt >= 2).astype(int), pt[:, 2:].sum(1))
ax[1].plot(fpr, tpr, label=f"AUC {test_m['referable_AUC']:.3f}"); ax[1].plot([0, 1], [0, 1], 'k--', lw=.8)
ax[1].set_title('Referable DR (grade ≥ 2) ROC'); ax[1].set_xlabel('1 - specificity'); ax[1].set_ylabel('sensitivity'); ax[1].legend()
_, rows = ece_score(pt, yt)
c, a, n = map(np.array, zip(*rows))
ax[2].bar(c, a, width=0.08, alpha=.7, label='accuracy'); ax[2].plot([0, 1], [0, 1], 'k--', label='perfect calibration')
ax[2].set_title(f"Reliability diagram (ECE {test_m['ECE']:.3f})"); ax[2].set_xlabel('confidence'); ax[2].legend()
plt.tight_layout(); plt.savefig(RES / 'test_metrics.png', dpi=130); plt.show()
fig, ax = plt.subplots(figsize=(5.5, 5))
ConfusionMatrixDisplay(confusion_matrix(yt, pt.argmax(1), labels=range(5)), display_labels=range(5)).plot(ax=ax, colorbar=False, cmap='Blues')
plt.tight_layout(); plt.savefig(RES / 'confusion_matrix.png', dpi=130); plt.close()
"""),
md("""
## 4. Split conformal prediction (our own NumPy code in `src/conformal.py`)
1. score on calibration = 1 − p(true grade) (LAC) or cumulative mass down to the true grade (APS)
2. q̂ = ⌈(n+1)(1−α)⌉/n quantile of the calibration scores
3. prediction set = every grade whose score ≤ q̂
4. referral: singleton {0} or {1} → Routine; singleton {≥2} → Refer (DR); size ≠ 1 → Refer (uncertain)
"""),
code("""
pc, yc = probs['cal'], labels['cal']
ALPHAS = np.round(np.arange(0.01, 0.301, 0.01), 2)
qhat = {m: [cp.calibrate(pc, yc, a, m) for a in ALPHAS] for m in cp.METHODS}

rows = []
for m in cp.METHODS:
    for a in [0.05, 0.10]:
        q = cp.calibrate(pc, yc, a, m)
        r = cp.set_metrics(cp.predict_sets(pt, q, m), yt, pt)
        rows.append({'method': m, 'alpha': a, 'target_coverage': 1 - a, 'q_hat': q, **r})
conf_table = pd.DataFrame(rows)
conf_table.to_csv(RES / 'conformal_table.csv', index=False)
display(conf_table.round(3))
cov = conf_table.query('method=="LAC" and alpha==0.10').coverage.item()
print(f'Empirical test coverage at alpha=0.10 (LAC): {cov:.3f}  (guarantee: >= 0.90 on average)')

json.dump({'alphas': ALPHAS.tolist(), 'tta': bool(USE_TTA), 'default_method': 'LAC', 'n_cal': int(len(yc)),
           'qhat': {m: [None if not np.isfinite(q) else q for q in v] for m, v in qhat.items()}},
          open(EXP / 'models' / 'conformal.json', 'w'), indent=2)
"""),
code("""
# headline trade-off: sweep alpha
sweep = []
for m in cp.METHODS:
    for a, q in zip(ALPHAS, qhat[m]):
        r = cp.set_metrics(cp.predict_sets(pt, q, m), yt, pt); sweep.append({'method': m, 'alpha': a, **r})
sweep = pd.DataFrame(sweep); sweep.to_csv(RES / 'alpha_sweep.csv', index=False)

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
for m, d in sweep.groupby('method'):
    ax[0].plot(d.referral_rate, d.accuracy_on_auto_handled, 'o-', ms=3, label=m)
    ax[1].plot(1 - d.alpha, d.coverage, 'o-', ms=3, label=m)
ax[0].axhline(test_m['accuracy'], ls='--', c='gray', label='accuracy with no referral')
ax[0].set_xlabel('referral rate (share sent to a specialist)'); ax[0].set_ylabel('accuracy on auto-handled cases')
ax[0].set_title('Referral rate vs accuracy (α from 0.01 to 0.30)'); ax[0].legend()
ax[1].plot([0.7, 1], [0.7, 1], 'k--', lw=.8, label='target 1-α')
ax[1].set_xlabel('target coverage 1-α'); ax[1].set_ylabel('empirical test coverage'); ax[1].set_title('Coverage guarantee check'); ax[1].legend()
plt.tight_layout(); plt.savefig(RES / 'alpha_sweep.png', dpi=130); plt.show()
"""),
md("## 5. External test on IDRiD (identical pipeline, thresholds from APTOS calibration)"),
code("""
summary_rows = [test_m]
for m in cp.METHODS:
    r = cp.set_metrics(cp.predict_sets(pt, cp.calibrate(pc, yc, ALPHA, m), m), yt, pt)
    test_m[f'{m}_coverage'], test_m[f'{m}_referral_rate'] = r['coverage'], r['referral_rate']
if 'idrid' in probs:
    pi, yi = probs['idrid'], labels['idrid']
    idrid_m = full_metrics(pi, yi, 'IDRiD external'); summary_rows.append(idrid_m)
    for m in cp.METHODS:
        r = cp.set_metrics(cp.predict_sets(pi, cp.calibrate(pc, yc, ALPHA, m), m), yi, pi)
        idrid_m[f'{m}_coverage'], idrid_m[f'{m}_referral_rate'] = r['coverage'], r['referral_rate']
else:
    print('No IDRiD images in the cache - external test skipped.')
summary = pd.DataFrame(summary_rows)
summary.to_csv(RES / 'summary_metrics.csv', index=False)
display(summary.round(3))
"""),
md("## 6. Grad-CAM (8 examples: correct high-grade, correct normal, wrong, referred-uncertain)"),
code("""
cam = GradCAM(model)
q10 = cp.calibrate(pc, yc, ALPHA, 'LAC')
sets_t = cp.predict_sets(pt, q10, 'LAC')
dec_t = np.array([cp.referral_decision(s) for s in sets_t])
pred_t = pt.argmax(1); td = frames['test']
groups = {'correct high grade': np.where((pred_t == yt) & (yt >= 3))[0],
          'correct normal': np.where((pred_t == yt) & (yt == 0))[0],
          'wrong': np.where(pred_t != yt)[0],
          'referred (uncertain)': np.where(dec_t == cp.REFER_UNCERTAIN)[0]}
picks = [(g, i) for g, idx in groups.items() for i in np.random.choice(idx, min(2, len(idx)), replace=False)]

fig, axes = plt.subplots(2, len(picks), figsize=(3.2 * len(picks), 7))
for j, (g, i) in enumerate(picks):
    img = cv2.cvtColor(cv2.imread(str(DATA / td.iloc[i][f'path_{SIZE}'])), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(normalize(img))[None].to(DEVICE)
    heat = cam(x, int(pred_t[i]))
    axes[0, j].imshow(img); axes[0, j].set_title(f'{g}\\ntrue {yt[i]} / pred {pred_t[i]}', fontsize=9)
    axes[1, j].imshow(overlay(img, heat)); axes[1, j].set_title(f'set {[int(g) for g in np.flatnonzero(sets_t[i])]}', fontsize=9)
    axes[0, j].axis('off'); axes[1, j].axis('off')
plt.tight_layout(); plt.savefig(RES / 'gradcam_examples.png', dpi=130); plt.show()
print('Check: is the heat on lesions (exudates, haemorrhages), not on the border? If not, report it as a limitation.')
"""),
md("## 7. Failure analysis"),
code("""
wrong = np.where(pred_t != yt)[0]
caught = [i for i in wrong if sets_t[i].sum() != 1]                         # conformal said 'uncertain'
safe = [i for i in wrong if sets_t[i].sum() == 1 and dec_t[i] == cp.REFER_DR and yt[i] >= 2]  # wrong grade, right decision
rest = [i for i in wrong if i not in caught and i not in safe]

tr = meta[meta.split == 'train']
b_lo, s_lo = tr.brightness.quantile(0.10), tr.sharpness.quantile(0.10)
def reason(i):
    r = td.iloc[i]
    if r.brightness < b_lo or r.sharpness < s_lo: return 'poor image quality'
    if yt[i] >= 3: return 'rare grade (3-4)'
    if abs(int(pred_t[i]) - int(yt[i])) == 1: return 'adjacent-grade confusion'
    return 'other'
fa = pd.Series([reason(i) for i in rest], dtype=object).value_counts()
missed = [i for i in rest if yt[i] >= 2 and dec_t[i] == cp.ROUTINE]
print(f'test errors: {len(wrong)} / {len(yt)}')
print(f'  caught by conformal referral (set size != 1): {len(caught)}')
print(f'  wrong grade but still correctly referred (both >= 2): {len(safe)}')
print(f'  remaining silent errors: {len(rest)}'); print(fa)
print(f'  DANGEROUS: referable DR sent to routine: {len(missed)}')
fail = {'errors': len(wrong), 'caught_by_referral': len(caught), 'wrong_grade_correct_referral': len(safe),
        'silent_errors': len(rest), 'silent_by_reason': fa.to_dict(), 'referable_sent_to_routine': len(missed)}
json.dump(fail, open(RES / 'failure_analysis.json', 'w'), indent=2)
"""),
md("## 8. Export everything the app needs → `MyDrive/dr-screening/export.zip`"),
code("""
run_dir = exp.set_index('run_name')['dir']
spec = {'img_size': int(SIZE), 'members': []}
for m in members:                                   # one weights + config file per member
    shutil.copy(Path(run_dir[m]) / 'best_model.pth', EXP / 'models' / f'{m}.pth')
    shutil.copy(Path(run_dir[m]) / 'model_config.json', EXP / 'models' / f'{m}.json')
    spec['members'].append({'run': m, 'weights': f'{m}.pth', 'config': f'{m}.json'})
json.dump(spec, open(EXP / 'models' / 'ensemble.json', 'w'), indent=2)
if (Path(run_dir[members[0]]) / 'curves.png').exists():
    shutil.copy(Path(run_dir[members[0]]) / 'curves.png', RES / 'train_curves.png')
for f in glob.glob(str(PROJECT / 'figures' / '*.png')):
    shutil.copy(f, RES / Path(f).name)

metrics = {'members': members, 'model_names': [exp.set_index('run_name').loc[m, 'MODEL_NAME'] for m in members],
           'img_size': int(SIZE), 'tta': bool(USE_TTA),
           'test': test_m, 'idrid': summary_rows[1] if len(summary_rows) > 1 else None,
           'conformal': conf_table.to_dict('records'), 'failure_analysis': fail}
json.dump(metrics, open(RES / 'metrics.json', 'w'), indent=2, default=float)

# demo images for the app: one raw test photo per grade + one referred-uncertain case
chosen = [np.random.choice(np.where(yt == g)[0]) for g in range(5)] + list(groups['referred (uncertain)'][:1])
for k, i in enumerate(chosen):
    r = td.iloc[i]
    tag = 'uncertain_case' if k == 5 else f'grade{r.label}'
    shutil.copy(DATA / r.raw_small, EXP / 'samples' / f'sample_{k+1}_{tag}.jpg')

shutil.make_archive('/content/export', 'zip', EXP)
shutil.copy('/content/export.zip', PROJECT / 'export.zip')
!ls -R /content/export | head -40
!ls -lh {PROJECT}/export.zip
drive.flush_and_unmount()
"""),
md("""
### ✅ Checkpoint 3
Download `MyDrive/dr-screening/export.zip` from drive.google.com and unzip it inside your local `dr-screening/` folder
(it fills `models/`, `results/`, `samples/`). Then run the app: `streamlit run app.py`.
"""),
]

OUT.mkdir(exist_ok=True)
for name, cells, gpu in [("01_data_prep.ipynb", nb1, False), ("02_train.ipynb", nb2, True),
                         ("03_evaluate_conformal_export.ipynb", nb3, True)]:
    (OUT / name).write_text(json.dumps(notebook(cells, gpu), indent=1), encoding="utf-8")
    print("wrote", OUT / name)
