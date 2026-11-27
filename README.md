# Diabetic Retinopathy Screening with Conformal Referral

A fundus photo goes in. The system either reports a confident DR grade or refers the patient to a specialist, with a statistical guarantee on how often the true grade is missed.

**Pipeline:** fundus image → preprocessing (crop, Ben Graham contrast enhancement, retina mask) → ensemble of 3 fine-tuned CNNs (2× EfficientNet-B3 + EfficientNet-B4) → 5 grade probabilities → split conformal prediction → prediction set → **Routine / Refer** decision + Grad-CAM → Streamlit app.

> Research prototype, **not a medical device**.

## Results (APTOS 2019 held-out test set, n = 363)

| Metric | Result |
|---|---|
| Quadratic weighted kappa | **0.913** |
| Referable DR (grade ≥ 2): sensitivity / specificity / AUC | **0.923 / 0.927 / 0.988** |
| Conformal coverage at α = 0.10 (LAC) | **90.4 %** (guarantee ≥ 90 %) |
| At α = 0.05 (app default) | 95.3 % coverage, 0 referable patients sent to routine, 52.6 % referred |
| Calibration error (ECE) | 0.057 |

## Data
- **APTOS 2019 Blindness Detection**: 3,662 labelled fundus photos, grades 0–4.
- 130 duplicate photo groups were detected with image-correlation fingerprints. 79 images whose duplicates had conflicting grades were removed, leaving n = 3,583.
- Split 70 / 10 / 10 / 10 (train / val / calibration / test), stratified by grade. Each duplicate group stays inside one split.

## Run the app locally
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
streamlit run app.py
```

## Repository
```
app.py              Streamlit app (screening page + model performance page)
src/preprocess.py   preprocessing shared by training and the app
src/model.py        model building, ensemble loading, inference
src/conformal.py    split conformal prediction (LAC, APS) + referral rule
src/gradcam.py      Grad-CAM with PyTorch hooks
models/             3 trained ensemble members, ensemble.json, conformal.json
results/            metrics, tables and figures
samples/            demo fundus photos
notebooks/          Colab notebooks: 01 data prep, 02 training, 03 evaluation/conformal/export
tools/              build_notebooks.py: generates the notebooks from src/
GUIDE.md            step-by-step guide for reproducing everything
```

## Referral rule
- Prediction set {0} or {1} → **Routine follow-up**
- Prediction set is one grade ≥ 2 → **Refer (referable DR detected)**
- Prediction set has more than one grade, or is empty → **Refer (uncertain)**

## Limitations
- Training data comes from a single source (APTOS), so photos from other cameras may perform worse.
- There are few grade 3–4 images, so the per-class results for those grades are uncertain.
- The coverage guarantee holds on average, and only for data like the calibration set.
- Grad-CAM is coarse (one member, 12×12 feature map) and does not always highlight lesions.
- The system has not been clinically validated.
