"""
app.py - Streamlit front-end for the DR screening model.

    streamlit run app.py

Needs (from notebook 03's export.zip):
    models/ensemble.json + one <run>.pth / <run>.json per ensemble member, models/conformal.json
    (an older single-model export with best_model.pth + model_config.json also works)
    results/*.png + metrics.json (performance page), samples/*.jpg (demo images)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from src.preprocess import preprocess_image, normalize          # noqa: E402  (same code as training)
from src.model import load_ensemble, predict_proba_ensemble, GRADE_NAMES  # noqa: E402
from src import conformal as cp                                  # noqa: E402
from src.gradcam import GradCAM, overlay                         # noqa: E402

MODELS, RESULTS, SAMPLES = BASE / "models", BASE / "results", BASE / "samples"
torch.set_num_threads(max(1, torch.get_num_threads()))

st.set_page_config(page_title="DR Screening", page_icon="👁️", layout="wide")


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading models…")
def get_model():
    models, info = load_ensemble(MODELS, "cpu")
    return models, info, GradCAM(models[0])          # Grad-CAM on the best single member


@st.cache_data
def get_conformal():
    with open(MODELS / "conformal.json") as f:
        return json.load(f)


def q_for(conf, method, alpha):
    i = int(np.argmin(np.abs(np.array(conf["alphas"]) - alpha)))
    q = conf["qhat"][method][i]
    return float("inf") if q is None else q


# ---------------------------------------------------------------- sidebar
st.sidebar.title("👁️ DR Screening")
page = st.sidebar.radio("Page", ["Screen an image", "Model performance"])
st.sidebar.markdown("---")
# default 0.05: on the test set it sent 0 referable patients to routine (0.10 missed 6), at 52.6% vs 45.5% referrals
alpha = st.sidebar.slider("α (allowed error rate)", 0.01, 0.30, 0.05, 0.01)
method = st.sidebar.selectbox("Conformal method", ["LAC", "APS"],
                              help="LAC: smallest sets on average. APS: adapts set size to how hard the image is.")
st.sidebar.info(
    f"With α = {alpha:.2f}, the prediction set contains the true grade for at least "
    f"**{1 - alpha:.0%}** of patients like those in the calibration data. "
    "Smaller α → safer but larger sets → more referrals."
)
st.sidebar.warning("Research prototype, **not a medical device**. Not for clinical use.")

has_model = (MODELS / "ensemble.json").exists() or (MODELS / "best_model.pth").exists()
missing = ([] if has_model else ["ensemble.json"]) + ([] if (MODELS / "conformal.json").exists() else ["conformal.json"])
if missing:
    st.error(f"Missing files in models/: {', '.join(missing)}. Unzip export.zip from notebook 03 into this folder.")
    st.stop()


# ---------------------------------------------------------------- page 1
def screen_page():
    st.title("Diabetic retinopathy screening with conformal referral")
    st.caption("Fundus photo → preprocessing → CNN ensemble → 5 grade probabilities → conformal prediction set → Refer / Routine")

    models, info, cam = get_model()
    conf = get_conformal()

    c1, c2 = st.columns(2)
    upload = c1.file_uploader("Upload a fundus photograph", type=["png", "jpg", "jpeg", "tif", "tiff"])
    samples = sorted(SAMPLES.glob("*.jpg")) + sorted(SAMPLES.glob("*.png"))
    choice = c2.selectbox("…or pick a bundled sample", ["—"] + [s.name for s in samples])

    if upload is not None:
        raw = np.array(Image.open(upload).convert("RGB"))
    elif choice != "—":
        raw = np.array(Image.open(SAMPLES / choice).convert("RGB"))
    else:
        st.info("Upload an image or choose a sample to start.")
        return

    with st.spinner("Running the model…"):
        img = preprocess_image(raw, info["img_size"])                 # identical to training
        x = torch.from_numpy(normalize(img))[None]
        probs = predict_proba_ensemble(models, x, tta=conf.get("tta", True))[0]  # same models + TTA as calibration
        pred = int(probs.argmax())
        heat = cam(x, pred)

    q = q_for(conf, method, alpha)
    pset = cp.predict_sets(probs[None], q, method)[0]
    decision = cp.referral_decision(pset)
    grades_in_set = [int(g) for g in np.flatnonzero(pset)]

    # decision badge
    colour = "#1a7f37" if decision == cp.ROUTINE else "#cf222e"
    st.markdown(
        f"<div style='padding:14px 18px;border-radius:10px;background:{colour};color:white;"
        f"font-size:1.35rem;font-weight:600'>{decision}</div>", unsafe_allow_html=True)
    st.write("")

    m1, m2, m3 = st.columns(3)
    m1.metric("Most likely grade", GRADE_NAMES[pred], f"{probs[pred]:.0%} probability", delta_color="off")
    m2.metric("Prediction set", "{" + ", ".join(map(str, grades_in_set)) + "}" if grades_in_set else "∅ (empty)")
    m3.metric(f"Guaranteed coverage ({method})", f"≥ {1 - alpha:.0%}")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Grade probabilities")
        df = pd.DataFrame({"grade": GRADE_NAMES, "probability": probs})
        st.bar_chart(df.set_index("grade"), height=280)
        st.caption(f"Conformal threshold q̂ = {q:.3f}. A grade enters the set when its score ≤ q̂ "
                   f"({'1 − p(grade)' if method == 'LAC' else 'cumulative probability down to that grade'}).")
        with st.expander("Referral rule"):
            st.markdown("- Set = {0} or {1} → **Routine follow-up**\n"
                        "- Set = one grade ≥ 2 → **Refer (referable DR detected)**\n"
                        "- More than one grade, or empty → **Refer (uncertain)**")
    with right:
        st.subheader("Where the model looked (Grad-CAM)")
        a, b = st.columns(2)
        a.image(raw, caption="Original", width="stretch")
        b.image(overlay(img, heat), caption=f"Grad-CAM for grade {pred} ({info['members'][0]['run']})", width="stretch")
        st.image(img, caption="Preprocessed input (crop + Ben Graham)", width=220)


# ---------------------------------------------------------------- page 2
def performance_page():
    st.title("Model performance (held-out test set)")
    mpath = RESULTS / "metrics.json"
    if not mpath.exists():
        st.warning("results/metrics.json not found – unzip export.zip from notebook 03.")
        return
    m = json.loads(mpath.read_text())
    t = m["test"]
    members = m.get("members") or [m.get("final_run", "?")]
    st.caption(f"Ensemble of {len(members)} model(s): {', '.join(members)} · {m['img_size']} px · TTA: {m['tta']}")

    c = st.columns(5)
    c[0].metric("QWK", f"{t['QWK']:.3f}")
    c[1].metric("Accuracy", f"{t['accuracy']:.3f}")
    c[2].metric("Referable sensitivity", f"{t['referable_sensitivity']:.3f}")
    c[3].metric("Referable AUC", f"{t['referable_AUC']:.3f}")
    c[4].metric("ECE", f"{t['ECE']:.3f}")

    st.subheader("APTOS test vs IDRiD external")
    rows = [t] + ([m["idrid"]] if m.get("idrid") else [])
    st.dataframe(pd.DataFrame(rows).drop(columns=["recall_per_grade"], errors="ignore").round(3), width="stretch")

    st.subheader("Conformal prediction on the test set")
    st.dataframe(pd.DataFrame(m["conformal"]).round(3), width="stretch")

    for title, f in [("Confusion matrix, ROC and reliability", "test_metrics.png"),
                     ("Referral rate vs accuracy (α sweep)", "alpha_sweep.png"),
                     ("Grad-CAM examples", "gradcam_examples.png")]:
        if f and (RESULTS / f).exists():
            st.subheader(title)
            st.image(str(RESULTS / f), width="stretch")
    if (RESULTS / "experiments.csv").exists():
        st.subheader("Experiments (validation set)")
        st.dataframe(pd.read_csv(RESULTS / "experiments.csv"), width="stretch")
    if m.get("failure_analysis"):
        st.subheader("Failure analysis")
        st.json(m["failure_analysis"])


if page == "Screen an image":      # a plain if (a bare expression would make Streamlit print "None")
    screen_page()
else:
    performance_page()
