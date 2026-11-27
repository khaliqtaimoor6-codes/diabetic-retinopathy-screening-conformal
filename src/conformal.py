"""
conformal.py - split conformal prediction (LAC and APS) + the referral rule.

Idea: on a held-out CALIBRATION set (never used for training/tuning) we measure how
"surprised" the model is by the true grade (the non-conformity score). The (1-alpha)
quantile of those scores, q_hat, becomes a threshold. For a new image we return every
grade whose score is <= q_hat. Guarantee: P(true grade in set) >= 1 - alpha, as long as
new images are exchangeable with the calibration images.
"""
import numpy as np


# ---------- the threshold ----------
def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """q_hat = the ceil((n+1)(1-alpha))/n empirical quantile of the calibration scores."""
    n = len(scores)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    if q_level > 1:          # too few calibration points for this alpha -> include everything
        return float("inf")
    return float(np.quantile(scores, q_level, method="higher"))


# ---------- LAC (Least Ambiguous set-valued Classifier) ----------
def lac_scores(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """score = 1 - p(true grade)."""
    return 1.0 - probs[np.arange(len(labels)), labels]


def lac_sets(probs: np.ndarray, q_hat: float) -> np.ndarray:
    """Boolean (N,5) mask: grade k is in the set if 1 - p_k <= q_hat."""
    return (1.0 - probs) <= q_hat


# ---------- APS (Adaptive Prediction Sets, non-randomised) ----------
def _aps_cum(probs: np.ndarray) -> np.ndarray:
    """For each grade k: total probability of all grades at least as likely as k (incl. k)."""
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum_sorted = np.cumsum(sorted_p, axis=1)
    cum = np.empty_like(probs)
    np.put_along_axis(cum, order, cum_sorted, axis=1)
    return cum


def aps_scores(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return _aps_cum(probs)[np.arange(len(labels)), labels]


def aps_sets(probs: np.ndarray, q_hat: float) -> np.ndarray:
    return _aps_cum(probs) <= q_hat


METHODS = {"LAC": (lac_scores, lac_sets), "APS": (aps_scores, aps_sets)}


def calibrate(probs_cal: np.ndarray, y_cal: np.ndarray, alpha: float, method: str = "LAC") -> float:
    score_fn, _ = METHODS[method]
    return conformal_quantile(score_fn(probs_cal, y_cal), alpha)


def predict_sets(probs: np.ndarray, q_hat: float, method: str = "LAC") -> np.ndarray:
    _, set_fn = METHODS[method]
    return set_fn(probs, q_hat)


# ---------- referral rule ----------
ROUTINE = "Routine follow-up"
REFER_DR = "Refer (referable DR detected)"
REFER_UNCERTAIN = "Refer (uncertain)"


def referral_decision(pred_set_row: np.ndarray) -> str:
    """pred_set_row: boolean mask of length 5 for ONE image."""
    grades = np.flatnonzero(pred_set_row)
    if len(grades) != 1:              # empty or more than one grade -> not sure -> refer
        return REFER_UNCERTAIN
    return ROUTINE if grades[0] <= 1 else REFER_DR


# ---------- evaluation helpers ----------
def set_metrics(sets: np.ndarray, y: np.ndarray, probs: np.ndarray) -> dict:
    """Coverage, set size, referral rate and accuracy on the auto-handled (singleton) cases."""
    sizes = sets.sum(1)
    single = sizes == 1
    covered = sets[np.arange(len(y)), y]
    decisions = np.array([referral_decision(s) for s in sets])
    refer = decisions != ROUTINE
    referable = y >= 2
    auto_acc = float((probs[single].argmax(1) == y[single]).mean()) if single.any() else float("nan")
    return {
        "coverage": float(covered.mean()),
        "avg_set_size": float(sizes.mean()),
        "singleton_rate": float(single.mean()),
        "empty_rate": float((sizes == 0).mean()),
        "auto_handled_rate": float(single.mean()),      # singletons get a confident grade
        "accuracy_on_auto_handled": auto_acc,
        "referral_rate": float(refer.mean()),
        "system_referable_sensitivity": float(refer[referable].mean()) if referable.any() else float("nan"),
        "routine_rate": float((~refer).mean()),
        "missed_referable_in_routine": int((~refer & referable).sum()),
    }
