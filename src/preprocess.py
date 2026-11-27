"""
preprocess.py - the ONE preprocessing pipeline used in training, evaluation and the app.

Pipeline (RGB uint8 in -> RGB uint8 out):
    1. crop_black_border : remove the black frame around the circular retina
    2. pad_to_square     : keep the retina round (no stretching) before resizing
    3. resize            : to IMG_SIZE x IMG_SIZE (384 by default)
    4. retina_mask       : the real field of view (works for flat-cut tops/bottoms and camera notches)
    5. fill_outside      : background := mean retina colour, so the blur below has no black edge
    6. ben_graham        : img = 4*img - 4*GaussianBlur(img, sigma) + 128  (lesions pop out)
    7. apply_mask        : neutral grey outside the (slightly eroded) retina -> no bright edge ring
Then, only when feeding the network:
    8. normalize         : ImageNet mean/std, HWC uint8 -> CHW float32

If you change anything here you MUST re-run notebook 01 (the cache) and retrain,
otherwise the app and the model will see different images.
"""
import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def crop_black_border(img: np.ndarray, tol: int = 7) -> np.ndarray:
    """Crop to the bounding box of pixels brighter than `tol` (the retina)."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if mask.sum() < 0.05 * mask.size:  # almost black image: don't crop it away
        return img
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def pad_to_square(img: np.ndarray) -> np.ndarray:
    """Pad with black so the image is square and the retina stays circular."""
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def ben_graham(img: np.ndarray, sigma: float) -> np.ndarray:
    """Ben Graham (Kaggle DR 2015 winner) local-contrast enhancement."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 4, blur, -4, 128)


def retina_mask(img: np.ndarray, tol: int = 10) -> np.ndarray:
    """uint8 mask (1 = retina) of the real field of view, incl. flat-cut tops/bottoms and the notch."""
    m = (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > tol).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, img.shape[0] // 40) | 1,) * 2)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)          # close small dark holes inside the retina


def fill_outside(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Paint the background with the mean retina colour so Ben Graham's blur doesn't 'see' a black edge
    (that black edge is what creates the bright ring artefact)."""
    out = img.copy()
    if mask.any():
        out[mask == 0] = img[mask == 1].mean(axis=0).astype(np.uint8)
    return out


def apply_mask(img: np.ndarray, mask: np.ndarray, erode_frac: float = 0.04) -> np.ndarray:
    """Neutral grey (128) outside the retina, with a slightly eroded mask to drop the last edge pixels."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(img.shape[0] * erode_frac)) | 1,) * 2)
    m = cv2.erode(mask, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)   # image edge counts as background
    out = img.copy()
    out[m == 0] = 128
    return out


def preprocess_image(img_rgb: np.ndarray, size: int = 384) -> np.ndarray:
    """Raw RGB uint8 fundus photo -> preprocessed RGB uint8 (size x size)."""
    img = crop_black_border(img_rgb)
    img = pad_to_square(img)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    mask = retina_mask(img)
    img = fill_outside(img, mask)
    img = ben_graham(img, sigma=10.0 * size / 384)  # sigma=10 at 384 px, scaled for 512
    return apply_mask(img, mask)


def normalize(img_rgb_uint8: np.ndarray) -> np.ndarray:
    """HWC uint8 -> CHW float32 normalised with ImageNet statistics."""
    x = img_rgb_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def read_rgb(path: str) -> np.ndarray:
    """Read any image file as RGB uint8."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def quality_stats(img_rgb: np.ndarray) -> dict:
    """Simple image-quality numbers on the RAW photo (used for EDA + failure analysis).
    brightness: mean grey level inside the retina; sharpness: variance of the Laplacian."""
    small = cv2.resize(crop_black_border(img_rgb), (512, 512), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    inside = gray > 7
    brightness = float(gray[inside].mean()) if inside.any() else 0.0
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {"brightness": brightness, "sharpness": sharpness}
