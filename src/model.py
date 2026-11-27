"""
model.py - build the CNN, load saved weights, and run (TTA) inference.

model_config.json (written by notebook 02) looks like:
    {"model_name": "efficientnet_b3.ra2_in1k", "img_size": 384, "num_classes": 5, "timm_version": "..."}
"""
import json

import numpy as np
import timm
import torch

GRADE_NAMES = ["0 - No DR", "1 - Mild", "2 - Moderate", "3 - Severe", "4 - Proliferative"]


def build_model(model_name: str, num_classes: int = 5, pretrained: bool = True,
                drop_rate: float = 0.3) -> torch.nn.Module:
    """ImageNet-pretrained backbone from timm with a fresh 5-class head."""
    return timm.create_model(model_name, pretrained=pretrained,
                             num_classes=num_classes, drop_rate=drop_rate)


def load_model(weights_path: str, config_path: str, device: str = "cpu"):
    """Load the trained network for inference. Returns (model, config dict)."""
    with open(config_path) as f:
        cfg = json.load(f)
    model = build_model(cfg["model_name"], cfg.get("num_classes", 5), pretrained=False)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, cfg


def tta_views(x: torch.Tensor):
    """4 flip views of a batch (the retina has no 'up'): identity, h-flip, v-flip, both."""
    return [x, torch.flip(x, dims=[3]), torch.flip(x, dims=[2]), torch.flip(x, dims=[2, 3])]


@torch.no_grad()
def predict_proba(model, x: torch.Tensor, tta: bool = True) -> np.ndarray:
    """x: (B,3,H,W) normalised tensor already on the model's device. Returns (B,5) softmax."""
    views = tta_views(x) if tta else [x]
    probs = torch.stack([torch.softmax(model(v).float(), dim=1) for v in views]).mean(0)
    return probs.cpu().numpy()


# ---------------------------------------------------------------- ensemble
# models/ensemble.json (written by notebook 03):
#   {"img_size": 384, "members": [{"run": "b3_cw_384_v3", "weights": "b3_cw_384_v3.pth",
#                                  "config": "b3_cw_384_v3.json"}, ...]}
# The first member is the best single model; Grad-CAM is computed on it.

def load_ensemble(models_dir, device: str = "cpu"):
    """Load every member listed in ensemble.json. Falls back to a single best_model.pth.
    Returns (list of models, info dict with 'img_size' and 'members')."""
    from pathlib import Path
    models_dir = Path(models_dir)
    spec_path = models_dir / "ensemble.json"
    if not spec_path.exists():                       # single-model export
        model, cfg = load_model(models_dir / "best_model.pth", models_dir / "model_config.json", device)
        return [model], {"img_size": cfg["img_size"], "members": [{"run": "best_model", **cfg}]}
    spec = json.loads(spec_path.read_text())
    models = []
    for m in spec["members"]:
        model, cfg = load_model(models_dir / m["weights"], models_dir / m["config"], device)
        assert cfg["img_size"] == spec["img_size"], "all ensemble members must use the same input size"
        models.append(model)
    return models, spec


@torch.no_grad()
def predict_proba_ensemble(models, x: torch.Tensor, tta: bool = True) -> np.ndarray:
    """Average of the members' (TTA) softmax outputs. Returns (B,5)."""
    return np.mean([predict_proba(m, x, tta) for m in models], axis=0)
