"""
gradcam.py - minimal Grad-CAM written with PyTorch hooks.

We implement it ourselves (~40 lines) instead of `pip install grad-cam` because that
package pulls in full opencv-python, which breaks on Streamlit Community Cloud (libGL).
The maths is the standard one (Selvaraju et al., 2017):
    weights_k = mean over (h,w) of d(score_class)/d(A_k)
    cam       = ReLU( sum_k weights_k * A_k ), upsampled and scaled to [0,1]
"""
import cv2
import numpy as np
import torch


def get_target_layer(model: torch.nn.Module) -> torch.nn.Module:
    """Last convolutional feature block for the timm models we use."""
    if hasattr(model, "conv_head") and hasattr(model, "bn2"):   # EfficientNet family
        return model.bn2
    if hasattr(model, "layer4"):                                # ResNet family
        return model.layer4
    if hasattr(model, "stages"):                                # ConvNeXt / others
        return model.stages[-1]
    raise ValueError("Unknown architecture: pick the target layer by hand")


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module = None):
        self.model = model.eval()
        self.layer = target_layer or get_target_layer(model)
        self.acts = None
        self.grads = None
        self.layer.register_forward_hook(self._save)

    def _save(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x: torch.Tensor, class_idx: int = None) -> np.ndarray:
        """x: (1,3,H,W). Returns a (H,W) heatmap in [0,1] for `class_idx` (default: top class)."""
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(1))
            self.model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)                  # (1,C,1,1)
        cam = torch.relu((w * self.acts).sum(1))[0].detach().float().cpu().numpy()
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
        cam -= cam.min()
        return cam / (cam.max() + 1e-8)


def overlay(img_rgb_uint8: np.ndarray, cam: np.ndarray, weight: float = 0.45) -> np.ndarray:
    """Blend a JET heatmap over the image. Both must have the same H,W."""
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - weight) * img_rgb_uint8 + weight * heat)
