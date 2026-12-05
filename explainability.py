from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import config


class GradCAMWrapper(nn.Module):
    def __init__(self, unimed_model, classifier, text_features: torch.Tensor):
        super().__init__()
        self.unimed_model = unimed_model
        self.classifier = classifier
        self.text_features = text_features

    def forward(self, images: torch.Tensor):
        img_emb = self.unimed_model.encode_image(images)
        img_emb = F.normalize(img_emb.float(), dim=-1)
        sims = img_emb @ self.text_features.T
        nine_logits, _ = self.classifier(img_emb, sims)
        return nine_logits


def vit_reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    # ViT-B/16 output: [197, batch, 768] -> drop CLS token -> [batch, 768, 14, 14]
    tensor = tensor[1:, :, :].permute(1, 2, 0)
    return tensor.reshape(tensor.shape[0], tensor.shape[1], 14, 14)


def generate_gradcam(
    image_path: Path,
    unimed_model,
    classifier,
    text_features: torch.Tensor,
    preprocess,
    save_path: Path,
):
    device = config.DEVICE
    original_image = Image.open(image_path).convert("RGB")
    input_tensor = preprocess(original_image).unsqueeze(0).to(device)

    cam_model = GradCAMWrapper(unimed_model, classifier, text_features).to(device).eval()
    with torch.no_grad():
        logits = cam_model(input_tensor)
        pred_idx = int(torch.argmax(logits, dim=1).item())

    target_layers = [unimed_model.visual.transformer.resblocks[-1].ln_1]
    cam = GradCAM(model=cam_model, target_layers=target_layers, reshape_transform=vit_reshape_transform)
    heatmap = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(pred_idx)])[0]
    cam.activations_and_grads.release()

    rgb = np.array(original_image.resize((config.IMG_SIZE, config.IMG_SIZE))).astype(np.float32) / 255.0
    overlay = show_cam_on_image(rgb, heatmap, use_rgb=True)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(rgb)
    plt.title("Original Histopathology Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(overlay)
    plt.title(f"Grad-CAM: {config.CLASSES[pred_idx]}")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return config.CLASSES[pred_idx]
