import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

import config


def load_unimed_clip(repo_path: str = "./UniMed-CLIP", device=config.DEVICE):
    """Clones/loads the official mbzuai-oryx/UniMed-CLIP backbone with PyTorch 2.6+ compatibility."""
    repo_dir = Path(repo_path)
    repo_src = str(repo_dir / "src")

    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/mbzuai-oryx/UniMed-CLIP.git", str(repo_dir)],
            check=True,
        )

    if repo_src not in sys.path:
        sys.path.insert(0, repo_src)

    # Ensure the official repo's open_clip is imported instead of site-packages
    for key in list(sys.modules.keys()):
        if key == "open_clip" or key.startswith("open_clip."):
            del sys.modules[key]

    import open_clip.factory as factory

    # Patch torch.load for PyTorch 2.6+ compatibility on trusted checkpoint
    original_load = torch.load
    factory.torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, "weights_only": False})

    ckpt_path = hf_hub_download(repo_id=config.UNIMED_REPO_ID, filename=config.UNIMED_FILENAME)

    unimed_model, _, preprocess = factory.create_model_and_transforms(
        config.VISION_ARCH,
        ckpt_path,
        precision="amp" if device.type == "cuda" else "fp32",
        device=str(device),
        force_quick_gelu=True,
        pretrained_image=False,
        mean=config.CLIP_MEAN,
        std=config.CLIP_STD,
        inmem=True,
        text_encoder_name=config.TEXT_ENCODER_NAME,
    )
    unimed_model.eval()
    for param in unimed_model.parameters():
        param.requires_grad = False

    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_ENCODER_NAME)
    return unimed_model, tokenizer, preprocess


class UniMedMultimodalClassifier(nn.Module):
    """Supervised dual-head MLP for 9-class tissue and binary TUM-vs-Other classification."""

    def __init__(self, image_dim: int = config.VISUAL_DIM, text_dim: int = config.SIM_DIM):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(image_dim + text_dim, config.HIDDEN_DIM_1),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT_1),
            nn.Linear(config.HIDDEN_DIM_1, config.HIDDEN_DIM_2),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT_2),
        )
        self.nine_class_head = nn.Linear(config.HIDDEN_DIM_2, len(config.CLASSES))
        self.binary_head = nn.Linear(config.HIDDEN_DIM_2, 2)

    def forward(self, image_features: torch.Tensor, text_similarities: torch.Tensor):
        fused = torch.cat([image_features, text_similarities], dim=1)
        shared = self.fusion(fused)
        return self.nine_class_head(shared), self.binary_head(shared)
