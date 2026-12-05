import random
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def save_features(path: Path, image_features: np.ndarray, text_similarities: np.ndarray, labels: np.ndarray) -> None:
    torch.save(
        {
            "image_features": torch.tensor(image_features, dtype=torch.float32),
            "text_similarities": torch.tensor(text_similarities, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long),
        },
        path,
    )


def load_features(path: Path):
    data = torch.load(path, map_location="cpu", weights_only=False)
    v = data["image_features"].numpy()
    s = data["text_similarities"].numpy()
    y = data["labels"].numpy()
    X_fused = np.concatenate([v, s], axis=1).astype(np.float32)
    return X_fused, y.astype(np.int64)


def plot_training_curves(history: dict, save_dir: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / "training_validation_loss_graph.png", dpi=300)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: list, title: str, save_path: Path) -> None:
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
