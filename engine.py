import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score
from tqdm import tqdm

import config
from model import UniMedMultimodalClassifier
from utils import set_seed


@torch.no_grad()
def extract_split_features(loader, unimed_model, text_emb: torch.Tensor, device=config.DEVICE):
    vis_list, sim_list, lbl_list = [], [], []
    use_amp = device.type == "cuda"
    for imgs, labels in tqdm(loader, desc="Extracting UniMed-CLIP features"):
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            v = unimed_model.encode_image(imgs)
            v = v / v.norm(dim=-1, keepdim=True)
            s = v @ text_emb.to(v.dtype).T
        vis_list.append(v.float().cpu().numpy())
        sim_list.append(s.float().cpu().numpy())
        lbl_list.append(labels.numpy())
    return np.vstack(vis_list), np.vstack(sim_list), np.concatenate(lbl_list)


def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    save_path: Path = None,
    epochs: int = config.EPOCHS,
    batch_size: int = config.TRAIN_BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
    wd: float = config.WEIGHT_DECAY,
    seed: int = config.SEED,
):
    set_seed(seed)
    device = config.DEVICE
    y2_train = (y_train == config.TUM_IDX).astype(np.int64)
    y2_val = (y_val == config.TUM_IDX).astype(np.int64)

    counts9 = np.bincount(y_train, minlength=len(config.CLASSES))
    weights9 = torch.tensor(len(y_train) / (len(config.CLASSES) * counts9), dtype=torch.float32, device=device)

    counts2 = np.bincount(y2_train, minlength=2)
    weights2 = torch.tensor(len(y2_train) / (2.0 * counts2), dtype=torch.float32, device=device)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
            torch.tensor(y2_train, dtype=torch.long),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    model = UniMedMultimodalClassifier().to(device)
    criterion9 = nn.CrossEntropyLoss(weight=weights9)
    criterion2 = nn.CrossEntropyLoss(weight=weights2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    X_val_img = torch.tensor(X_val[:, :config.VISUAL_DIM], dtype=torch.float32, device=device)
    X_val_sim = torch.tensor(X_val[:, config.VISUAL_DIM:], dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.long, device=device)
    y2_val_t = torch.tensor(y2_val, dtype=torch.long, device=device)

    best_val_f1 = -1.0
    best_state = None
    history = {"train_loss": [], "val_loss": [], "val_avg_f1": []}
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, y9b, y2b in train_loader:
            xb, y9b, y2b = xb.to(device), y9b.to(device), y2b.to(device)
            optimizer.zero_grad()
            o9, o2 = model(xb[:, :config.VISUAL_DIM], xb[:, config.VISUAL_DIM:])
            loss = criterion9(o9, y9b) + criterion2(o2, y2b)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(X_train)

        model.eval()
        with torch.no_grad():
            vo9, vo2 = model(X_val_img, X_val_sim)
            val_loss = (criterion9(vo9, y_val_t) + criterion2(vo2, y2_val_t)).item()
            vp9 = torch.argmax(vo9, dim=1).cpu().numpy()
            vp2 = torch.argmax(vo2, dim=1).cpu().numpy()
            val_avg_f1 = 0.5 * (f1_score(y_val, vp9, average="macro") + f1_score(y2_val, vp2, average="macro"))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_avg_f1"].append(val_avg_f1)

        if val_avg_f1 > best_val_f1:
            best_val_f1 = val_avg_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_time = round(time.time() - t0, 2)
    model.load_state_dict(best_state)
    if save_path is not None:
        torch.save({"model_state_dict": best_state}, save_path)

    return model, history, train_time
