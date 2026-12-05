from pathlib import Path
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import config


def get_preprocess_transform():
    return transforms.Compose([
        transforms.Resize(config.IMG_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(config.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.CLIP_MEAN, std=config.CLIP_STD),
    ])


def create_or_load_splits(dataset_dir: Path, split_csv: Path) -> pd.DataFrame:
    if split_csv.exists():
        return pd.read_csv(split_csv)

    records = []
    for label, class_name in enumerate(config.CLASSES):
        class_dir = dataset_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        for img_path in class_dir.iterdir():
            if img_path.is_file():
                records.append({"image_path": str(img_path), "class_name": class_name, "label": label})

    df = pd.DataFrame(records)
    train_df, temp_df = train_test_split(
        df, test_size=(1.0 - config.TRAIN_RATIO), stratify=df["label"], random_state=config.SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=config.SEED
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="validation")
    test_df = test_df.assign(split="test")

    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    full_df.to_csv(split_csv, index=False)
    return full_df


class HistopathologyDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.paths = df["image_path"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform or get_preprocess_transform()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


def get_image_loader(df: pd.DataFrame, batch_size: int = config.EXTRACT_BATCH_SIZE, num_workers: int = 2) -> DataLoader:
    ds = HistopathologyDataset(df)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(config.DEVICE.type == "cuda"))
