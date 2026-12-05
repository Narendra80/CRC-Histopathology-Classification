from pathlib import Path
import torch

# Paths (update DATASET_DIR to your local NCT-CRC-HE-100K folder)
DATASET_DIR = Path("./data/NCT-CRC")
OUTPUT_DIR = Path("./outputs")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
FEATURE_DIR = OUTPUT_DIR / "features"
FIGURE_DIR = OUTPUT_DIR / "figures"

# Hardware & reproducibility
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

# Dataset & classes
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
TUM_IDX = CLASSES.index("TUM")
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Exact 9 tissue prompts
PROMPTS = [
    "Histopathology image of adipose tissue.",
    "Histopathology image showing background tissue.",
    "Histopathology image showing tissue debris.",
    "Histopathology image showing lymphocyte-rich tissue.",
    "Histopathology image showing mucus-producing tissue.",
    "Histopathology image showing muscle tissue.",
    "Histopathology image showing normal colonic mucosa.",
    "Histopathology image showing stromal tissue.",
    "Histopathology image showing colorectal tumor tissue.",
]

# UniMed-CLIP preprocessing
IMG_SIZE = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# UniMed-CLIP backbone
UNIMED_REPO_ID = "UzairK/unimed-clip-vit-b16"
UNIMED_FILENAME = "unimed-clip-vit-b16.pt"
VISION_ARCH = "ViT-B-16-quickgelu"
TEXT_ENCODER_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"

# Dual-Head MLP hyperparameters
VISUAL_DIM = 512
SIM_DIM = len(CLASSES)
FUSED_DIM = VISUAL_DIM + SIM_DIM  # 521
HIDDEN_DIM_1 = 256
HIDDEN_DIM_2 = 128
DROPOUT_1 = 0.3
DROPOUT_2 = 0.2

# Optimization
EXTRACT_BATCH_SIZE = 128
TRAIN_BATCH_SIZE = 512
EPOCHS = 20
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
