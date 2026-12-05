import argparse
from pathlib import Path
import torch
import torch.nn.functional as F

import config
from data_loader import create_or_load_splits, get_image_loader
from engine import extract_split_features, train_classifier
from evaluation import evaluate_model
from explainability import generate_gradcam
from model import UniMedMultimodalClassifier, load_unimed_clip
from utils import ensure_dirs, load_features, plot_training_curves, save_features, set_seed


def encode_prompts_biomedbert(unimed_model, tokenizer, device=config.DEVICE):
    inputs = tokenizer(
        config.PROMPTS,
        padding="max_length",
        truncation=True,
        max_length=unimed_model.context_length,
        return_tensors="pt",
    )
    with torch.no_grad():
        text_emb = unimed_model.encode_text(inputs["input_ids"].to(device))
        text_emb = F.normalize(text_emb.float(), dim=-1)
    return text_emb


def main():
    parser = argparse.ArgumentParser(description="UniMed-CLIP Colorectal Histopathology Pipeline")
    parser.add_argument("--mode", choices=["extract", "train", "eval", "gradcam", "all"], default="all")
    parser.add_argument("--image", type=str, default=None, help="Sample image path for --mode gradcam")
    args = parser.parse_args()

    set_seed(config.SEED)
    ensure_dirs(config.OUTPUT_DIR, config.CHECKPOINT_DIR, config.FEATURE_DIR, config.FIGURE_DIR)

    split_csv = config.OUTPUT_DIR / "dataset_split.csv"
    text_emb_path = config.CHECKPOINT_DIR / "unimed_text_embeddings.pt"
    best_ckpt_path = config.CHECKPOINT_DIR / "unimed_multimodal_best.pt"

    if args.mode in ("extract", "all"):
        split_df = create_or_load_splits(config.DATASET_DIR, split_csv)
        unimed_model, tokenizer, _ = load_unimed_clip(device=config.DEVICE)
        text_emb = encode_prompts_biomedbert(unimed_model, tokenizer, device=config.DEVICE)
        torch.save({"classes": config.CLASSES, "descriptions": config.PROMPTS, "text_features": text_emb.cpu()}, text_emb_path)

        for split_name in ["train", "validation", "test"]:
            loader = get_image_loader(split_df[split_df["split"] == split_name])
            v, s, y = extract_split_features(loader, unimed_model, text_emb, device=config.DEVICE)
            save_features(config.FEATURE_DIR / f"{split_name}_features.pt", v, s, y)

    if args.mode in ("train", "all"):
        X_tr, y_tr = load_features(config.FEATURE_DIR / "train_features.pt")
        X_va, y_va = load_features(config.FEATURE_DIR / "validation_features.pt")
        model, history, train_time = train_classifier(X_tr, y_tr, X_va, y_va, save_path=best_ckpt_path)
        plot_training_curves(history, config.FIGURE_DIR)
        print(f"Training completed in {train_time:.2f}s. Saved checkpoint to {best_ckpt_path}")

    if args.mode in ("eval", "all"):
        X_te, y_te = load_features(config.FEATURE_DIR / "test_features.pt")
        model = UniMedMultimodalClassifier().to(config.DEVICE)
        state = torch.load(best_ckpt_path, map_location=config.DEVICE, weights_only=True)
        model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        metrics = evaluate_model(model, X_te, y_te, config.FIGURE_DIR, config.OUTPUT_DIR / "test_results.json")
        print("\nTest Metrics:", {k: round(v, 2) for k, v in metrics.items()})

    if args.mode == "gradcam":
        if not args.image:
            raise ValueError("Provide --image /path/to/patch.tif for gradcam mode.")
        unimed_model, _, preprocess = load_unimed_clip(device=config.DEVICE)
        classifier = UniMedMultimodalClassifier().to(config.DEVICE)
        state = torch.load(best_ckpt_path, map_location=config.DEVICE, weights_only=True)
        classifier.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        classifier.eval()
        text_emb = torch.load(text_emb_path, map_location=config.DEVICE, weights_only=True)["text_features"].float()
        pred = generate_gradcam(Path(args.image), unimed_model, classifier, text_emb, preprocess, config.FIGURE_DIR / "gradcam_sample.png")
        print("Grad-CAM saved. Predicted class:", pred)


if __name__ == "__main__":
    main()
