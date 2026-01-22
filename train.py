import yaml
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from data.datasets import build_datasets
from data.transforms import get_train_transforms, get_val_transforms
from models.efficientnet import build_efficientnet
from engine.train import train_one_epoch
from engine.eval import evaluate


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configs" / "train.yaml"


def compute_class_weights(labels, num_classes, device):
    counts = np.bincount(labels, minlength=num_classes)
    total = counts.sum()

    counts = np.clip(counts, 1, None)

    weights = total / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def main():
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # -----------------------------
    # DATASET (TRAIN / VAL / TEST)
    # -----------------------------
    train_ds, val_ds, test_ds = build_datasets(
        train_dir=cfg["paths"]["train_dir"],
        test_dir=cfg["paths"]["test_dir"],
        val_split=cfg["val_split"],
        seed=cfg["seed"],
        train_transform=get_train_transforms(),
        val_transform=get_val_transforms(),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )

    # -----------------------------
    # MODEL
    # -----------------------------
    model = build_efficientnet(num_classes=cfg["num_classes"])
    model.to(device)

    # -----------------------------
    # LOSS + CLASS WEIGHTS
    # -----------------------------
    if cfg.get("use_class_weights", False):
        train_labels = [train_ds.dataset.targets[i] for i in train_ds.indices]
        weights = compute_class_weights(train_labels, cfg["num_classes"], device)

        print("\n⚖️ Using class weights:", weights.detach().cpu().numpy())
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"])
    scaler = GradScaler()

    # -----------------------------
    # TRAINING LOOP WITH VALIDATION
    # -----------------------------
    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    patience = cfg.get("early_stopping", {}).get("patience", 5)
    epochs_no_improve = 0

    for epoch in range(1, cfg["epochs"] + 1):
        print(f"\n===== EPOCH {epoch}/{cfg['epochs']} =====")

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
        )

        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        print("Train:", train_metrics)
        print("Val  :", {k: v for k, v in val_metrics.items() if k != "confusion_matrix"})
        print("Confusion Matrix:\n", val_metrics["confusion_matrix"])

        ckpt_path = output_dir / f"epoch_{epoch:02d}_valF1_{val_metrics['f1']:.4f}.pt"
        torch.save(model.state_dict(), ckpt_path)

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            epochs_no_improve = 0
            torch.save(model.state_dict(), output_dir / "BEST.pt")
            print(f"🔥 New BEST model saved (F1={best_f1:.4f})")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print("🛑 Early stopping triggered")
            break

    print("\n🎉 Training complete")
    print(f"🏆 Best Validation F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
