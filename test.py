import yaml
from pathlib import Path
from typing import List, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_curve,
    auc,
)

from data.transforms import get_val_transforms
from models.efficientnet import build_efficientnet


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configs" / "train.yaml"


CLASS_NAMES = ["Bad", "Usable", "Good"]


def plot_multiclass_roc(y_true, y_probs):
    plt.figure(figsize=(7, 6))

    for i, name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_true == i, y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Multiclass ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()


def evaluate_test(model, loader, criterion, device) -> Dict:

    model.eval()

    preds = []
    targets_all = []
    probs_all = []

    loss_sum = 0.0
    num_samples = 0

    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc="Test", leave=False):
            inputs = inputs.to(device)
            targets = targets.to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                probs = torch.softmax(outputs, dim=1)

            batch_size = inputs.size(0)
            loss_sum += loss.item() * batch_size
            num_samples += batch_size

            preds.extend(outputs.argmax(1).cpu().tolist())
            targets_all.extend(targets.cpu().tolist())
            probs_all.extend(probs.cpu().tolist())

    metrics = {
        "loss": loss_sum / max(1, num_samples),
        "accuracy": accuracy_score(targets_all, preds),
        "f1": f1_score(targets_all, preds, average="macro", zero_division=0),
        "precision": precision_score(targets_all, preds, average="macro", zero_division=0),
        "recall": recall_score(targets_all, preds, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(targets_all, preds),
        "y_true": np.array(targets_all),
        "y_probs": np.array(probs_all),
    }

    return metrics


def main():
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    test_dataset = ImageFolder(
        root=cfg["paths"]["test_dir"],
        transform=get_val_transforms(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )

    print(f"📊 Test samples: {len(test_dataset)}")

    model = build_efficientnet(num_classes=cfg["num_classes"])
    model.to(device)

    weights_dir = Path(cfg["paths"]["output_dir"])
    best_ckpt = weights_dir / "BEST.pt"

    assert best_ckpt.exists(), f"BEST.pt not found in {weights_dir}"

    model.load_state_dict(
        torch.load(best_ckpt, map_location=device)
    )
    print(f"✅ Loaded weights: {best_ckpt}")

    criterion = nn.CrossEntropyLoss()

    metrics = evaluate_test(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )

    print("\n===== TEST RESULTS =====")
    print(f"Loss      : {metrics['loss']:.4f}")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"F1-score  : {metrics['f1']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])

    plot_multiclass_roc(metrics["y_true"], metrics["y_probs"])


if __name__ == "__main__":
    main()
