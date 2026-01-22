import torch
import numpy as np

def compute_class_weights_from_imagefolder(dataset, device):


    targets = [label for _, label in dataset.samples]

    num_classes = len(dataset.classes)

    class_counts = np.bincount(targets, minlength=num_classes)

    total = class_counts.sum()

    # Inverse frequency weighting
    weights = total / (num_classes * class_counts)

    weights = torch.tensor(weights, dtype=torch.float32).to(device)

    return weights, class_counts
