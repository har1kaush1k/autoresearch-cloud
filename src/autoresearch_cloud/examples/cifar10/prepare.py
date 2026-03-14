"""Data preparation and evaluation for CIFAR-10 image classification.

Downloads CIFAR-10 to the Modal volume and provides:
- Train/test dataloaders with standard augmentation
- Evaluation function (test accuracy)

This file is IMMUTABLE during the experiment loop.
"""

import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_DIR = "/data/cifar10"
TIME_BUDGET = 120  # seconds
METRIC_NAME = "test_accuracy"

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def prepare_data() -> None:
    """One-time: download CIFAR-10 to Modal volume."""
    os.makedirs(DATA_DIR, exist_ok=True)
    datasets.CIFAR10(root=DATA_DIR, train=True, download=True)
    datasets.CIFAR10(root=DATA_DIR, train=False, download=True)
    print(f"CIFAR-10 downloaded to {DATA_DIR}")


def make_dataloader(split: str, batch_size: int = 128, augment: bool = True) -> DataLoader:
    """Returns a DataLoader for the given split ('train' or 'test')."""
    is_train = split == "train"

    if is_train and augment:
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])

    dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=is_train,
        download=False,
        transform=transform,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=2,
        pin_memory=True,
    )


@torch.no_grad()
def evaluate_accuracy(model: torch.nn.Module, device: str = "cuda") -> float:
    """THE GROUND TRUTH METRIC. DO NOT MODIFY.

    Returns test accuracy as a float in [0, 1].
    """
    model.eval()
    loader = make_dataloader("test", batch_size=256, augment=False)
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return correct / total


if __name__ == "__main__":
    prepare_data()
