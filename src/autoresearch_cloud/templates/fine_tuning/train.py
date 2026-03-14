"""Baseline CIFAR-10 training script — the agent modifies this file.

Trains a simple CNN on CIFAR-10 within a fixed time budget.
Prints a structured output block with the metric and metadata.
"""

import time

import torch
import torch.nn as nn

from prepare import TIME_BUDGET, METRIC_NAME, make_dataloader, evaluate_accuracy

# === Hyperparameters (agent experiments with these) ===
LEARNING_RATE = 0.1
BATCH_SIZE = 128
WEIGHT_DECAY = 5e-4


class SimpleCNN(nn.Module):
    """3 conv blocks, 64 -> 128 -> 256 channels, BatchNorm, MaxPool, AdaptiveAvgPool."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 3 -> 64
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2: 64 -> 128
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 3: 128 -> 256
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def train() -> None:
    device = "cuda"
    model = SimpleCNN().to(device)
    num_params = sum(p.numel() for p in model.parameters()) / 1e6

    train_loader = make_dataloader("train", batch_size=BATCH_SIZE)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=0.9,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    criterion = nn.CrossEntropyLoss()

    start = time.time()
    epoch = 0
    peak_vram = 0.0

    while True:
        elapsed = time.time() - start
        if elapsed >= TIME_BUDGET:
            break

        model.train()
        for images, labels in train_loader:
            if time.time() - start >= TIME_BUDGET:
                break
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        scheduler.step()
        epoch += 1

        current_vram = torch.cuda.max_memory_allocated() / 1e9
        peak_vram = max(peak_vram, current_vram)

    training_seconds = time.time() - start
    accuracy = evaluate_accuracy(model, device)

    # Save checkpoint to Modal volume
    torch.save(model.state_dict(), "/models/best.pt")

    print("---")
    print(f"{METRIC_NAME}: {accuracy:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"peak_vram_gb: {peak_vram:.2f}")
    print(f"num_params_M: {num_params:.2f}")


if __name__ == "__main__":
    train()
