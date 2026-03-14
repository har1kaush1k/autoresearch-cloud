"""Custom training script — the agent modifies this file.

Trains a small MLP on dummy data as a minimal working baseline.
Replace the model and training loop with your own.
"""

import time

import torch
import torch.nn as nn

from prepare import TIME_BUDGET, METRIC_NAME, INPUT_DIM, NUM_CLASSES, make_dataloader, evaluate

# === Hyperparameters (agent experiments with these) ===
HIDDEN_DIM = 64
LEARNING_RATE = 1e-3
BATCH_SIZE = 32


class SimpleMLP(nn.Module):
    """Two-layer MLP baseline."""

    def __init__(self, input_dim: int = INPUT_DIM, hidden_dim: int = HIDDEN_DIM, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train() -> None:
    device = "cuda"
    model = SimpleMLP().to(device)
    num_params = sum(p.numel() for p in model.parameters()) / 1e6

    train_loader = make_dataloader("train", batch_size=BATCH_SIZE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    start = time.time()
    epoch = 0
    peak_vram = 0.0

    while True:
        elapsed = time.time() - start
        if elapsed >= TIME_BUDGET:
            break

        model.train()
        for X, y in train_loader:
            if time.time() - start >= TIME_BUDGET:
                break
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

        epoch += 1

        current_vram = torch.cuda.max_memory_allocated() / 1e9
        peak_vram = max(peak_vram, current_vram)

    training_seconds = time.time() - start
    result = evaluate(model, device)

    # Save checkpoint to Modal volume
    torch.save(model.state_dict(), "/models/best.pt")

    print("---")
    print(f"{METRIC_NAME}: {result:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"peak_vram_gb: {peak_vram:.2f}")
    print(f"num_params_M: {num_params:.2f}")


if __name__ == "__main__":
    train()
