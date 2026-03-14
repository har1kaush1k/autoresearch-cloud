"""Baseline IMDB sentiment classification — the agent modifies this file.

Trains a bidirectional LSTM on IMDB within a fixed time budget.
Prints a structured output block with the metric and metadata.
"""

import time

import torch
import torch.nn as nn

from prepare import TIME_BUDGET, METRIC_NAME, VOCAB_SIZE, make_dataloader, evaluate

# === Hyperparameters (agent experiments with these) ===
EMBEDDING_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.3
LEARNING_RATE = 1e-3
BATCH_SIZE = 64


class LSTMClassifier(nn.Module):
    """Bidirectional LSTM with mean pooling for binary classification."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        embed_dim: int = EMBEDDING_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != 0).float()  # (batch, seq_len)
        embedded = self.dropout(self.embedding(x))
        output, _ = self.lstm(embedded)  # (batch, seq_len, hidden*2)
        # Mean pooling over non-padded tokens
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1)  # (batch, 1)
        pooled = (output * mask.unsqueeze(-1)).sum(dim=1) / lengths  # (batch, hidden*2)
        return self.classifier(self.dropout(pooled))


def train() -> None:
    device = "cuda"
    model = LSTMClassifier().to(device)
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
        for ids, labels in train_loader:
            if time.time() - start >= TIME_BUDGET:
                break
            ids, labels = ids.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(ids)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        epoch += 1

        current_vram = torch.cuda.max_memory_allocated() / 1e9
        peak_vram = max(peak_vram, current_vram)

    training_seconds = time.time() - start
    accuracy = evaluate(model, device)

    # Save checkpoint to Modal volume
    torch.save(model.state_dict(), "/models/best.pt")

    print("---")
    print(f"{METRIC_NAME}: {accuracy:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"peak_vram_gb: {peak_vram:.2f}")
    print(f"num_params_M: {num_params:.2f}")


if __name__ == "__main__":
    train()
