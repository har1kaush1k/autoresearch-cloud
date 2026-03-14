"""Data preparation and evaluation for IMDB sentiment classification.

Downloads the IMDB dataset to the Modal volume and provides:
- Train/test dataloaders with text tokenization
- Evaluation function (test accuracy)

This file is IMMUTABLE during the experiment loop.
"""

import json
import os
import re

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

DATA_DIR = "/data/sentiment"
TIME_BUDGET = 120  # seconds
METRIC_NAME = "test_accuracy"

VOCAB_SIZE = 20000
MAX_LENGTH = 256


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)  # strip HTML breaks
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def prepare_data() -> None:
    """One-time: download IMDB and build vocabulary on the Modal volume."""
    from datasets import load_dataset

    os.makedirs(DATA_DIR, exist_ok=True)

    ds = load_dataset("imdb")

    # Build vocabulary from training set
    word_counts: dict[str, int] = {}
    for example in ds["train"]:
        for word in _tokenize(example["text"]):
            word_counts[word] = word_counts.get(word, 0) + 1

    # Keep top VOCAB_SIZE words; reserve 0=pad, 1=unk
    sorted_words = sorted(word_counts, key=word_counts.get, reverse=True)[:VOCAB_SIZE - 2]
    vocab = {"<pad>": 0, "<unk>": 1}
    for i, w in enumerate(sorted_words, start=2):
        vocab[w] = i

    with open(os.path.join(DATA_DIR, "vocab.json"), "w") as f:
        json.dump(vocab, f)

    # Save tokenized + encoded splits
    for split_name in ("train", "test"):
        encoded = []
        for example in ds[split_name]:
            tokens = _tokenize(example["text"])[:MAX_LENGTH]
            ids = [vocab.get(t, 1) for t in tokens]
            encoded.append({"ids": ids, "label": example["label"]})

        with open(os.path.join(DATA_DIR, f"{split_name}.json"), "w") as f:
            for item in encoded:
                f.write(json.dumps(item) + "\n")

    print(f"IMDB prepared: {len(ds['train'])} train, {len(ds['test'])} test, vocab={len(vocab)}")


class IMDBDataset(Dataset):
    def __init__(self, split: str):
        self.samples = []
        path = os.path.join(DATA_DIR, f"{split}.json")
        with open(path) as f:
            for line in f:
                item = json.loads(line)
                self.samples.append((torch.tensor(item["ids"], dtype=torch.long), item["label"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def _collate_fn(batch):
    """Pad sequences to the longest in the batch."""
    ids, labels = zip(*batch)
    padded = pad_sequence(ids, batch_first=True, padding_value=0)
    if padded.size(1) > MAX_LENGTH:
        padded = padded[:, :MAX_LENGTH]
    return padded, torch.tensor(labels, dtype=torch.long)


def make_dataloader(split: str, batch_size: int = 64, **kwargs) -> DataLoader:
    """Returns a DataLoader for the given split ('train' or 'test')."""
    dataset = IMDBDataset(split)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        collate_fn=_collate_fn,
        num_workers=2,
        pin_memory=True,
    )


@torch.no_grad()
def evaluate(model, device: str = "cuda") -> float:
    """THE GROUND TRUTH METRIC. DO NOT MODIFY.

    Returns test accuracy as a float in [0, 1].
    """
    model.eval()
    loader = make_dataloader("test", batch_size=256)
    correct = 0
    total = 0
    for ids, labels in loader:
        ids, labels = ids.to(device), labels.to(device)
        outputs = model(ids)
        if outputs.dim() == 1 or outputs.size(-1) == 1:
            predicted = (outputs.squeeze(-1) > 0).long()
        else:
            _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return correct / total


if __name__ == "__main__":
    prepare_data()
