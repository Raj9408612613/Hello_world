"""Train an MNIST digit classifier.

    python train.py                  # small CNN
    python train.py --model linear   # baseline: is the CNN earning its complexity?
"""
import argparse
import time

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets


def build_model(name):
    if name == "linear":
        return nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))
    # Shapes: 1x28x28 -> 32x14x14 -> 64x7x7 -> 128 -> 10
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(128, 10),  # raw logits: cross_entropy applies log-softmax itself
    )


def load(train, device):
    """Return all images as one normalized N x 1 x 28 x 28 tensor, plus labels.

    MNIST fits in memory, so indexing a tensor is much faster than a DataLoader.
    """
    ds = datasets.MNIST("data", train=train, download=True)
    x = ds.data.unsqueeze(1).float() / 255
    x = (x - 0.1307) / 0.3081  # mean and std of the training pixels
    return x.to(device), ds.targets.to(device)


@torch.no_grad()
def predict(model, x):
    model.eval()  # turns dropout off
    return torch.cat([model(b) for b in x.split(1000)])


def score(model, x, y):
    logits = predict(model, x)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["cnn", "linear"], default="cnn")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Hold out 5,000 training images for validation. Choices (which epoch to keep,
    # which lr) use validation; the test set is scored once, at the end.
    x, y = load(True, device)
    order = torch.randperm(len(x), device=device)
    val, tr = order[:5000], order[5000:]

    model = build_model(args.model).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"{args.model}: {sum(p.numel() for p in model.parameters()):,} parameters on {device}")

    path, best = f"mnist_{args.model}.pt", float("inf")
    for epoch in range(1, args.epochs + 1):
        start, total = time.time(), 0.0
        model.train()  # turns dropout on
        for idx in tr[torch.randperm(len(tr), device=device)].split(args.batch_size):
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()  # gradients accumulate unless cleared
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_loss, val_acc = score(model, x[val], y[val])
        saved = val_loss < best
        if saved:
            best = val_loss
            torch.save(model.state_dict(), path)
        print(f"epoch {epoch}  train loss {total / len(tr):.4f}  val loss {val_loss:.4f}  "
              f"val acc {val_acc:.2%}  {time.time() - start:.0f}s{'  saved' if saved else ''}")

    model.load_state_dict(torch.load(path, weights_only=True))
    xt, yt = load(False, device)
    pred = predict(model, xt).argmax(1)
    wrong = pred != yt
    print(f"\ntest accuracy {1 - wrong.float().mean().item():.2%}  ({wrong.sum().item()} wrong of {len(yt)})")

    pairs = torch.bincount(yt[wrong] * 10 + pred[wrong], minlength=100)
    print("most common mistakes:")
    for n, i in zip(*(t.tolist() for t in pairs.topk(5))):
        if n:
            print(f"  {i // 10} read as {i % 10}: {n}")


if __name__ == "__main__":
    main()
