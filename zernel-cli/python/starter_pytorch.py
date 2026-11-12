"""Starter training script of a Zernel project, for PyTorch.

It trains a small network to tell two made-up groups of points apart, so
that there is something to run before your own data is here. Put your data
and your model in its place and keep the print lines: zernel run reads
values such as "loss: 0.42" from what a script prints, and records named
arguments such as --lr as the settings of the run.

    zernel run train.py --epochs 30 --lr 0.02
"""

import argparse
import math
import pathlib

import torch
from torch import nn


def made_up_points(count, seed):
    """Two interleaved half circles with noise. Not real data."""
    generator = torch.Generator().manual_seed(seed)
    angle = torch.rand(count, generator=generator) * math.pi
    label = (torch.rand(count, generator=generator) < 0.5).float()
    x = torch.cos(angle) + label * 1.0 - 0.5
    y = (torch.sin(angle) - 0.25) * (1 - 2 * label)
    # Enough noise that the two groups overlap: a model cannot get all of them right.
    points = torch.stack([x, y], dim=1) + 0.3 * torch.randn(count, 2, generator=generator)
    return points, label


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--hidden", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_x, train_y = made_up_points(2000, args.seed)
    test_x, test_y = made_up_points(500, args.seed + 1)
    train_x, train_y, test_x, test_y = (t.to(device) for t in (train_x, train_y, test_x, test_y))

    model = nn.Sequential(
        nn.Linear(2, args.hidden), nn.ReLU(),
        nn.Linear(args.hidden, args.hidden), nn.ReLU(),
        nn.Linear(args.hidden, 1),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_of = nn.BCEWithLogitsLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_x), device=device)
        for start in range(0, len(order), 100):
            batch = order[start:start + 100]
            optimizer.zero_grad()
            loss = loss_of(model(train_x[batch]).squeeze(1), train_y[batch])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            scores = model(test_x).squeeze(1)
            test_loss = loss_of(scores, test_y).item()
            accuracy = ((scores > 0).float() == test_y).float().mean().item()
        print(f"epoch: {epoch} loss: {test_loss:.4f} accuracy: {accuracy:.4f}", flush=True)

    folder = pathlib.Path("models")
    folder.mkdir(exist_ok=True)
    torch.save(model.state_dict(), folder / "starter.pt")
    print(f"saved: {folder / 'starter.pt'}")


if __name__ == "__main__":
    main()
