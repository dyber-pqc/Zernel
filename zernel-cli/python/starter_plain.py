"""Starter training script of a Zernel project, with nothing to install.

It fits a line between two made-up groups of points using only what comes
with Python, so that there is something to run before any ML tool is
installed. Put your own training in its place and keep the print lines:
zernel run reads values such as "loss: 0.42" from what a script prints, and
records named arguments such as --lr as the settings of the run.

    zernel run train.py --epochs 30 --lr 0.5

For a PyTorch starter: zernel install pytorch, then
zernel init <name> --template pytorch
"""

import argparse
import math
import random


def made_up_points(count, generator):
    """Two overlapping clouds of points. Not real data."""
    points = []
    for _ in range(count):
        label = generator.random() < 0.5
        centre = (1.0, 1.0) if label else (-1.0, -0.5)
        points.append((generator.gauss(centre[0], 1.0), generator.gauss(centre[1], 1.0), 1.0 if label else 0.0))
    return points


def predict(weights, x, y):
    score = weights[0] * x + weights[1] * y + weights[2]
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, score))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    generator = random.Random(args.seed)
    train = made_up_points(1500, generator)
    test = made_up_points(500, generator)
    weights = [0.0, 0.0, 0.0]

    for epoch in range(1, args.epochs + 1):
        gradient = [0.0, 0.0, 0.0]
        for x, y, label in train:
            error = predict(weights, x, y) - label
            gradient[0] += error * x
            gradient[1] += error * y
            gradient[2] += error
        weights = [w - args.lr * g / len(train) for w, g in zip(weights, gradient)]

        loss = 0.0
        right = 0
        for x, y, label in test:
            p = predict(weights, x, y)
            loss -= math.log(p if label else 1.0 - p)
            right += (p > 0.5) == bool(label)
        print(f"epoch: {epoch} loss: {loss / len(test):.4f} accuracy: {right / len(test):.4f}", flush=True)

    print(f"weights: {weights[0]:.3f} {weights[1]:.3f} {weights[2]:.3f}")


if __name__ == "__main__":
    main()
