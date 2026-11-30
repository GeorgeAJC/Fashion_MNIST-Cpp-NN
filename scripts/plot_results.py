import csv 
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")

classes = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]

def read_curve(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def plot_curves(pairs, out="results/curves.png"):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for label, path in pairs:
        rows= read_curve(path)
        ep = [int(r["epoch"]) for r in rows]
        ax[0].plot(ep, [float(r["train_loss"]) for r in rows], label=label)
        ax[1].plot(ep, [float(r["val_acc"]) for r in rows], label=label)
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("train loss")
    ax[0].legend()
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("validation accuracy")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)