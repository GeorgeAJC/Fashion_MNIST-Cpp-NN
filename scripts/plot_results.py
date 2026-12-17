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

def plot_confusion(path="results/confusion_matrix.csv", out="results/confusion_matrix.png"):
    cm = np.loadtxt(path, delimiter=",")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)

if __name__ == "__main__":
    plot_curves([("SGD", "results/sgd.csv"), ("Momentum", "results/momentum.csv"), ("Adam", "results/adam.csv")])
    plot_curves([("He", "results/init_he.csv"), ("Small", "results/init_small.csv"), ("Naive", "results/init_naive.csv")], out="results/init_ablation_curves.png")
    plot_confusion()