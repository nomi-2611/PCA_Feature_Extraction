from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report


def save_or_show(path: str | Path | None = None) -> None:
    if path is None:
        plt.show()
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=180, bbox_inches="tight")
    plt.close()


def plot_face_grid(images, titles, height: int, width: int, path: str | Path | None = None) -> None:
    cols = min(4, len(images))
    plt.figure(figsize=(1.9 * cols, 3.0))
    plt.subplots_adjust(bottom=0, left=0.01, right=0.99, top=0.9, hspace=0.35)
    for index in range(cols):
        plt.subplot(1, cols, index + 1)
        plt.imshow(images[index].reshape((height, width)), cmap=plt.cm.gray)
        plt.title(titles[index], size=10)
        plt.xticks(())
        plt.yticks(())
    save_or_show(path)


def plot_confusion_matrix(matrix, labels, path: str | Path | None = None) -> None:
    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(rotation=45)
    plt.tight_layout()
    save_or_show(path)


def plot_classification_metrics(y_true, y_pred, target_names, path: str | Path | None = None) -> None:
    report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
    metrics = ["precision", "recall", "f1-score"]
    import pandas as pd

    frame = pd.DataFrame(report).transpose().loc[target_names, metrics]
    frame.plot(kind="bar", figsize=(10, 5))
    plt.title("Classification Report")
    plt.xlabel("Class")
    plt.ylabel("Score")
    plt.ylim(0, 1.1)
    plt.xticks(rotation=45, ha="right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    save_or_show(path)
