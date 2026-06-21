from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.preprocessing import StandardScaler

from pca_rpca_project.rpca import robust_pca
from pca_rpca_project.visualization import save_or_show


def run(csv_path: Path, sample_size: int = 10000, output_dir: Path | None = None) -> None:
    if output_dir is None:
        output_dir = Path("artifacts") / "creditcard"
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(csv_path)
    x = frame.drop(columns=["Class"]).values[:sample_size]
    y = frame["Class"].values[:sample_size]
    x_scaled = StandardScaler().fit_transform(x)

    result = robust_pca(x_scaled, max_iter=1000, verbose=True)
    scores = np.linalg.norm(result.sparse, axis=1)
    auc = roc_auc_score(y, scores)
    mse = mean_squared_error(x_scaled, result.low_rank)
    print(f"AUC: {auc:.4f}")
    print(f"Reconstruction MSE: {mse:.4f}")

    plt.figure(figsize=(8, 4))
    sns.kdeplot(scores[y == 0], label="Normal", fill=True)
    sns.kdeplot(scores[y == 1], label="Fraud", fill=True, color="red")
    plt.title("Anomaly Score Distribution by Class")
    plt.xlabel("Anomaly Score ||S||")
    plt.legend()
    save_or_show(output_dir / "anomaly_score_kde.png")

    plt.figure(figsize=(9, 4))
    plt.plot(np.sort(scores)[::-1], color="red")
    plt.title("Sorted Anomaly Scores")
    plt.xlabel("Sample Index (sorted)")
    plt.ylabel("Anomaly Score")
    plt.grid(True, alpha=0.35)
    save_or_show(output_dir / "sorted_scores.png")

    index = int(np.argmax(scores))
    plt.figure(figsize=(9, 4))
    plt.plot(x_scaled[index], label="Original")
    plt.plot(result.low_rank[index], label="Low-rank reconstruction")
    plt.title(f"Original vs RPCA Reconstruction (sample {index})")
    plt.xlabel("Feature Index")
    plt.ylabel("Feature Value")
    plt.legend()
    save_or_show(output_dir / "reconstruction_example.png")

    projected = PCA(n_components=2, random_state=42).fit_transform(result.low_rank)
    plt.figure(figsize=(7, 5))
    plt.scatter(projected[y == 0, 0], projected[y == 0, 1], s=10, label="Normal", alpha=0.5)
    plt.scatter(projected[y == 1, 0], projected[y == 1, 1], s=20, label="Fraud", color="red")
    plt.title("PCA Projection of RPCA Low-rank Matrix")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.legend()
    plt.grid(True, alpha=0.35)
    save_or_show(output_dir / "low_rank_projection.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Credit-card anomaly scoring with RPCA.")
    parser.add_argument("--csv", type=Path, required=True, help="Path to Kaggle creditcard.csv")
    parser.add_argument("--sample-size", type=int, default=10000)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    run(args.csv, args.sample_size, args.output_dir)


if __name__ == "__main__":
    main()
