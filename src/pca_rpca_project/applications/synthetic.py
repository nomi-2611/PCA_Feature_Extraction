from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from pca_rpca_project.pca import fit_pca
from pca_rpca_project.rpca import make_synthetic_rpca_data, robust_pca
from pca_rpca_project.visualization import save_or_show


def run_pca_2d(output: Path | None = None) -> None:
    rng = np.random.default_rng(42)
    samples = rng.multivariate_normal([0, 0], [[3, 2], [2, 2]], 100)
    result = fit_pca(samples, n_components=1)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.scatter(samples[:, 0], samples[:, 1], alpha=0.55)
    origin = result.mean
    full = fit_pca(samples, n_components=2)
    plt.quiver(*origin, *full.components[:, 0], scale=3, color="r", label="PC1")
    plt.quiver(*origin, *full.components[:, 1], scale=3, color="g", label="PC2")
    plt.title("Original Data with Principal Components")
    plt.axis("equal")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.scatter(result.projected[:, 0], np.zeros_like(result.projected[:, 0]), alpha=0.55)
    plt.title("Data Projected onto PC1")
    plt.xlabel("Principal Component 1")
    plt.yticks(())
    plt.tight_layout()
    save_or_show(output)


def run_pca_3d(output: Path | None = None) -> None:
    rng = np.random.default_rng(42)
    samples = rng.multivariate_normal(
        [0, 0, 0],
        [[3, 2, 1], [2, 2, 0.5], [1, 0.5, 1]],
        200,
    )
    result = fit_pca(samples, n_components=2)
    reconstructed = result.reconstructed
    pc1, pc2 = result.components[:, 0], result.components[:, 1]
    grid = np.linspace(-10, 10, 10)
    plane = np.array([result.mean + u * pc1 + v * pc2 for u in grid for v in grid])
    faces = []
    side = len(grid)
    for i in range(side - 1):
        for j in range(side - 1):
            base = i * side + j
            faces.append([plane[base], plane[base + 1], plane[base + side + 1], plane[base + side]])

    fig = plt.figure(figsize=(12, 10))
    ax0 = fig.add_subplot(221, projection="3d")
    ax0.scatter(samples[:, 0], samples[:, 1], samples[:, 2], c="dodgerblue", s=18)
    ax0.set_title("Original 3D Data")

    ax1 = fig.add_subplot(222)
    ax1.scatter(result.projected[:, 0], result.projected[:, 1], c="coral", s=20)
    ax1.set_title("PCA Projected to 2D")
    ax1.axis("equal")
    ax1.grid(True)

    for subplot, elev, azim, title in [(223, 25, -60, "Projection Plane"), (224, 8, -32, "Projection Distance")]:
        ax = fig.add_subplot(subplot, projection="3d")
        ax.scatter(samples[:, 0], samples[:, 1], samples[:, 2], c="lightblue", s=15)
        ax.scatter(reconstructed[:, 0], reconstructed[:, 1], reconstructed[:, 2], c="red", s=15)
        if subplot == 224:
            for i in range(len(samples)):
                ax.plot(
                    [samples[i, 0], reconstructed[i, 0]],
                    [samples[i, 1], reconstructed[i, 1]],
                    [samples[i, 2], reconstructed[i, 2]],
                    color="gray",
                    alpha=0.12,
                )
        ax.add_collection3d(Poly3DCollection(faces, alpha=0.22, facecolor="green"))
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title)

    plt.tight_layout()
    save_or_show(output)


def run_rpca(output: Path | None = None) -> None:
    observed, true_low_rank, true_sparse = make_synthetic_rpca_data()
    result = robust_pca(observed, verbose=True)

    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    panels = [
        ("True Low-rank L", true_low_rank),
        ("True Sparse S", true_sparse),
        ("Recovered L", result.low_rank),
        ("Recovered S", result.sparse),
    ]
    for ax, (title, matrix) in zip(axes.ravel(), panels):
        im = ax.imshow(matrix, cmap="coolwarm")
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    save_or_show(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic PCA/RPCA demos.")
    parser.add_argument("demo", choices=["pca2d", "pca3d", "rpca"])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.demo == "pca2d":
        run_pca_2d(args.output)
    elif args.demo == "pca3d":
        run_pca_3d(args.output)
    else:
        run_rpca(args.output)


if __name__ == "__main__":
    main()
