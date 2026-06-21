from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from skimage import color, data
from skimage.transform import resize

from pca_rpca_project.pca import pca_compress_image
from pca_rpca_project.visualization import save_or_show


def run(components: list[int], output: Path | None = None) -> None:
    image = color.rgb2gray(data.astronaut())
    image = resize(image, (256, 256), anti_aliasing=True)

    cols = 5
    rows = (len(components) + 1 + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.4))
    axes = axes.ravel()
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")

    for axis, n_components in zip(axes[1:], components):
        reconstructed, ratio, mse = pca_compress_image(image, n_components)
        axis.imshow(reconstructed, cmap="gray")
        axis.set_title(f"{n_components} comps\n{ratio:.1f}% storage\nMSE {mse:.4f}")
        axis.axis("off")

    for axis in axes[len(components) + 1 :]:
        axis.axis("off")

    fig.suptitle("PCA Image Compression", fontsize=18)
    plt.tight_layout()
    save_or_show(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compress a sample image with PCA.")
    parser.add_argument("--components", nargs="+", type=int, default=[2, 8, 16, 32, 64, 98])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    run(args.components, args.output)


if __name__ == "__main__":
    main()
