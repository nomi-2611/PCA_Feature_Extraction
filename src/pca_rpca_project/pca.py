from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PCAResult:
    mean: np.ndarray
    components: np.ndarray
    eigenvalues: np.ndarray
    projected: np.ndarray
    reconstructed: np.ndarray


def fit_pca(data: np.ndarray, n_components: int) -> PCAResult:
    """Fit PCA with covariance eigendecomposition.

    Rows are samples and columns are features. The function returns projected
    samples and their reconstruction in the original feature space.
    """
    if data.ndim != 2:
        raise ValueError("PCA input must be a 2D matrix.")
    if not 1 <= n_components <= data.shape[1]:
        raise ValueError("n_components must be between 1 and the feature count.")

    mean = np.mean(data, axis=0)
    centered = data - mean
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    components = eigenvectors[:, :n_components]
    projected = centered @ components
    reconstructed = projected @ components.T + mean
    return PCAResult(mean, components, eigenvalues[:n_components], projected, reconstructed)


def pca_compress_image(image: np.ndarray, n_components: int) -> tuple[np.ndarray, float, float]:
    """Compress a grayscale image with PCA and return reconstruction metrics."""
    if image.ndim != 2:
        raise ValueError("image must be a grayscale 2D array.")

    result = fit_pca(image, n_components)
    reconstructed = np.clip(result.reconstructed, 0.0, 1.0)
    height, width = image.shape
    original_size = height * width
    compressed_size = n_components * (height + width)
    compression_ratio = compressed_size / original_size * 100.0
    mse = float(np.mean((image - reconstructed) ** 2))
    return reconstructed, compression_ratio, mse
