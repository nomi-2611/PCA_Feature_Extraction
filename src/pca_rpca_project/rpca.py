from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.linalg import norm, svd


@dataclass(frozen=True)
class RPCAResult:
    low_rank: np.ndarray
    sparse: np.ndarray
    iterations: int
    relative_error: float


def shrink(values: np.ndarray, tau: float) -> np.ndarray:
    return np.sign(values) * np.maximum(np.abs(values) - tau, 0.0)


def svd_threshold(matrix: np.ndarray, tau: float) -> np.ndarray:
    u, singular_values, vt = svd(matrix, full_matrices=False)
    thresholded = shrink(singular_values, tau)
    rank = int(np.sum(thresholded > 0))
    if rank == 0:
        return np.zeros_like(matrix)
    return u[:, :rank] @ np.diag(thresholded[:rank]) @ vt[:rank, :]


def robust_pca(
    data: np.ndarray,
    lambda_: float | None = None,
    mu: float | None = None,
    tol: float = 1e-7,
    max_iter: int = 1000,
    verbose: bool = False,
) -> RPCAResult:
    """Principal Component Pursuit solved with augmented Lagrange updates."""
    if data.ndim != 2:
        raise ValueError("RPCA input must be a 2D matrix.")

    rows, cols = data.shape
    data_norm = norm(data, ord="fro")
    if data_norm == 0:
        zeros = np.zeros_like(data)
        return RPCAResult(zeros, zeros, 0, 0.0)

    lambda_ = lambda_ if lambda_ is not None else 1.0 / np.sqrt(max(rows, cols))
    spectral_norm = norm(data, 2)
    mu = mu if mu is not None else 1.25 / spectral_norm

    low_rank = np.zeros_like(data)
    sparse = np.zeros_like(data)
    multiplier = np.zeros_like(data)
    relative_error = np.inf

    for iteration in range(1, max_iter + 1):
        low_rank = svd_threshold(data - sparse + multiplier / mu, 1.0 / mu)
        sparse = shrink(data - low_rank + multiplier / mu, lambda_ / mu)
        residual = data - low_rank - sparse
        multiplier = multiplier + mu * residual
        relative_error = float(norm(residual, ord="fro") / data_norm)

        if verbose and (iteration == 1 or iteration % 10 == 0 or relative_error < tol):
            print(f"iteration={iteration}, relative_error={relative_error:.3e}")
        if relative_error < tol:
            break

    return RPCAResult(low_rank, sparse, iteration, relative_error)


def inexact_alm_rpca(
    data: np.ndarray,
    lambda_: float | None = None,
    tol: float = 1e-7,
    max_iter: int = 1000,
    verbose: bool = False,
) -> RPCAResult:
    """RPCA variant used for larger video matrices."""
    rows, cols = data.shape
    lambda_ = lambda_ if lambda_ is not None else 1.0 / np.sqrt(max(rows, cols))

    spectral_norm = norm(data, 2)
    infinity_norm = norm(data.ravel(), np.inf) / lambda_
    dual_norm = max(spectral_norm, infinity_norm)
    multiplier = data / dual_norm

    mu = 1.25 / spectral_norm
    mu_bar = mu * 1e7
    rho = 1.5
    data_norm = norm(data, "fro")
    low_rank = np.zeros_like(data)
    sparse = np.zeros_like(data)
    relative_error = np.inf

    for iteration in range(1, max_iter + 1):
        u, sigma, vt = svd(data - sparse + multiplier / mu, full_matrices=False)
        sigma_thresholded = np.maximum(sigma - 1.0 / mu, 0.0)
        rank = int(np.sum(sigma_thresholded > 0))
        low_rank = u[:, :rank] @ np.diag(sigma_thresholded[:rank]) @ vt[:rank, :]

        candidate = data - low_rank + multiplier / mu
        sparse = np.maximum(candidate - lambda_ / mu, 0.0) + np.minimum(candidate + lambda_ / mu, 0.0)

        residual = data - low_rank - sparse
        multiplier = multiplier + mu * residual
        mu = min(mu * rho, mu_bar)
        relative_error = float(norm(residual, "fro") / data_norm)

        if verbose and (iteration == 1 or iteration % 10 == 0 or relative_error < tol):
            print(f"iteration={iteration}, relative_error={relative_error:.3e}")
        if relative_error < tol:
            break

    return RPCAResult(low_rank, sparse, iteration, relative_error)


def make_synthetic_rpca_data(
    rows: int = 100,
    cols: int = 100,
    rank: int = 5,
    sparsity: float = 0.05,
    noise_range: tuple[float, float] = (-50.0, 50.0),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a low-rank surface corrupted by sparse outliers."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 2 * np.pi, rows)
    y = np.linspace(0, 2 * np.pi, cols)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    low_rank = np.sin(xx) + 0.5 * np.sin(2 * yy) + 0.3 * np.cos(xx + yy)

    u, singular_values, vt = svd(low_rank, full_matrices=False)
    singular_values[rank:] = 0.0
    low_rank = u @ np.diag(singular_values) @ vt

    sparse = np.zeros((rows, cols))
    outlier_count = int(rows * cols * sparsity)
    indices = rng.choice(rows * cols, outlier_count, replace=False)
    sparse[np.unravel_index(indices, (rows, cols))] = rng.uniform(
        noise_range[0],
        noise_range[1],
        outlier_count,
    )
    return low_rank + sparse, low_rank, sparse
