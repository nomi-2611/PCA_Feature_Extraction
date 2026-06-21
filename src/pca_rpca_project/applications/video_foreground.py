from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from moviepy.editor import VideoFileClip
from PIL import Image

from pca_rpca_project.rpca import inexact_alm_rpca
from pca_rpca_project.visualization import save_or_show


def rgb_to_gray(frame: np.ndarray) -> np.ndarray:
    return np.dot(frame[..., :3], [0.299, 0.587, 0.114])


def resize_frame(frame: np.ndarray, width: int) -> np.ndarray:
    if width <= 0:
        return frame
    image = Image.fromarray(frame.astype(np.uint8))
    ratio = width / image.width
    size = (width, max(1, int(image.height * ratio)))
    return np.array(image.resize(size, Image.BILINEAR))


def build_frame_matrix(video_path: Path, max_frames: int | None, resize_width: int) -> tuple[np.ndarray, tuple[int, int]]:
    with VideoFileClip(str(video_path)) as video:
        frame_count = int(video.fps * video.duration)
        if max_frames is not None:
            frame_count = min(frame_count, max_frames)
        frames = []
        for index in range(frame_count):
            gray = rgb_to_gray(video.get_frame(index / video.fps))
            gray = resize_frame(gray, resize_width)
            frames.append(gray.astype(float).flatten())
        shape = gray.shape
    matrix = np.vstack(frames).T
    matrix = matrix - np.mean(matrix, axis=0, keepdims=True)
    return matrix, shape


def run(
    video_path: Path,
    output: Path | None = None,
    frame_index: int = 180,
    max_frames: int | None = 400,
    resize_width: int = 160,
) -> None:
    matrix, shape = build_frame_matrix(video_path, max_frames, resize_width)
    result = inexact_alm_rpca(matrix, max_iter=1000, verbose=True)
    frame_index = min(frame_index, matrix.shape[1] - 1)

    original = matrix[:, frame_index].reshape(shape)
    background = result.low_rank[:, frame_index].reshape(shape)
    foreground = np.abs(result.sparse[:, frame_index]).reshape(shape)
    foreground = (foreground * 1.5).clip(0, 255)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    panels = [
        ("Original Frame", original),
        ("RPCA Background (L)", background),
        ("RPCA Foreground (|S|)", foreground),
    ]
    for axis, (title, image) in zip(axes, panels):
        axis.imshow(image, cmap="gray")
        axis.set_title(title)
        axis.axis("off")
    plt.tight_layout()
    save_or_show(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Separate video foreground and background with RPCA.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/video_foreground.png"))
    parser.add_argument("--frame-index", type=int, default=180)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--resize-width", type=int, default=160)
    args = parser.parse_args()
    run(args.video, args.output, args.frame_index, args.max_frames, args.resize_width)


if __name__ == "__main__":
    main()
