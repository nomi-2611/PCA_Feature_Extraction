from __future__ import annotations

import argparse
from pathlib import Path

from pca_rpca_project.applications.image_compression import run as run_image_compression
from pca_rpca_project.applications.synthetic import run_pca_2d, run_pca_3d, run_rpca


def main() -> None:
    parser = argparse.ArgumentParser(description="PCA/RPCA course project demos.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name in ["pca2d", "pca3d", "rpca"]:
        subparser = subparsers.add_parser(name)
        subparser.add_argument("--output", type=Path, default=None)

    image_parser = subparsers.add_parser("image-compression")
    image_parser.add_argument("--components", nargs="+", type=int, default=[2, 8, 16, 32, 64, 98])
    image_parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()
    if args.command == "pca2d":
        run_pca_2d(args.output)
    elif args.command == "pca3d":
        run_pca_3d(args.output)
    elif args.command == "rpca":
        run_rpca(args.output)
    elif args.command == "image-compression":
        run_image_compression(args.components, args.output)


if __name__ == "__main__":
    main()
