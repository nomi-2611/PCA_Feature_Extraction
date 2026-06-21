$ErrorActionPreference = "Stop"

python -m pca_rpca_project pca2d --output artifacts/pca_2d.png
python -m pca_rpca_project rpca --output artifacts/rpca_synthetic.png
python -m pca_rpca_project image-compression --output artifacts/pca_image_compression.png
