# Project Summary

This project is a cleaned GitHub version of a course assignment about Principal
Component Analysis (PCA) and Robust Principal Component Analysis (RPCA).

The original submission mixed small demos, external reference repositories,
large datasets, intermediate `.npz` results, and report files in one directory.
This version keeps only the implementation needed to reproduce the main
experiments:

- synthetic 2D and 3D PCA visualization;
- synthetic RPCA low-rank/sparse matrix recovery;
- PCA image compression on the `skimage` astronaut image;
- PCA eigenfaces plus SVM classification on LFW;
- RPCA anomaly scoring for the Kaggle credit-card fraud dataset;
- RPCA foreground/background separation for surveillance video.

Large datasets and personal report files are intentionally excluded. Figures in
the README were extracted from the report and renamed for readability.
