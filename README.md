# PCA and RPCA for Feature Extraction and Anomaly Detection

This repository is a cleaned-up GitHub version of a course project on Principal Component Analysis (PCA) and Robust Principal Component Analysis (RPCA). It turns the original experiment scripts into a small Python package with reproducible demos for dimensionality reduction, image compression, face recognition, credit-card anomaly scoring, and video foreground extraction.

The engineering goal is simple: show how matrix decomposition can convert high-dimensional data into interpretable structure, either by projecting it onto principal components with PCA or by splitting it into low-rank background and sparse anomalies with RPCA.

## Highlights

- Algorithms: covariance-eigendecomposition PCA, Principal Component Pursuit RPCA, and an inexact ALM RPCA variant for video
- Demo data: synthetic Gaussian points, synthetic low-rank matrices, and `skimage.data.astronaut`
- External datasets supported: LFW faces, Kaggle credit-card fraud data, and local surveillance video clips
- Outputs: visualizations for projections, reconstructions, anomaly scores, confusion matrices, and foreground/background separation
- Repository cleanup: reports, external reference repos, raw datasets, `.npz` results, and videos are intentionally excluded

## Method Overview

PCA finds orthogonal directions with the largest variance and projects the original samples onto a smaller basis. In the 2D demo, the first principal component captures the widest spread of the point cloud and reduces the data to a one-dimensional representation.

![PCA 2D projection](assets/readme/pca_2d_projection.png)

For 3D data, the same idea becomes a projection from points in space onto a two-dimensional principal plane. This makes the reconstruction error visible as the distance from each original point to the PCA plane.

![PCA 3D projection](assets/readme/pca_3d_projection.png)

RPCA models an observed matrix as:

```text
M = L + S
```

where `L` is low-rank structure and `S` is sparse corruption or anomalies. The synthetic recovery experiment verifies that the implementation can recover both components from their mixture.

![RPCA synthetic recovery](assets/readme/rpca_synthetic_recovery.png)

## Applications

### PCA Image Compression

The image compression demo applies PCA to a grayscale image and reconstructs it with different numbers of retained components. The compression ratio is estimated from the projected image matrix plus the component matrix, and reconstruction quality is measured with MSE.

![PCA image compression](assets/readme/pca_image_compression.png)

### Eigenfaces

The face-recognition experiment uses LFW images, projects faces into a PCA eigenface space, and trains an RBF-SVM classifier on the reduced features. PCA reduces the original pixel vector while preserving the facial structure most useful for classification.

![Face predictions](assets/readme/face_predictions.png)

![Eigenfaces](assets/readme/eigenfaces.png)

The report's classification metrics are summarized visually below.

![Face classification report](assets/readme/face_classification_report.png)

### Credit-Card Fraud Detection

For the Kaggle credit-card dataset, RPCA decomposes standardized transaction features into normal low-rank behavior and sparse deviations. The L2 norm of each row in `S` is used as an anomaly score.

![Credit-card anomaly scores](assets/readme/creditcard_anomaly_scores.png)

The sparse score distribution separates many fraudulent transactions from the dense normal cluster, while a sorted-score curve shows that high-risk samples form a small tail.

![Sorted anomaly scores](assets/readme/creditcard_sorted_scores.png)

### Video Foreground Extraction

For fixed-camera surveillance video, each grayscale frame is flattened into a column of a matrix. RPCA assigns the stable scene background to `L` and moving objects to `S`.

![Video foreground extraction](assets/readme/video_foreground_extraction.png)

This is the most interpretable RPCA application in the project: the decomposition directly maps to background modeling and moving-object detection.

## Project Structure

```text
.
|-- assets/
|   `-- readme/
|-- docs/
|   `-- project_summary.md
|-- scripts/
|   `-- run_quick_demo.ps1
|-- src/
|   `-- pca_rpca_project/
|       |-- applications/
|       |   |-- creditcard_fraud.py
|       |   |-- face_recognition.py
|       |   |-- image_compression.py
|       |   |-- synthetic.py
|       |   `-- video_foreground.py
|       |-- pca.py
|       |-- rpca.py
|       |-- visualization.py
|       `-- __main__.py
|-- .gitignore
|-- pyproject.toml
|-- requirements.txt
`-- README.md
```

The original course folder also contained unrelated reference repositories, local datasets, cached frames, video files, and large `.npz` decomposition results. Those are not included in this GitHub-ready version.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

For dependency-only installation:

```bash
pip install -r requirements.txt
```

Installing with `pip install -e .` is recommended because it registers the command-line scripts.

## Usage

Run quick built-in demos:

```bash
python -m pca_rpca_project pca2d --output artifacts/pca_2d.png
python -m pca_rpca_project pca3d --output artifacts/pca_3d.png
python -m pca_rpca_project rpca --output artifacts/rpca_synthetic.png
python -m pca_rpca_project image-compression --output artifacts/pca_image_compression.png
```

Or use the helper script:

```powershell
.\scripts\run_quick_demo.ps1
```

Run the LFW eigenfaces experiment:

```bash
pca-rpca-face --output-dir artifacts/face_recognition
```

Run credit-card fraud scoring after downloading `creditcard.csv` from Kaggle:

```bash
pca-rpca-creditcard --csv data/creditcard.csv --sample-size 10000 --output-dir artifacts/creditcard
```

Run video foreground extraction on a local video:

```bash
pca-rpca-video --video data/Video_003.avi --output artifacts/video_foreground.png --max-frames 400 --resize-width 160
```

## Data Notes

- The synthetic PCA/RPCA and image-compression demos run without external data.
- LFW is downloaded through `sklearn.datasets.fetch_lfw_people`.
- The credit-card dataset is not committed because `creditcard.csv` is large and should be downloaded separately from Kaggle.
- Surveillance videos and saved RPCA `.npz` matrices are excluded because they are large experiment artifacts.
- The original PDF and Word report are not included because they contain personal information. README figures were extracted from the report and renamed.

## Future Work

- Add unit tests for PCA/RPCA numerical reconstruction behavior.
- Add optional randomized SVD for faster RPCA on high-resolution video.
- Export experiment metrics to JSON alongside generated figures.
- Add a thresholding/evaluation module for video foreground masks when ground truth is available.
