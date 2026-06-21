from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVC

from pca_rpca_project.visualization import (
    plot_classification_metrics,
    plot_confusion_matrix,
    plot_face_grid,
)


def run(output_dir: Path | None = None, min_faces: int = 100, components: int = 150) -> None:
    dataset = fetch_lfw_people(min_faces_per_person=min_faces, resize=0.4)
    _, height, width = dataset.images.shape
    x_train, x_test, y_train, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.25,
        random_state=42,
        stratify=dataset.target,
    )

    pca = PCA(n_components=components, svd_solver="randomized", whiten=True, random_state=42)
    x_train_pca = pca.fit_transform(x_train)
    x_test_pca = pca.transform(x_test)
    eigenfaces = pca.components_.reshape((components, height, width))

    param_grid = {
        "C": [1e3, 5e3, 1e4, 5e4],
        "gamma": [0.0001, 0.0005, 0.001, 0.005, 0.01],
    }
    classifier = GridSearchCV(SVC(kernel="rbf", class_weight="balanced"), param_grid, n_jobs=-1)
    classifier.fit(x_train_pca, y_train)
    predicted = classifier.predict(x_test_pca)

    print(classification_report(y_test, predicted, target_names=dataset.target_names))
    print(confusion_matrix(y_test, predicted, labels=range(len(dataset.target_names))))

    if output_dir is None:
        output_dir = Path("artifacts") / "face_recognition"
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_titles = []
    for predicted_id, true_id in zip(predicted[:4], y_test[:4]):
        pred = dataset.target_names[predicted_id].rsplit(" ", 1)[-1]
        true = dataset.target_names[true_id].rsplit(" ", 1)[-1]
        prediction_titles.append(f"predicted: {pred}\ntrue: {true}")

    plot_face_grid(x_test[:4], prediction_titles, height, width, output_dir / "predictions.png")
    plot_face_grid(eigenfaces[:4], [f"eigenface {i}" for i in range(4)], height, width, output_dir / "eigenfaces.png")
    plot_confusion_matrix(
        confusion_matrix(y_test, predicted, labels=range(len(dataset.target_names))),
        range(len(dataset.target_names)),
        output_dir / "confusion_matrix.png",
    )
    plot_classification_metrics(y_test, predicted, dataset.target_names, output_dir / "classification_report.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="PCA eigenfaces plus SVM classification on LFW.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--min-faces", type=int, default=100)
    parser.add_argument("--components", type=int, default=150)
    args = parser.parse_args()
    run(args.output_dir, args.min_faces, args.components)


if __name__ == "__main__":
    main()
