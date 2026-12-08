import argparse
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from main import BASE_DIR, DATASET_DIR, extract_features, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Latih KNN dari dataset dan prediksi satu gambar karakter."
    )
    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        default=BASE_DIR / "test_char.jpg",
        help="Path gambar yang akan diprediksi (default: test_char.jpg di folder proyek).",
    )
    args = parser.parse_args()
    image_path = args.image

    if not image_path.is_absolute():
        image_path = Path.cwd() / image_path
    image_path = image_path.resolve()
    if not image_path.is_file():
        parser.error(f"File gambar uji tidak ditemukan: {image_path}")

    try:
        features, labels = load_dataset(DATASET_DIR)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    classes = np.unique(labels)
    if len(classes) < 2:
        parser.error("Dataset harus memiliki minimal dua kelas karakter.")
    if len(labels) == 0:
        parser.error("Dataset tidak memiliki gambar latih yang dapat dibaca.")

    test_features = extract_features(image_path)
    if test_features is None:
        parser.error(f"Gambar uji tidak dapat dibaca: {image_path}")

    neighbors = min(3, len(labels))
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "knn",
                KNeighborsClassifier(n_neighbors=neighbors, metric="euclidean"),
            ),
        ]
    )
    model.fit(features, labels)
    prediction = model.predict(test_features.reshape(1, -1))[0]

    print(f"Jumlah gambar latih: {len(labels)}")
    print(f"Jumlah kelas: {len(classes)}")
    print(f"Gambar uji: {image_path}")
    print(f"HASIL PREDIKSI: {prediction}")


if __name__ == "__main__":
    main()
