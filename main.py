from pathlib import Path
import math
import sys

import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
IMAGE_SIZE = (64, 64)
MAX_FOLDS = 5
REQUESTED_NEIGHBORS = 3
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def extract_hu_moments(image: np.ndarray) -> np.ndarray:
    """Hitung tujuh Hu Moments dari citra biner hasil threshold Otsu."""
    _, binary = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if np.count_nonzero(binary) > binary.size / 2:
        binary = cv2.bitwise_not(binary)

    moments = cv2.moments(binary, binaryImage=True)
    hu = cv2.HuMoments(moments).flatten()
    return -np.sign(hu) * np.log10(np.maximum(np.abs(hu), 1e-12))


def extract_glcm_features(image: np.ndarray, levels: int = 16) -> np.ndarray:
    """Hitung statistik GLCM pada empat arah dan gabungkan rerata serta simpangan bakunya."""
    quantized = (image.astype(np.uint16) * levels // 256).astype(np.int32)
    height, width = quantized.shape
    properties = []
    indices = np.arange(levels)
    row, col = np.meshgrid(indices, indices, indexing="ij")
    differences = row - col

    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        row_start, row_end = max(0, -dy), min(height, height - dy)
        col_start, col_end = max(0, -dx), min(width, width - dx)
        first = quantized[row_start:row_end, col_start:col_end]
        second = quantized[
            row_start + dy : row_end + dy,
            col_start + dx : col_end + dx,
        ]

        counts = np.bincount(
            (first.ravel() * levels + second.ravel()),
            minlength=levels * levels,
        ).reshape(levels, levels)
        symmetric = counts + counts.T
        total = symmetric.sum()
        if total == 0:
            raise ValueError("GLCM tidak memiliki pasangan piksel untuk dihitung.")
        probability = symmetric.astype(np.float64) / total

        mean_row = np.sum(probability * row)
        mean_col = np.sum(probability * col)
        std_row = np.sqrt(np.sum(probability * (row - mean_row) ** 2))
        std_col = np.sqrt(np.sum(probability * (col - mean_col) ** 2))
        if std_row * std_col > 0:
            correlation = np.sum(
                probability
                * (row - mean_row)
                * (col - mean_col)
            ) / (std_row * std_col)
        else:
            correlation = 1.0

        nonzero = probability[probability > 0]
        asm = np.sum(probability**2)
        properties.append(
            [
                np.sum(probability * differences**2),  # contrast
                np.sum(probability * np.abs(differences)),  # dissimilarity
                np.sum(probability / (1 + differences**2)),  # homogeneity
                asm,  # angular second moment
                np.sqrt(asm),  # energy
                correlation,
                -np.sum(nonzero * np.log2(nonzero)),  # entropy
            ]
        )

    directional_features = np.asarray(properties, dtype=np.float64)
    return np.concatenate(
        [directional_features.mean(axis=0), directional_features.std(axis=0)]
    )


def extract_hog_features(
    image: np.ndarray, cell_size: int = 8, orientation_bins: int = 9
) -> np.ndarray:
    """Bangun histogram gradien per sel dan normalisasikan blok 2x2 sel (L2-Hys)."""
    gradient_x = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gradient_x, gradient_y)
    angle = np.mod(
        np.degrees(np.arctan2(gradient_y, gradient_x)), 180.0
    )

    cells_y = image.shape[0] // cell_size
    cells_x = image.shape[1] // cell_size
    cell_histograms = np.zeros(
        (cells_y, cells_x, orientation_bins), dtype=np.float32
    )
    bin_position = angle * orientation_bins / 180.0
    lower_bin = np.floor(bin_position).astype(np.int32) % orientation_bins
    upper_bin = (lower_bin + 1) % orientation_bins
    upper_weight = bin_position - np.floor(bin_position)

    for cell_y in range(cells_y):
        y_start = cell_y * cell_size
        for cell_x in range(cells_x):
            x_start = cell_x * cell_size
            cell_slice = np.s_[
                y_start : y_start + cell_size,
                x_start : x_start + cell_size,
            ]
            cell_magnitude = magnitude[cell_slice].ravel()
            cell_lower = lower_bin[cell_slice].ravel()
            cell_upper = upper_bin[cell_slice].ravel()
            cell_upper_weight = upper_weight[cell_slice].ravel()
            cell_histograms[cell_y, cell_x] = np.bincount(
                cell_lower,
                weights=cell_magnitude * (1.0 - cell_upper_weight),
                minlength=orientation_bins,
            ) + np.bincount(
                cell_upper,
                weights=cell_magnitude * cell_upper_weight,
                minlength=orientation_bins,
            )

    block_features = []
    for cell_y in range(cells_y - 1):
        for cell_x in range(cells_x - 1):
            block = cell_histograms[
                cell_y : cell_y + 2, cell_x : cell_x + 2
            ].ravel()
            normalized = block / np.sqrt(np.sum(block**2) + 1e-6)
            normalized = np.minimum(normalized, 0.2)
            normalized /= np.sqrt(np.sum(normalized**2) + 1e-6)
            block_features.append(normalized)

    return np.concatenate(block_features)


def extract_features(image_path: Path) -> np.ndarray | None:
    """Ekstrak Hu Moments, HOG, dan fitur tekstur GLCM dari satu citra."""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None

    resized = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    hu_features = extract_hu_moments(resized)
    hog_features = extract_hog_features(resized)
    glcm_features = extract_glcm_features(resized)
    return np.concatenate([hu_features, hog_features, glcm_features])


def load_dataset(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Muat gambar dari subfolder kelas atau file berformat <label>_<nama>."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Folder dataset tidak ditemukan: {dataset_dir}\n"
            "Buat folder 'dataset' sejajar dengan main.py."
        )

    label_dirs = sorted(path for path in dataset_dir.iterdir() if path.is_dir())
    root_images = sorted(
        path
        for path in dataset_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    samples: list[tuple[Path, str]] = []

    if label_dirs and root_images:
        raise ValueError(
            "Struktur dataset tercampur: ditemukan subfolder kelas dan gambar "
            "langsung di folder dataset. Gunakan hanya satu format: "
            "dataset/<label>/<gambar> atau dataset/<label>_<nama>.jpg."
        )

    if label_dirs:
        for label_dir in label_dirs:
            samples.extend(
                (image_path, label_dir.name)
                for image_path in sorted(label_dir.iterdir())
                if image_path.is_file()
                and image_path.suffix.lower() in IMAGE_EXTENSIONS
            )
    else:
        for image_path in root_images:
            label, separator, sample_name = image_path.stem.partition("_")
            if not separator or not label or not sample_name:
                raise ValueError(
                    f"Nama gambar '{image_path.name}' tidak memuat label kelas. "
                    "Untuk gambar langsung di dataset, gunakan format "
                    "<label>_<nama>.jpg, misalnya B_1.jpg."
                )
            samples.append((image_path, label))

    feature_rows = []
    labels = []
    skipped = []

    for image_path, label in samples:
        features = extract_features(image_path)
        if features is None:
            skipped.append(image_path)
            continue
        feature_rows.append(features)
        labels.append(label)

    if skipped:
        for image_path in skipped:
            print(f"Peringatan: gambar tidak dapat dibaca, dilewati: {image_path}", file=sys.stderr)
    if not feature_rows:
        raise ValueError(
            f"Tidak ada gambar yang berhasil dibaca di {dataset_dir}. "
            "Periksa struktur folder dan format gambar."
        )

    return np.vstack(feature_rows), np.asarray(labels)


def main() -> None:
    print(f"Membaca dan mengekstrak fitur dari: {DATASET_DIR}")
    features, labels = load_dataset(DATASET_DIR)
    classes, class_counts = np.unique(labels, return_counts=True)
    counts_by_class = dict(zip(classes, class_counts))

    if len(classes) < 2:
        raise ValueError("Klasifikasi membutuhkan setidaknya dua kelas karakter.")
    minimum_class_count = int(class_counts.min())
    if minimum_class_count < 2:
        insufficient = {
            label: count for label, count in counts_by_class.items() if count < 2
        }
        raise ValueError(
            "Setiap kelas harus memiliki minimal 2 gambar untuk Stratified K-Fold. "
            f"Kelas dengan sampel kurang: {insufficient}"
        )

    folds = min(MAX_FOLDS, minimum_class_count)
    if folds < MAX_FOLDS:
        print(
            f"Peringatan: fold disesuaikan menjadi {folds} karena kelas "
            f"dengan sampel paling sedikit hanya memiliki {minimum_class_count} gambar."
        )

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    minimum_training_size = features.shape[0] - math.ceil(features.shape[0] / folds)
    neighbors = min(REQUESTED_NEIGHBORS, minimum_training_size)
    if neighbors < REQUESTED_NEIGHBORS:
        print(
            f"Peringatan: n_neighbors disesuaikan menjadi {neighbors} "
            "agar tidak melebihi jumlah sampel latih pada fold terkecil."
        )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "knn",
                KNeighborsClassifier(n_neighbors=neighbors, metric="euclidean"),
            ),
        ]
    )

    fold_scores = cross_val_score(
        model, features, labels, cv=cv, scoring="accuracy"
    )
    predictions = cross_val_predict(model, features, labels, cv=cv)

    print(f"\nJumlah sampel: {len(labels)}")
    print(f"Jumlah kelas: {len(classes)}")
    print(f"Jumlah fitur per sampel: {features.shape[1]}")
    print(f"Jumlah fold: {folds}")
    print(f"Akurasi rata-rata {folds}-Fold CV: {fold_scores.mean() * 100:.2f}%")
    print(f"Simpangan baku akurasi fold: {fold_scores.std() * 100:.2f}%")
    print("\nConfusion Matrix (baris = label aktual, kolom = prediksi):")
    print(confusion_matrix(labels, predictions, labels=classes))
    print("\nClassification Report:")
    print(
        classification_report(
            labels,
            predictions,
            labels=classes,
            target_names=classes,
            zero_division=0,
        )
    )

    # Setelah evaluasi, latih model final pada seluruh sampel yang tersedia.
    model.fit(features, labels)
    print("Model final telah dilatih menggunakan seluruh sampel dataset.")


if __name__ == "__main__":
    main()
