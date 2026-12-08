from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler

from main import DATASET_DIR, load_dataset


def main() -> None:
    features, labels = load_dataset(DATASET_DIR)

    # Pilih 1 sampel uji (misalnya indeks ke-0) dan 4 sampel latih pembanding
    test_idx = 0
    cand_indices = [1, 2, 3, 4]

    x_test = features[test_idx]
    y_test = labels[test_idx]

    # Hitung mean (mu) dan std (sigma) Z-Score dari seluruh dataset/fitur
    scaler = StandardScaler()
    z_all = scaler.fit_transform(features)
    mu = scaler.mean_
    sigma = scaler.scale_
    z_test = z_all[test_idx]

    print(f"=== SAMPEL UJI (Indeks {test_idx}, Label Asli: {y_test}) ===")
    print("Indeks | Nilai x     | Mean (mu)   | Std (sigma) | Z-Score (z)")
    for j in range(4):
        print(
            f"  {j:2d}   | {x_test[j]:11.6f} | {mu[j]:11.6f} | "
            f"{sigma[j]:11.6f} | {z_test[j]:11.6f}"
        )

    print("\n=== JARAK EUCLIDEAN (1.785 FITUR TERNORMALISASI) KE SAMPEL PEMBANDING ===")
    jarak_list = []
    for idx in cand_indices:
        # Jarak pada 4 fitur pertama saja (buat latihan hitung tangan)
        d_4fitur = float(np.linalg.norm(z_test[:4] - z_all[idx, :4]))
        # Jarak penuh 1.785 fitur (sesuai model K-NN)
        d_penuh = float(np.linalg.norm(z_test - z_all[idx]))
        jarak_list.append((d_penuh, idx, labels[idx], d_4fitur))
        print(
            f"Sampel #{idx:2d} (Label: {labels[idx]:2s}) -> "
            f"Jarak 4 fitur: {d_4fitur:.4f} | Jarak penuh (1.785 fitur): {d_penuh:.4f}"
        )

    jarak_list.sort(key=lambda item: item[0])
    print("\n=== URUTAN TERDEKAT (UNTUK K = 3) ===")
    for rank, (d_penuh, idx, lbl, d_4fitur) in enumerate(jarak_list[:3], start=1):
        print(
            f"Tetangga ke-{rank}: Sampel #{idx} (Label: {lbl}) — "
            f"Jarak penuh: {d_penuh:.4f}"
        )


if __name__ == "__main__":
    main()