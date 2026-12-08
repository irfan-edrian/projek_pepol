"""Menghasilkan tabel, grafik, dan log untuk Bab 2, Bab 4, dan Lampiran laporan.

Letakkan file ini sejajar dengan main.py dan folder dataset, lalu jalankan:
    python buat_aset_laporan.py
Dibutuhkan: matplotlib (pip install matplotlib). Seluruh pengaturan (fold, k, scaler,
random_state) mengambil nilai langsung dari main.py agar identik dengan evaluasi utama.
Keluaran disimpan di folder hasil_laporan/.
"""
import csv
import math
import platform
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import main as app

OUT = Path(__file__).resolve().parent / "hasil_laporan"
OUT.mkdir(exist_ok=True)
log_lines = []


def log(text=""):
    print(text)
    log_lines.append(str(text))


def write_csv(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


log(f"Waktu eksekusi : {datetime.now():%Y-%m-%d %H:%M:%S}")
log(f"Python {platform.python_version()} | NumPy {np.__version__} | scikit-learn {sklearn.__version__}")
import cv2
log(f"OpenCV {cv2.__version__}")
log(f"Dataset        : {app.DATASET_DIR}")

features, labels = app.load_dataset(app.DATASET_DIR)
classes, counts = np.unique(labels, return_counts=True)
folds = min(app.MAX_FOLDS, int(counts.min()))
cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
neighbors = min(app.REQUESTED_NEIGHBORS, features.shape[0] - math.ceil(features.shape[0] / folds))
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=neighbors, metric="euclidean")),
])

log(f"Jumlah sampel={len(labels)} | kelas={len(classes)} | fitur/sampel={features.shape[1]} | fold={folds} | k={neighbors}")
write_csv("ringkasan_dataset.csv", ["kelas", "jumlah_citra", "persen"],
          [(c, int(n), f"{n / len(labels) * 100:.2f}") for c, n in zip(classes, counts)])
write_csv("pembagian_fold.csv", ["fold", "n_latih", "n_uji"],
          [(i + 1, len(tr), len(te)) for i, (tr, te) in enumerate(cv.split(features, labels))])

fold_scores = cross_val_score(model, features, labels, cv=cv, scoring="accuracy")
predictions = cross_val_predict(model, features, labels, cv=cv)
write_csv("akurasi_per_fold.csv", ["fold", "akurasi"], [(i + 1, f"{s:.4f}") for i, s in enumerate(fold_scores)])
log(f"Akurasi rata-rata {folds}-Fold CV : {fold_scores.mean() * 100:.2f}% (std {fold_scores.std() * 100:.2f}%)")
log(f"Akurasi gabungan prediksi       : {accuracy_score(labels, predictions) * 100:.2f}%")

p, r, f1, sup = precision_recall_fscore_support(labels, predictions, labels=classes, zero_division=0)
rows = [(c, f"{a:.4f}", f"{b:.4f}", f"{d:.4f}", int(s)) for c, a, b, d, s in zip(classes, p, r, f1, sup)]
for avg in ("macro", "weighted"):
    pa, ra, fa, _ = precision_recall_fscore_support(labels, predictions, average=avg, zero_division=0)
    rows.append((f"{avg} avg", f"{pa:.4f}", f"{ra:.4f}", f"{fa:.4f}", int(sup.sum())))
write_csv("metrik_per_kelas.csv", ["kelas", "precision", "recall", "f1", "support"], rows)
log("\nMetrik per kelas (precision, recall, f1, support):")
for row in rows:
    log("  " + " | ".join(str(x) for x in row))

cm = confusion_matrix(labels, predictions, labels=classes)
write_csv("confusion_matrix.csv", ["aktual\\prediksi", *classes], [(c, *map(int, row)) for c, row in zip(classes, cm)])
log("\nConfusion matrix (baris = aktual, kolom = prediksi):")
log(cm)

errors = sorted(((classes[i], classes[j], int(cm[i, j])) for i in range(len(classes))
                 for j in range(len(classes)) if i != j and cm[i, j] > 0), key=lambda x: -x[2])
write_csv("pasangan_misklasifikasi.csv", ["aktual", "diprediksi", "jumlah"], errors)
log("\nPasangan misklasifikasi terbanyak: " + (", ".join(f"{a}->{b} ({n})" for a, b, n in errors[:5]) or "tidak ada"))

size = max(5, 0.5 * len(classes) + 3)
fig, ax = plt.subplots(figsize=(size, size))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(classes)), classes); ax.set_yticks(range(len(classes)), classes)
ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title("Confusion Matrix (gabungan seluruh fold)")
for i in range(len(classes)):
    for j in range(len(classes)):
        ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "gambar_confusion_matrix.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar([f"Fold {i + 1}" for i in range(folds)], fold_scores * 100, color="#4472C4")
ax.axhline(fold_scores.mean() * 100, color="red", ls="--", label=f"Rerata {fold_scores.mean() * 100:.2f}%")
ax.set_ylabel("Akurasi (%)"); ax.set_ylim(0, 105); ax.set_title("Akurasi per Fold"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "gambar_akurasi_per_fold.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(classes) + 3), 4))
ax.bar(classes, f1 * 100, color="#70AD47")
ax.set_ylabel("F1-Score (%)"); ax.set_ylim(0, 105); ax.set_title("F1-Score per Kelas")
fig.tight_layout(); fig.savefig(OUT / "gambar_f1_per_kelas.png", dpi=200); plt.close(fig)

(OUT / "log_eksekusi.txt").write_text("\n".join(log_lines), encoding="utf-8")
print(f"\nSelesai. Berkas tersimpan di: {OUT}")