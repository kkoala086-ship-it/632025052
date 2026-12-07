"""Melatih model Random Forest pada dataset UCI HAR dan menyimpan artefak untuk aplikasi Streamlit.

Pemakaian:
    python train_model.py --data "UCI HAR Dataset"

Folder --data harus berisi features.txt, activity_labels.txt, train/ dan test/
(struktur asli dataset UCI HAR).
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

RANDOM_STATE = 42
LABEL_ID = {
    "WALKING": "Berjalan",
    "WALKING_UPSTAIRS": "Naik tangga",
    "WALKING_DOWNSTAIRS": "Turun tangga",
    "SITTING": "Duduk",
    "STANDING": "Berdiri",
    "LAYING": "Berbaring",
}


def unique_feature_names(path: Path) -> list[str]:
    """features.txt memuat beberapa nama ganda (bandsEnergy); beri akhiran agar unik."""
    raw = pd.read_csv(path, sep=r"\s+", header=None, names=["idx", "name"])["name"].tolist()
    seen: dict[str, int] = {}
    names = []
    for n in raw:
        if n in seen:
            seen[n] += 1
            names.append(f"{n}__{seen[n]}")
        else:
            seen[n] = 0
            names.append(n)
    return names


def load_split(root: Path, split: str, features: list[str], labels: dict[int, str]):
    X = pd.read_csv(root / split / f"X_{split}.txt", sep=r"\s+", header=None, names=features)
    y = pd.read_csv(root / split / f"y_{split}.txt", header=None)[0].map(labels)
    subject = pd.read_csv(root / split / f"subject_{split}.txt", header=None)[0]
    return X, y, subject


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="UCI HAR Dataset")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    root, out = Path(args.data), Path(args.out)

    features = unique_feature_names(root / "features.txt")
    labels = pd.read_csv(root / "activity_labels.txt", sep=r"\s+", header=None, index_col=0)[1].to_dict()
    X_train, y_train, _ = load_split(root, "train", features, labels)
    X_test, y_test, subj_test = load_split(root, "test", features, labels)

    model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="macro")
    print(f"Akurasi uji: {acc:.4f} | F1 makro: {f1:.4f}")
    print(classification_report(y_test, pred, digits=4))

    (out / "model").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model" / "rf_har.joblib", compress=3)
    meta = {
        "features": features,
        "classes": list(model.classes_),
        "label_id": LABEL_ID,
        "n_estimators": 200,
        "random_state": RANDOM_STATE,
        "test_accuracy": round(acc, 4),
        "test_f1_macro": round(f1, 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    (out / "model" / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    # Contoh input untuk aplikasi: diambil dari data UJI (tidak dilihat model saat latih).
    rng = np.random.default_rng(RANDOM_STATE)
    samples = out / "samples"
    samples.mkdir(exist_ok=True)
    for eng, fname in [("WALKING", "contoh_berjalan"), ("SITTING", "contoh_duduk"), ("LAYING", "contoh_berbaring")]:
        idx = rng.choice(np.where(y_test.values == eng)[0], size=5, replace=False)
        X_test.iloc[idx].to_csv(samples / f"{fname}.csv", index=False)
    # Campuran berlabel: 10 baris per kelas, kolom 'label' sebagai kunci jawaban.
    mix_idx = np.concatenate([rng.choice(np.where(y_test.values == c)[0], 10, replace=False) for c in model.classes_])
    mix = X_test.iloc[mix_idx].copy()
    mix["label"] = y_test.iloc[mix_idx].values
    mix.sample(frac=1, random_state=RANDOM_STATE).to_csv(samples / "contoh_campuran_berlabel.csv", index=False)
    print("Artefak tersimpan di", out.resolve())


if __name__ == "__main__":
    main()
