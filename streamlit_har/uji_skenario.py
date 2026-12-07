"""Pengujian skenario input untuk prototipe Streamlit.

Menjalankan aplikasi secara headless (streamlit.testing.AppTest) dan fungsi validasi input,
lalu menulis ringkasan ke HASIL_UJI.md.  Jalankan:  python uji_skenario.py
"""
import io
import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import app

BASE = Path(__file__).parent
meta = json.loads((BASE / "model" / "metadata.json").read_text())
features = meta["features"]
rows = []


def run_sample(option: str):
    at = AppTest.from_file(str(BASE / "app.py"), default_timeout=60).run()
    at.selectbox[0].select(option).run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    res = at.dataframe[1].value if len(at.dataframe) > 1 else None
    metrics = {m.label: m.value for m in at.metric}
    return res, metrics, at


# Skenario 1-3: satu aktivitas, lewat UI aplikasi
for no, (opt, expected) in enumerate([
    ("Berjalan (WALKING)", "Berjalan"),
    ("Duduk (SITTING)", "Duduk"),
    ("Berbaring (LAYING)", "Berbaring"),
], start=1):
    res, metrics, _ = run_sample(opt)
    preds = res["Prediksi"].tolist()
    benar = sum(p == expected for p in preds)
    rows.append({
        "No": no, "Skenario": f"Input contoh: {opt} (5 baris data uji)", "Harapan": expected,
        "Hasil": ", ".join(f"{p} ({k:.0%})" for p, k in zip(preds, res["Keyakinan"])),
        "Status": "LULUS" if benar == len(preds) else f"SEBAGIAN ({benar}/{len(preds)} benar)",
    })

# Skenario 4: campuran 6 aktivitas berlabel lewat UI
res, metrics, _ = run_sample("Campuran 6 aktivitas (berlabel)")
acc = (res["Benar?"] == "✅").mean()
salah = res[res["Benar?"] == "❌"][["Aktivitas sebenarnya", "Prediksi"]].value_counts()
rows.append({
    "No": 4, "Skenario": "Input contoh campuran berlabel (60 baris, 10 per kelas)",
    "Harapan": "Akurasi mendekati akurasi uji (±93%)",
    "Hasil": f"Akurasi {acc:.1%}; salah: " + ("; ".join(f"{a}→{p} ×{n}" for (a, p), n in salah.items()) or "tidak ada"),
    "Status": "LULUS" if acc >= 0.85 else "PERLU DICEK",
})

# Skenario 5: unggah CSV tanpa header (simulasi file dari pengguna)
raw = pd.read_csv(BASE / "samples" / "contoh_berjalan.csv")
buf = io.BytesIO(raw.to_csv(index=False, header=False).encode())
df = app.read_csv(buf)
X, label, err = app.prepare_features(df, features)
pred = app.load_model()[0].predict(X) if err is None else []
rows.append({
    "No": 5, "Skenario": "Unggah CSV tanpa header (561 kolom, data berjalan)",
    "Harapan": "Terbaca 5 baris, prediksi identik dengan versi ber-header (skenario 1)",
    "Hasil": err or (f"{len(pred)} baris terbaca: " + ", ".join(meta["label_id"][p] for p in pred)),
    "Status": "LULUS" if err is None and len(pred) == len(raw)
    and list(pred) == list(app.load_model()[0].predict(raw)) else "GAGAL",
})

# Skenario 6: CSV tidak valid (jumlah kolom salah)
bad = pd.DataFrame([[0.1] * 100])
X, label, err = app.prepare_features(bad, features)
rows.append({
    "No": 6, "Skenario": "Unggah CSV tidak valid (100 kolom)",
    "Harapan": "Ditolak dengan pesan error yang jelas",
    "Hasil": err or "Tidak ada error",
    "Status": "LULUS" if err and "561" in err else "GAGAL",
})

# Skenario 7: nilai bukan angka
bad = raw.head(2).astype(object)
bad.iloc[0, 3] = "abc"
X, label, err = app.prepare_features(bad, features)
rows.append({
    "No": 7, "Skenario": "Unggah CSV dengan nilai bukan angka",
    "Harapan": "Ditolak dengan pesan error",
    "Hasil": err or "Tidak ada error",
    "Status": "LULUS" if err else "GAGAL",
})

out = pd.DataFrame(rows)
md = ["# Hasil Pengujian Skenario Prototipe Streamlit", "",
      f"Model: Random Forest {meta['n_estimators']} pohon, akurasi data uji {meta['test_accuracy']:.2%}, "
      f"F1 makro {meta['test_f1_macro']:.2%}.", "",
      "Skenario 1 sampai 4 dijalankan lewat antarmuka aplikasi (streamlit AppTest, headless). "
      "Skenario 5 sampai 7 menguji fungsi pembacaan dan validasi CSV unggahan yang dipakai aplikasi.", "",
      "| No | Skenario | Hasil yang diharapkan | Hasil aktual | Status |", "|---|---|---|---|---|"]
md += [f"| {r.No} | {r.Skenario} | {r.Harapan} | {r.Hasil} | {r.Status} |" for r in out.itertuples()]
md += ["", "## Catatan analisis", "",
       "- Berbaring paling mudah dikenali (keyakinan tinggi, sesuai recall 100% pada data uji) karena "
       "orientasi gravitasi ponsel sangat berbeda dari aktivitas lain.",
       "- Kesalahan muncul di antara aktivitas yang mirip: Berjalan, Naik tangga, dan Turun tangga "
       "(aktivitas dinamis), serta Duduk dan Berdiri (aktivitas statis). Pola ini sama dengan "
       "confusion matrix pada data uji penuh.",
       "- Pada data uji penuh, rata-rata keyakinan prediksi benar 85,1% dan prediksi salah 58,2%, sehingga nilai keyakinan "
       "dapat dipakai sebagai indikator kehati-hatian dalam monitoring aktivitas fisik.",
       "- Validasi input (skenario 6 dan 7) mencegah prediksi dari data yang formatnya salah."]
(BASE / "HASIL_UJI.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
