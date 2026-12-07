# Prototipe Streamlit: Klasifikasi Aktivitas Manusia (UCI HAR)

Aplikasi web sederhana untuk memprediksi aktivitas manusia (berjalan, naik tangga, turun tangga,
duduk, berdiri, berbaring) dari 561 fitur sensor smartphone dataset UCI HAR, memakai model
Random Forest terlatih (200 pohon, random_state=42, akurasi data uji 92,98%, F1 makro 92,82%).

## Isi folder

| File | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit (input contoh + unggah CSV, tabel prediksi, probabilitas, confusion matrix) |
| `train_model.py` | Melatih ulang Random Forest dan membuat file contoh di `samples/` |
| `model/rf_har.joblib`, `model/metadata.json` | Model terlatih dan metadata (nama fitur, kelas, metrik) |
| `samples/*.csv` | Input contoh dari data uji: berjalan, duduk, berbaring (5 baris), campuran berlabel (60 baris) |
| `uji_skenario.py` | Pengujian otomatis 7 skenario, hasil ditulis ke `HASIL_UJI.md` |
| `HASIL_UJI.md` | Dokumentasi hasil uji skenario |
| `screenshots/` | Tangkapan layar aplikasi untuk tiap skenario contoh |

## Cara menjalankan (lokal)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Buka http://localhost:8501 di browser.

Menjalankan pengujian skenario: `python uji_skenario.py`

## Melatih ulang model

Unduh dataset dari https://archive.ics.uci.edu/dataset/240 lalu ekstrak `UCI HAR Dataset`, kemudian:
```bash
python train_model.py --data "UCI HAR Dataset" --out .
```
Lakukan ini juga bila versi scikit-learn Anda berbeda dari `requirements.txt`, karena file
`.joblib` hanya dijamin terbaca oleh versi scikit-learn yang sama.

## Format CSV unggahan

- 561 kolom fitur UCI HAR, dengan header sesuai `features.txt` (seperti file di `samples/`)
  atau tanpa header dengan urutan kolom yang sama.
- Kolom `label` opsional (nama aktivitas dalam bahasa Inggris, misalnya `WALKING`) untuk
  menampilkan akurasi dan confusion matrix.
- Nilai fitur sudah ternormalisasi ke rentang [-1, 1]; aplikasi memberi peringatan jika ada
  nilai di luar rentang dan menolak file dengan jumlah kolom salah atau nilai bukan angka.

## Asumsi dan batasan

- Aplikasi menerima **fitur yang sudah diekstraksi** (561 fitur), bukan sinyal mentah
  akselerometer/giroskop. Ekstraksi fitur dari sinyal mentah belum dibuat.
- Data diambil dari mirror GitHub dataset UCI HAR (situs UCI tidak bisa diakses dari lingkungan
  pengerjaan); jumlah baris dan kolom sama dengan dataset asli (7.352 latih, 2.947 uji, 561 fitur).
- Hiperparameter Random Forest memakai default scikit-learn dengan 200 pohon. Jika notebook
  Colab memakai hiperparameter lain, latih ulang dengan pengaturan yang sama agar angka di
  laporan konsisten.
