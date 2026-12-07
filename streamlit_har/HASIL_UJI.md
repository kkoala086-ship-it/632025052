# Hasil Pengujian Skenario Prototipe Streamlit

Model: Random Forest 200 pohon, akurasi data uji 92.98%, F1 makro 92.82%.

Skenario 1 sampai 4 dijalankan lewat antarmuka aplikasi (streamlit AppTest, headless). Skenario 5 sampai 7 menguji fungsi pembacaan dan validasi CSV unggahan yang dipakai aplikasi.

| No | Skenario | Hasil yang diharapkan | Hasil aktual | Status |
|---|---|---|---|---|
| 1 | Input contoh: Berjalan (WALKING) (5 baris data uji) | Berjalan | Berjalan (71%), Turun tangga (73%), Berjalan (91%), Berjalan (86%), Berjalan (96%) | SEBAGIAN (4/5 benar) |
| 2 | Input contoh: Duduk (SITTING) (5 baris data uji) | Duduk | Duduk (86%), Duduk (55%), Duduk (86%), Duduk (96%), Duduk (96%) | LULUS |
| 3 | Input contoh: Berbaring (LAYING) (5 baris data uji) | Berbaring | Berbaring (98%), Berbaring (98%), Berbaring (100%), Berbaring (80%), Berbaring (94%) | LULUS |
| 4 | Input contoh campuran berlabel (60 baris, 10 per kelas) | Akurasi mendekati akurasi uji (±93%) | Akurasi 93.3%; salah: Turun tangga→Naik tangga ×2; Berjalan→Turun tangga ×1; Berdiri→Duduk ×1 | LULUS |
| 5 | Unggah CSV tanpa header (561 kolom, data berjalan) | Terbaca 5 baris, prediksi identik dengan versi ber-header (skenario 1) | 5 baris terbaca: Berjalan, Turun tangga, Berjalan, Berjalan, Berjalan | LULUS |
| 6 | Unggah CSV tidak valid (100 kolom) | Ditolak dengan pesan error yang jelas | Jumlah kolom fitur tidak sesuai: ditemukan 100, dibutuhkan 561 (561 fitur UCI HAR, urutan sesuai features.txt). | LULUS |
| 7 | Unggah CSV dengan nilai bukan angka | Ditolak dengan pesan error | Terdapat 1 baris dengan nilai kosong atau bukan angka. | LULUS |

## Catatan analisis

- Berbaring paling mudah dikenali (keyakinan tinggi, sesuai recall 100% pada data uji) karena orientasi gravitasi ponsel sangat berbeda dari aktivitas lain.
- Kesalahan muncul di antara aktivitas yang mirip: Berjalan, Naik tangga, dan Turun tangga (aktivitas dinamis), serta Duduk dan Berdiri (aktivitas statis). Pola ini sama dengan confusion matrix pada data uji penuh.
- Pada data uji penuh, rata-rata keyakinan prediksi benar 85,1% dan prediksi salah 58,2%, sehingga nilai keyakinan dapat dipakai sebagai indikator kehati-hatian dalam monitoring aktivitas fisik.
- Validasi input (skenario 6 dan 7) mencegah prediksi dari data yang formatnya salah.
