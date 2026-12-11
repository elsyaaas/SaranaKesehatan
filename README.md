# Pengelompokan Provinsi di Indonesia Berdasarkan Ketersediaan Sarana Kesehatan Desa Menggunakan K-Means

Aplikasi web (Streamlit) yang mengelompokkan 38 provinsi di Indonesia berdasarkan jumlah desa/kelurahan yang memiliki sarana kesehatan, menggunakan algoritma **K-Means Clustering**.

- **Sumber data:** BPS, Pendataan Potensi Desa (Podes) 2025 — *Jumlah Desa/Kelurahan yang Memiliki Sarana Kesehatan Menurut Provinsi*
- **Indikator (7):** rumah sakit, puskesmas, puskesmas pembantu, apotek, klinik utama, balai kesehatan, klinik pratama
- **Preprocessing:** baris `Indonesia` dikeluarkan, tanda strip (–) dianggap 0, `StandardScaler`
- **Model:** K-Means (`k-means++`, `n_init=10`, `max_iter=300`, `random_state=42`), K = 2–5, evaluasi Silhouette Score

## Hasil (K = 3)

| Cluster | Kategori | Jumlah | Anggota |
|---|---|---|---|
| 1 | Tinggi | 3 | Jawa Barat, Jawa Tengah, Jawa Timur |
| 2 | Rendah | 34 | Provinsi lainnya |
| 3 | Tersendiri | 1 | Sumatera Utara |

Silhouette Score 0,759 · inertia 47,77 · konvergen dalam 2 iterasi.

## Fitur

- Upload dataset (`.xlsx`, `.xls`, `.csv`; baris pertama = header, kolom pertama = provinsi)
- Tabel hasil pengelompokan dengan filter kategori
- Grafik jumlah provinsi per kategori
- Prediksi kategori data baru (7 indikator)
- Hasil clustering dan visualisasi (Silhouette per K, PCA) untuk K = 2–5

## Struktur

```
├── app.py
├── requirements.txt
└── README.md
```

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Upload `app.py`, `requirements.txt`, dan `README.md` ke repository GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan GitHub.
3. Klik **Create app**, pilih repository dan branch, isi **Main file path** dengan `app.py`.
4. Klik **Deploy**.

## Catatan

Data berupa jumlah desa/kelurahan yang memiliki sarana (bukan jumlah unit, tenaga kesehatan, atau kualitas layanan), sehingga provinsi besar cenderung masuk kategori tinggi. Kategori bersifat relatif, bukan penilaian mutu layanan.
