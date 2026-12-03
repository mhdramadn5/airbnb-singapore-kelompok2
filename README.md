# Analisis Pasar Airbnb Singapura - Kelompok 2

Aplikasi Streamlit untuk final project **IS388 Data Analysis** (Universitas Multimedia Nusantara, Semester Ganjil 2026/2027).
Data: Inside Airbnb Singapura, snapshot 29 Juni 2024.

| Halaman | Pendekatan | Model | Penanggung jawab |
|---|---|---|---|
| Segmentasi Listing | Clustering | K-Means (k = 5) | Tifanny Kayla (00000162388) |
| Kelas Harga | Klasifikasi | SVM RBF (C = 10, gamma = 0,01) | Albert Sanders (00000160681) |
| Prakiraan Permintaan | Time series | SARIMAX(1,1,0)(1,0,1)12 + dummy COVID-19 | Muhammad Ramadhan (00000164959) |
| Fasilitas dan Rating | Association rules | Apriori dan FP-Growth (hasil identik) | Zahran Arkana (00000155141) |

## Struktur folder

```
Beranda.py                  halaman beranda (main file)
pages/                      satu halaman per pendekatan
models/                     model yang sudah dilatih (joblib)
data/                       data ringkas dan hasil evaluasi untuk aplikasi
requirements.txt            library yang dipasang Streamlit Community Cloud
```

## Menjalankan secara lokal

```
pip install -r requirements.txt
streamlit run Beranda.py
```
