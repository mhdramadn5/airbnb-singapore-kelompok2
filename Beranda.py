import os

import streamlit as st

st.set_page_config(page_title="Airbnb Singapura - Kelompok 2", page_icon="🏙️", layout="wide")

st.title("Analisis Pasar Airbnb Singapura")
st.caption("Final Project IS388 Data Analysis · Kelompok 2 · Universitas Multimedia Nusantara · Semester Ganjil 2026/2027")

st.markdown(
    """
Aplikasi ini menerapkan empat model dari final project kami pada data **Inside Airbnb Singapura**
(snapshot 29 Juni 2024). Setiap halaman memuat satu pendekatan analisis, lengkap dengan simulasi
untuk mencoba model dan ringkasan evaluasinya.
"""
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Listing mentah", "3.540")
c2.metric("Listing setelah preparation", "2.661")
c3.metric("Ulasan tamu", "38.315")
c4.metric("Pendekatan analisis", "4")

st.subheader("Halaman aplikasi")
st.markdown(
    """
| Halaman | Pendekatan | Model | Penanggung jawab |
|---|---|---|---|
| Segmentasi Listing | Clustering | K-Means (k = 5) | Tifanny Kayla (00000162388) |
| Kelas Harga | Klasifikasi | SVM RBF (C = 10, gamma = 0,01) | Albert Sanders (00000160681) |
| Prakiraan Permintaan | Time series | SARIMAX(1,1,0)(1,0,1)12 + dummy COVID-19 | Muhammad Ramadhan (00000164959) |
| Fasilitas dan Rating | Association rules | Apriori dan FP-Growth (hasil identik) | Zahran Arkana (00000155141) |
"""
)

PAGES = [
    ("pages/1_Segmentasi_Listing.py", "Segmentasi Listing: tentukan segmen pasar sebuah listing", "🧩"),
    ("pages/2_Kelas_Harga.py", "Kelas Harga: prediksi kelas harga rendah, sedang, atau tinggi", "🏷️"),
    ("pages/3_Prakiraan_Permintaan.py", "Prakiraan Permintaan: prakiraan volume ulasan bulanan", "📈"),
    ("pages/4_Fasilitas_dan_Rating.py", "Fasilitas dan Rating: kombinasi fasilitas pada listing ber-rating tinggi", "⭐"),
]
for path, label, icon in PAGES:
    if os.path.exists(path):  # tautan hanya ditampilkan untuk halaman yang tersedia di repository
        st.page_link(path, label=label, icon=icon)

st.divider()
st.caption(
    "Sumber data: Inside Airbnb (2024), Singapore listings, calendar, and reviews. "
    "Seluruh hasil bersifat asosiasi dan didasarkan pada harga tawaran, bukan tarif yang benar-benar dibayar tamu."
)
