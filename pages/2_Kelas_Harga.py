import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Kelas Harga", page_icon="🏷️", layout="wide")

KELAS = {"rendah": "≤ S$100 per malam", "sedang": "S$101 - S$233 per malam", "tinggi": "> S$233 per malam"}
WARNA = {"rendah": "#70AD47", "sedang": "#A6A6A6", "tinggi": "#ED7D31"}
LISENSI = {"none": "Tanpa lisensi", "registered_code": "Kode registrasi", "serviced_apartment": "Apartemen servis"}


@st.cache_resource
def load_model():
    return joblib.load("models/svm_kelas_harga.joblib")


@st.cache_data
def load_reference():
    return pd.read_csv("data/listing_klasifikasi.csv")


model = load_model()
ref = load_reference()
FEATURES = list(model.feature_names_in_)

st.title("Prediksi Kelas Harga Listing")
st.caption("Pendekatan klasifikasi · Albert Sanders (00000160681)")
st.markdown(
    "Model **SVM kernel RBF (C = 10, gamma = 0,01)** memprediksi kelas harga sebuah listing dari 46 atributnya "
    "(tanpa memakai harga). Isi atribut utama di sidebar; atribut lain otomatis diisi median atau modus listing "
    "dengan tipe kamar yang sama."
)

with st.sidebar:
    st.header("Atribut listing")
    room = st.selectbox("Tipe kamar", ["Entire home/apt", "Private room", "Shared room", "Hotel room"])
    same = ref[ref["room_type"] == room]
    med = same.median(numeric_only=True)
    mode = same.mode().iloc[0]
    region = st.selectbox("Wilayah", sorted(ref["neighbourhood_group_cleansed"].unique()),
                          index=sorted(ref["neighbourhood_group_cleansed"].unique()).index(mode["neighbourhood_group_cleansed"]))
    accommodates = st.number_input("Kapasitas tamu", 1, 16, int(med["accommodates"]))
    bedrooms = st.number_input("Kamar tidur", 0, 11, int(med["bedrooms"]))
    beds = st.number_input("Tempat tidur", 0, 20, int(med["beds"]))
    bathrooms = st.number_input("Kamar mandi", 0.0, 9.0, float(med["bathrooms"]), 0.5)
    shared_bath = st.checkbox("Kamar mandi bersama", value=bool(mode["shared_bath"]))
    amenities = st.slider("Jumlah fasilitas", 0, 84, int(med["amenities_count"]))
    min_nights = st.number_input("Minimum menginap (malam)", 1, 730, int(med["minimum_nights"]))
    avail = st.slider("Hari tersedia dalam 365 hari", 0, 365, int(med["availability_365"]))
    n_reviews = st.number_input("Jumlah ulasan", 0, 908, int(med["number_of_reviews"]))
    rating = st.slider("Rating rata-rata", 1.0, 5.0, 4.8, 0.05, disabled=n_reviews == 0)
    host_n = st.number_input("Jumlah listing milik host", 1, 540, int(med["host_listings_count"]))
    lic = st.selectbox("Jenis lisensi", list(LISENSI), format_func=LISENSI.get,
                       index=list(LISENSI).index(mode["license_type"]))
    instant = st.checkbox("Instant bookable", value=bool(mode["instant_bookable"]))
    superhost = st.checkbox("Superhost", value=bool(mode["host_is_superhost"]))

# Baris input: mulai dari median/modus listing sejenis, lalu timpa dengan isian pengguna.
x = {c: (mode[c] if c not in med.index or ref[c].nunique() <= 2 else med[c]) for c in FEATURES}
x.update({"room_type": room, "neighbourhood_group_cleansed": region, "accommodates": accommodates, "bedrooms": bedrooms,
          "beds": beds, "bathrooms": bathrooms, "shared_bath": int(shared_bath), "amenities_count": amenities,
          "minimum_nights": min_nights, "long_stay_only": int(min_nights >= 30), "availability_365": avail,
          "number_of_reviews": n_reviews, "has_reviews": int(n_reviews > 0), "license_type": lic,
          "instant_bookable": int(instant), "host_is_superhost": int(superhost), "host_listings_count": host_n,
          "host_total_listings_count": host_n, "calculated_host_listings_count": host_n,
          "calculated_host_listings_count_entire_homes": host_n if room == "Entire home/apt" else 0,
          "calculated_host_listings_count_private_rooms": host_n if room == "Private room" else 0,
          "calculated_host_listings_count_shared_rooms": host_n if room == "Shared room" else 0})
for c in ("availability_30", "availability_60", "availability_90"):
    x[c] = min(x[c], avail)
if n_reviews == 0:
    for c in [c for c in FEATURES if c.startswith("review_scores_")] + ["days_since_last_review"]:
        x[c] = np.nan
    x.update({"number_of_reviews_ltm": 0, "number_of_reviews_l30d": 0, "reviews_per_month": 0})
else:
    x["review_scores_rating"] = rating
    x["number_of_reviews_ltm"] = min(x["number_of_reviews_ltm"], n_reviews)
    x["number_of_reviews_l30d"] = min(x["number_of_reviews_l30d"], x["number_of_reviews_ltm"])
X_new = pd.DataFrame([x])[FEATURES]

pred = model.predict(X_new)[0]
proba = pd.DataFrame({"Kelas": model.classes_, "Peluang": model.predict_proba(X_new)[0]})

tab1, tab2 = st.tabs(["Hasil prediksi", "Evaluasi model"])

with tab1:
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.metric("Kelas harga yang diprediksi", pred.upper())
        st.markdown(f"Perkiraan rentang harga: **{KELAS[pred]}**")
        st.caption("Batas kelas berasal dari tertil harga 2.661 listing: rendah ≤ S$100, sedang S$101-233, tinggi > S$233.")
    with c2:
        chart = alt.Chart(proba).mark_bar().encode(
            x=alt.X("Peluang:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Kelas:N", sort=list(KELAS), title=None),
            color=alt.Color("Kelas:N", scale=alt.Scale(domain=list(WARNA), range=list(WARNA.values())), legend=None),
            tooltip=["Kelas", alt.Tooltip("Peluang:Q", format=".1%")])
        st.altair_chart(chart.properties(height=180), width="stretch")
    with st.expander("Lihat seluruh 46 atribut yang dikirim ke model"):
        st.dataframe(X_new.T.rename(columns={0: "nilai"}).astype(str), width="stretch")

with tab2:
    st.markdown(
        "**Metode evaluasi:** data dibagi 80% latih dan 20% uji secara berstrata. Hyperparameter dipilih dengan "
        "5-fold stratified cross validation (macro F1), lalu model diuji sekali pada data uji. Karena ketiga kelas "
        "berukuran hampir sama, akurasi dan macro F1 sama-sama layak dipakai; AUC menilai kualitas peluang prediksi."
    )
    st.dataframe(pd.read_csv("data/evaluasi_klasifikasi.csv"), hide_index=True, width="stretch")
    cm = pd.read_csv("data/confusion_svm.csv")
    heat = alt.Chart(cm).mark_rect().encode(
        x=alt.X("Prediksi:N", sort=list(KELAS)), y=alt.Y("Aktual:N", sort=list(KELAS)),
        color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="blues"), legend=None))
    text = alt.Chart(cm).mark_text(fontSize=14).encode(
        x=alt.X("Prediksi:N", sort=list(KELAS)), y=alt.Y("Aktual:N", sort=list(KELAS)), text="Jumlah:Q")
    st.markdown("**Confusion matrix SVM pada data uji (533 listing)**")
    st.altair_chart((heat + text).properties(height=240, width=320))
    st.markdown(
        "Akurasi latih SVM sekitar 0,90 dan akurasi validasi silang sekitar 0,83, dengan akurasi uji sekitar 0,82. "
        "Selisihnya kecil dan kurva validasi menunjukkan C = 10 berada di puncak skor validasi, sehingga model tergolong "
        "**good fit**. Model deploy dilatih ulang dengan seluruh 2.661 listing memakai hyperparameter yang sama."
    )
