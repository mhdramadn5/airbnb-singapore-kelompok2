import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Segmentasi Listing", page_icon="🧩", layout="wide")

K_COLORS = {"K1": "#7F7F7F", "K2": "#2E75B6", "K3": "#70AD47", "K4": "#ED7D31", "K5": "#7E3FA6"}
SEGMEN = {
    "K1": ("Kamar co-living berbiaya rendah",
           "Kamar untuk 1 tamu dengan kamar mandi bersama, sebagian besar berminimum 30 malam, dikelola segelintir operator co-living."),
    "K2": ("Kamar privat ekonomis dari host kecil",
           "Kamar privat murah untuk sewa bulanan, dikelola banyak host kecil, dan lebih dari separuhnya belum pernah diulas."),
    "K3": ("Menginap fleksibel jangka pendek",
           "Unit yang menerima masa inap singkat (median 2 malam), banyak berlisensi apartemen servis, dan paling sering diulas."),
    "K4": ("Unit utuh milik operator portofolio besar",
           "Unit utuh dengan fasilitas terbanyak, dikelola operator dengan ratusan listing, dan sebagian besar belum diulas."),
    "K5": ("Unit besar untuk grup atau keluarga",
           "Unit 3 kamar tidur untuk sekitar 6 tamu dengan harga total tertinggi, tetapi harga per tamu relatif hemat."),
}
LABEL = {"accommodates": "Kapasitas tamu", "bedrooms": "Kamar tidur", "beds": "Tempat tidur", "bathrooms": "Kamar mandi",
         "price": "Harga per malam (S$)", "minimum_nights": "Minimum menginap (malam)", "amenities_count": "Jumlah fasilitas",
         "host_listings_count": "Jumlah listing milik host", "availability_365": "Hari tersedia (365 hari)",
         "number_of_reviews": "Jumlah ulasan"}


@st.cache_resource
def load_model():
    return joblib.load("models/kmeans_segmen.joblib")


@st.cache_data
def load_listings():
    return pd.read_csv("data/segmen_listing.csv")


bundle = load_model()
seg = load_listings()

st.title("Segmentasi Listing")
st.caption("Pendekatan clustering · Tifanny Kayla (00000162388)")
st.markdown(
    "Model **K-Means (k = 5)** mengelompokkan 2.661 listing berdasarkan 10 variabel: ukuran unit, harga, aturan menginap, "
    "fasilitas, skala host, ketersediaan, dan jumlah ulasan. Isi atribut sebuah listing di sidebar untuk melihat segmennya."
)

with st.sidebar:
    st.header("Atribut listing")
    med = seg.median(numeric_only=True)
    inp = {
        "accommodates": st.number_input(LABEL["accommodates"], 1, 16, int(med["accommodates"])),
        "bedrooms": st.number_input(LABEL["bedrooms"], 0, 11, int(med["bedrooms"])),
        "beds": st.number_input(LABEL["beds"], 0, 20, int(med["beds"])),
        "bathrooms": st.number_input(LABEL["bathrooms"], 0.0, 9.0, float(med["bathrooms"]), 0.5),
        "price": st.number_input(LABEL["price"], 19, 1040, int(med["price"])),
        "minimum_nights": st.number_input(LABEL["minimum_nights"], 1, 730, int(med["minimum_nights"])),
        "amenities_count": st.slider(LABEL["amenities_count"], 0, 84, int(med["amenities_count"])),
        "host_listings_count": st.number_input(LABEL["host_listings_count"], 1, 540, int(med["host_listings_count"])),
        "availability_365": st.slider(LABEL["availability_365"], 0, 365, int(med["availability_365"])),
        "number_of_reviews": st.number_input(LABEL["number_of_reviews"], 0, 908, int(med["number_of_reviews"])),
    }

# Transformasi sama seperti saat pelatihan: log1p untuk harga dan variabel yang menceng, lalu z-score.
row = pd.DataFrame([inp])
row["log_price"] = np.log1p(row["price"])
X_new = row[bundle["clu_vars"]].copy()
X_new[bundle["log_vars"]] = np.log1p(X_new[bundle["log_vars"]])
z = bundle["scaler"].transform(X_new)
label = bundle["mapping"][int(bundle["kmeans"].predict(z)[0])]
dist = np.linalg.norm(bundle["kmeans"].cluster_centers_ - z, axis=1)
pc = bundle["pca"].transform(z)[0]

tab1, tab2, tab3 = st.tabs(["Hasil segmentasi", "Profil segmen", "Evaluasi model"])

with tab1:
    nama, desk = SEGMEN[label]
    st.success(f"Listing ini masuk segmen **{label} - {nama}**")
    st.write(desk)
    jarak = pd.DataFrame({"Segmen": [bundle["mapping"][i] for i in range(len(dist))], "Jarak ke pusat": dist}).sort_values("Segmen")
    c1, c2 = st.columns([1.6, 1])
    with c1:
        pts = alt.Chart(seg).mark_circle(size=14, opacity=0.45).encode(
            x=alt.X("pc1:Q", title="Komponen utama 1"), y=alt.Y("pc2:Q", title="Komponen utama 2"),
            color=alt.Color("cluster:N", scale=alt.Scale(domain=list(K_COLORS), range=list(K_COLORS.values())), title="Segmen"),
            tooltip=["cluster", "room_type", alt.Tooltip("price:Q", title="harga S$")])
        me = alt.Chart(pd.DataFrame({"pc1": [pc[0]], "pc2": [pc[1]]})).mark_point(
            shape="diamond", size=320, filled=True, color="black").encode(x="pc1:Q", y="pc2:Q")
        st.altair_chart((pts + me).properties(height=380), width="stretch")
        st.caption("Peta PCA 2 dimensi dari 10 variabel terstandardisasi. Belah ketupat hitam adalah listing yang diisi di sidebar.")
    with c2:
        st.markdown("**Jarak ke pusat setiap segmen** (makin kecil makin mirip)")
        st.dataframe(jarak.round(2), hide_index=True, width="stretch")

with tab2:
    prof = seg.groupby("cluster").agg(
        listing=("price", "size"), harga_median=("price", "median"), kapasitas=("accommodates", "median"),
        kamar_tidur=("bedrooms", "median"), min_menginap=("minimum_nights", "median"),
        fasilitas=("amenities_count", "median"), listing_per_host=("host_listings_count", "median"),
        ulasan=("number_of_reviews", "median"))
    prof.insert(1, "porsi (%)", (prof["listing"] / prof["listing"].sum() * 100).round(1))
    prof.insert(0, "nama segmen", [SEGMEN[k][0] for k in prof.index])
    st.dataframe(prof, width="stretch")
    st.caption("Nilai adalah median per segmen, kecuali jumlah dan porsi listing.")

with tab3:
    st.markdown(
        "**Metode evaluasi:** clustering tidak memiliki label, sehingga dinilai dengan validasi internal "
        "(inertia, silhouette, Davies-Bouldin, Calinski-Harabasz) dan stabilitas (Adjusted Rand Index pada sampel ulang 80%)."
    )
    st.dataframe(pd.read_csv("data/evaluasi_clustering.csv"), hide_index=True, width="stretch")
    st.markdown(
        "k = 2 sampai 4 menggabungkan segmen yang berbeda secara bisnis (underfit), sedangkan k ≥ 7 menghasilkan klaster "
        "kecil berisi sekitar 25-30 listing dan kurang stabil (overfit). k = 5 dipilih sebagai titik tengah yang masih dapat "
        "ditafsirkan; silhouette sekitar 0,2 menunjukkan batas antar-segmen tidak tegas."
    )
