import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fasilitas dan Rating", page_icon="⭐", layout="wide")
MIN_N = 20  # jumlah listing minimum agar peluang yang ditampilkan cukup stabil


@st.cache_data
def load_data():
    tx = pd.read_csv("data/transaksi_fasilitas.csv")
    rules = pd.read_csv("data/aturan_kuat.csv")
    rules["items"] = rules["anteseden"].str.split(", ").apply(frozenset)
    return tx, rules


tx, rules = load_data()
ITEMS = sorted(c for c in tx.columns if c not in ("RATING_TINGGI", "room_type"))

st.title("Fasilitas dan Peluang Rating Tinggi")
st.caption("Pendekatan association rules · Zahran Arkana (00000155141)")
st.markdown(
    "Setiap listing dengan minimal 3 ulasan diperlakukan sebagai satu transaksi, dan setiap fasilitas sebagai item. "
    "Listing ber-rating minimal 4,8 diberi item **RATING_TINGGI**. Pilih kombinasi fasilitas untuk melihat "
    "seberapa besar peluang listing dengan kombinasi itu ber-rating tinggi."
)

with st.sidebar:
    st.header("Pilih fasilitas")
    room = st.selectbox("Tipe kamar", ["Semua tipe", "Entire home/apt", "Private room"])
    chosen = st.multiselect("Fasilitas yang dimiliki listing", ITEMS, default=["Gym", "Sampo"])

data = tx if room == "Semua tipe" else tx[tx["room_type"] == room]
base_rate = data["RATING_TINGGI"].mean()
has = data[chosen].all(axis=1) if chosen else pd.Series(True, index=data.index)
n = int(has.sum())
conf = data.loc[has, "RATING_TINGGI"].mean() if n else float("nan")

tab1, tab2, tab3 = st.tabs(["Simulasi kombinasi", "Aturan asosiasi kuat", "Evaluasi model"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listing dengan kombinasi ini", f"{n}")
    c2.metric("Peluang rating tinggi (confidence)", f"{conf:.1%}" if n else "-")
    c3.metric("Base rate (tanpa syarat)", f"{base_rate:.1%}")
    c4.metric("Lift", f"{conf / base_rate:.2f}" if n else "-",
              help="Lift > 1 berarti kombinasi ini lebih sering muncul pada listing ber-rating tinggi.")
    if n < MIN_N:
        st.warning(f"Hanya {n} listing yang memiliki kombinasi ini, sehingga peluangnya belum stabil. "
                   f"Kurangi jumlah fasilitas yang dipilih (disarankan minimal {MIN_N} listing).")

    st.subheader("Fasilitas tambahan yang paling menaikkan peluang")
    rows = []
    for it in ITEMS:
        if it in chosen:
            continue
        m = has & data[it].astype(bool)
        if m.sum() >= MIN_N:
            p = data.loc[m, "RATING_TINGGI"].mean()
            rows.append({"Tambahkan": it, "Listing": int(m.sum()), "Peluang rating tinggi": p, "Lift": p / base_rate})
    add = pd.DataFrame(rows)
    if len(add):
        add = add.sort_values("Lift", ascending=False).head(8)
        bar = alt.Chart(add).mark_bar(color="#2E75B6").encode(
            x=alt.X("Peluang rating tinggi:Q", title="Peluang rating tinggi", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Tambahkan:N", sort="-x", title=None),
            tooltip=["Tambahkan", "Listing", alt.Tooltip("Peluang rating tinggi:Q", format=".1%"), alt.Tooltip("Lift:Q", format=".2f")])
        rule = alt.Chart(pd.DataFrame({"x": [base_rate]})).mark_rule(color="#C0504D", strokeDash=[5, 3], strokeWidth=2.5).encode(
            x=alt.X("x:Q", title="Peluang rating tinggi"))
        st.altair_chart((bar + rule).properties(height=300), width="stretch")
        st.caption("Garis merah putus-putus menandai base rate. Hanya kombinasi dengan minimal 20 listing yang ditampilkan.")
    else:
        st.info("Tidak ada fasilitas tambahan dengan jumlah listing yang cukup untuk kombinasi ini.")

with tab2:
    st.markdown("Aturan **{fasilitas} → RATING_TINGGI** yang lolos filter: support ≥ 0,05, confidence ≥ 0,5, "
                "lift ≥ 1,3, dan improvement ≥ 0,05 (dihitung pada seluruh 836 listing).")
    f1, f2 = st.columns(2)
    min_lift = f1.slider("Lift minimum", 1.3, 2.2, 1.3, 0.05)
    only_match = f2.checkbox("Hanya aturan yang dipenuhi kombinasi di sidebar", value=False)
    view = rules[rules["lift"] >= min_lift]
    if only_match:
        view = view[view["items"].apply(lambda s: s <= set(chosen))]
    st.write(f"{len(view)} aturan ditampilkan.")
    st.dataframe(
        view.drop(columns=["items"]).sort_values(["lift", "support"], ascending=False).rename(columns={
            "anteseden": "Jika listing memiliki ...", "panjang": "Jumlah item", "n": "Listing dengan kombinasi", "support": "Support",
            "confidence": "Confidence", "lift": "Lift", "improvement": "Improvement", "p_fisher": "p (Fisher)"}),
        hide_index=True, width="stretch",
        column_config={"Support": st.column_config.NumberColumn(format="%.3f"),
                       "Confidence": st.column_config.NumberColumn(format="%.3f"),
                       "Lift": st.column_config.NumberColumn(format="%.2f"),
                       "Improvement": st.column_config.NumberColumn(format="%.3f"),
                       "p (Fisher)": st.column_config.NumberColumn(format="%.1e")})

with tab3:
    st.markdown(
        "**Metode evaluasi:** support, confidence, lift, improvement, dan uji eksak Fisher. Untuk menguji apakah aturan "
        "berlaku di luar data tempat aturan ditemukan, listing dibagi 70% (data latih) dan 30% (data uji): aturan dicari pada "
        "data latih, lalu confidence dan lift-nya dihitung ulang pada data uji."
    )
    st.dataframe(pd.read_csv("data/ringkasan_validasi_aturan.csv"), hide_index=True, width="stretch")
    st.subheader("Pengaruh support minimum (diagnosis underfit dan overfit)")
    st.dataframe(pd.read_csv("data/evaluasi_aturan.csv"), hide_index=True, width="stretch")
    st.markdown(
        "Support minimum yang terlalu kecil menghasilkan sangat banyak aturan dengan penurunan confidence terbesar di data uji "
        "(overfit). Support minimum yang terlalu besar hampir tidak menghasilkan aturan (underfit). Support 0,05 memberi "
        "keseimbangan: ratusan aturan, dan hampir semuanya tetap ber-lift di atas 1 pada data uji."
    )
