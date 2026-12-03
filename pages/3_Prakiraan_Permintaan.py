import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Prakiraan Permintaan", page_icon="📈", layout="wide")

BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
ORDER, SEASONAL = (1, 1, 0), (1, 0, 1, 12)


def covid_dummy(idx):
    """1 untuk Maret 2020 - Maret 2022 (periode pembatasan COVID-19), 0 di luar periode itu."""
    return pd.DataFrame({"covid": ((idx >= "2020-03-01") & (idx <= "2022-03-01")).astype(float)}, index=idx)


@st.cache_data
def load_series():
    s = pd.read_csv("data/ulasan_bulanan.csv", parse_dates=["bulan"]).set_index("bulan")["ulasan"].astype(float)
    s.index.freq = "MS"
    return s


@st.cache_resource
def fit_model(values, start):
    y = pd.Series(values, index=pd.date_range(start, periods=len(values), freq="MS"))
    return SARIMAX(np.log(y), exog=covid_dummy(y.index), order=ORDER, seasonal_order=SEASONAL).fit(disp=False)


y = load_series()
model = fit_model(tuple(y.values), str(y.index[0].date()))

st.title("Prakiraan Permintaan Bulanan")
st.caption("Pendekatan time series · Muhammad Ramadhan (00000164959)")
st.markdown(
    "Permintaan diwakili oleh **jumlah ulasan per bulan**. Model **SARIMAX(1,1,0)(1,0,1)12** dilatih pada log jumlah ulasan "
    "Januari 2015 - Mei 2024, dengan dummy COVID-19 sebagai variabel eksogen. Model dilatih ulang langsung di aplikasi ini."
)

with st.sidebar:
    st.header("Pengaturan prakiraan")
    horizon = st.slider("Jumlah bulan ke depan", 1, 24, 12)
    level = st.radio("Interval prediksi", ["80%", "95%"], horizontal=True)
    start_year = st.select_slider("Tampilkan data aktual sejak", options=list(range(2015, 2024)), value=2019)

alpha = 0.20 if level == "80%" else 0.05
fut_idx = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
fc = model.get_forecast(horizon, exog=covid_dummy(fut_idx))
ci = np.exp(fc.conf_int(alpha=alpha))
forecast = pd.DataFrame({"bulan": fut_idx, "prakiraan": np.exp(fc.predicted_mean).values,
                         "bawah": ci.iloc[:, 0].values, "atas": ci.iloc[:, 1].values})

tab1, tab2, tab3 = st.tabs(["Prakiraan", "Pola musiman", "Evaluasi model"])

with tab1:
    last12 = y.iloc[-12:].sum()
    next12 = forecast["prakiraan"].iloc[:12].sum() if horizon >= 12 else None
    m1, m2, m3 = st.columns(3)
    m1.metric("Ulasan 12 bulan terakhir (Jun 2023 - Mei 2024)", f"{last12:,.0f}".replace(",", "."))
    if next12 is not None:
        m2.metric("Prakiraan 12 bulan berikutnya", f"{next12:,.0f}".replace(",", "."), f"{next12 / last12 - 1:+.1%}")
    else:
        m2.metric("Prakiraan total horizon", f"{forecast['prakiraan'].sum():,.0f}".replace(",", "."))
    m3.metric("Efek periode COVID-19", f"{np.exp(model.params['covid']) - 1:+.0%}", help="Perubahan level ulasan selama pembatasan, dari koefisien dummy.")

    hist = y[str(start_year):].reset_index().rename(columns={"ulasan": "nilai"}).assign(seri="Aktual")
    band = alt.Chart(forecast).mark_area(opacity=0.25, color="#2E75B6").encode(
        x=alt.X("bulan:T", title=None), y=alt.Y("bawah:Q", title="Ulasan per bulan"), y2="atas:Q")
    line_fc = alt.Chart(forecast).mark_line(point=True, color="#2E75B6").encode(
        x="bulan:T", y="prakiraan:Q",
        tooltip=[alt.Tooltip("bulan:T", format="%b %Y"), alt.Tooltip("prakiraan:Q", format=",.0f"),
                 alt.Tooltip("bawah:Q", format=",.0f"), alt.Tooltip("atas:Q", format=",.0f")])
    line_hist = alt.Chart(hist).mark_line(color="#333333").encode(
        x="bulan:T", y="nilai:Q", tooltip=[alt.Tooltip("bulan:T", format="%b %Y"), alt.Tooltip("nilai:Q", title="aktual")])
    st.altair_chart((band + line_hist + line_fc).properties(height=380), width="stretch")
    st.caption(f"Garis hitam: data aktual. Garis biru: prakiraan. Area biru: interval prediksi {level}.")

    tabel = forecast.assign(Bulan=[f"{BULAN[d.month - 1]} {d.year}" for d in forecast["bulan"]])
    tabel = tabel[["Bulan", "prakiraan", "bawah", "atas"]].rename(
        columns={"prakiraan": "Prakiraan", "bawah": f"Batas bawah {level}", "atas": f"Batas atas {level}"})
    st.dataframe(tabel.round(0).astype({c: int for c in tabel.columns[1:]}), hide_index=True, width="stretch")

with tab2:
    cma = y.rolling(12, center=True).mean().rolling(2).mean().shift(-1)
    ratio = (y / cma).dropna()
    rows = []
    for label, (a, b) in {"Sebelum pandemi (2016-2019)": ("2016", "2019"),
                          "Setelah pembukaan (Jul 2022 - Des 2023)": ("2022-07", "2023-12")}.items():
        r = ratio[a:b]
        idx = r.groupby(r.index.month).mean()
        idx = idx / idx.mean()
        rows += [{"Bulan": BULAN[m - 1], "urut": m, "Periode": label, "Indeks": v} for m, v in idx.items()]
    si = pd.DataFrame(rows)
    chart = alt.Chart(si).mark_bar().encode(
        x=alt.X("Bulan:N", sort=BULAN, title=None), xOffset="Periode:N",
        y=alt.Y("Indeks:Q", scale=alt.Scale(domain=[0.7, 1.3]), title="Indeks musiman (1 = rata-rata)"),
        color=alt.Color("Periode:N", scale=alt.Scale(range=["#2E75B6", "#ED7D31"]), legend=alt.Legend(orient="top")),
        tooltip=["Periode", "Bulan", alt.Tooltip("Indeks:Q", format=".2f")])
    rule = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(color="#444").encode(y="y:Q")
    st.altair_chart((chart + rule).properties(height=340), width="stretch")
    st.markdown("Bulan dengan indeks di atas 1 lebih ramai dari rata-rata. Juli-September konsisten menjadi musim ramai, "
                "sedangkan November dan Desember-Februari cenderung sepi.")

with tab3:
    st.markdown(
        "**Metode evaluasi:** hold-out berurutan waktu. Model dilatih pada Januari 2015 - Mei 2023, lalu diuji pada "
        "12 bulan berikutnya (Juni 2023 - Mei 2024) dengan MAE, RMSE, dan MAPE. Data tidak diacak karena urutan waktu harus dijaga."
    )
    st.subheader("Perbandingan model pada data uji")
    st.dataframe(pd.read_csv("data/evaluasi_time_series.csv"), hide_index=True, width="stretch")
    st.subheader("Diagnosis underfit, good fit, dan overfit")
    st.dataframe(pd.read_csv("data/diagnosis_fit_time_series.csv"), hide_index=True, width="stretch")
    st.markdown(
        "Model terpilih memiliki error data latih dan data uji yang setara, dan residualnya sudah *white noise* "
        "(uji Ljung-Box p > 0,05), sehingga tergolong **good fit**. Model yang lebih sederhana masih menyisakan pola "
        "(underfit), sedangkan model yang lebih kompleks hanya unggul di data latih tetapi memburuk di data uji (overfit)."
    )
