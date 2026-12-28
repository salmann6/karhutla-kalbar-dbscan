"""
Dashboard Streamlit: Klasterisasi Titik Panas Karhutla di Kalimantan Barat Menggunakan DBSCAN
untuk Mengidentifikasi Pola Sebaran Kebakaran Tahun 2019-2025.

Cara menjalankan (lokal):
    pip install -r requirements.txt
    streamlit run Streamlit_Salman_Al_Farizi.py

Berkas yang dibaca (hasil dari notebook DBSCAN, taruh satu folder dengan file ini):
    hotspot_klaster.csv        data titik panas beserta label klaster (-1 = noise)
    parameter_klaster.json     parameter dan metrik model final (opsional)
"""
import json
from io import BytesIO
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score

try:
    BASE = Path(__file__).resolve().parent
except NameError:
    BASE = Path.cwd()

DATA_FILE = BASE / "hotspot_klaster.csv"
PARAM_FILE = BASE / "parameter_klaster.json"
BATAS_FILE = BASE / "kalbar_batas.geojson"
BATAS_FILE_LOKAL = BASE / "data" / "boundary" / "kalbar.geojson"
EARTH_R_KM = 6371.0088
MAKS_TITIK_PETA = 40000
MAKS_TITIK_PETA_RINGAN = 12000   # batas titik di peta saat mode ringan aktif
MIN_TITIK_TAHUN_AKTIF = 5   # klaster "aktif" pada suatu tahun bila punya minimal sekian titik di tahun itu
MAKS_TITIK_EKSPERIMEN = 60000

PALET = [(31, 120, 140), (217, 72, 15), (94, 60, 153), (46, 125, 50), (198, 40, 105), (0, 105, 92),
         (172, 120, 0), (60, 90, 170), (140, 60, 60), (90, 150, 90), (150, 90, 40), (70, 70, 110)]
WARNA_NOISE = [190, 200, 195, 110]
NAMA_BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

st.set_page_config(page_title="Titik panas karhutla Kalimantan Barat", layout="wide")


# ----------------------------------------------------------------------------------------------
# Fungsi data
# ----------------------------------------------------------------------------------------------
def modus(s):
    m = s.mode()
    return m.iat[0] if len(m) else np.nan


def proyeksi_km(frame):
    """Lintang-bujur ke kilometer (ekuirektangular); akurat untuk wilayah dekat khatulistiwa."""
    lat0 = np.deg2rad(frame["latitude"].mean())
    x = EARTH_R_KM * np.deg2rad(frame["longitude"]) * np.cos(lat0)
    y = EARTH_R_KM * np.deg2rad(frame["latitude"])
    return np.c_[x, y]


@st.cache_data(show_spinner=False)
def muat_batas():
    """Batas kabupaten/kota Kalbar (GADM) untuk latar peta; tanpa peta dasar online agar tidak gagal dimuat."""
    for path in (BATAS_FILE, BATAS_FILE_LOKAL):
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
    return None


@st.cache_data(show_spinner="Membaca data...")
def siapkan_data(isi: bytes) -> pd.DataFrame:
    df = pd.read_csv(BytesIO(isi))
    df.columns = [c.strip().lower() for c in df.columns]
    wajib = {"latitude", "longitude", "klaster"}
    kurang = wajib - set(df.columns)
    if kurang:
        raise ValueError(f"Kolom wajib tidak ada di CSV: {', '.join(sorted(kurang))}")
    if "acq_date" in df.columns:
        df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")
    else:
        df["acq_date"] = pd.NaT
    if "tahun" not in df.columns:
        df["tahun"] = df["acq_date"].dt.year
    if "bulan" not in df.columns:
        df["bulan"] = df["acq_date"].dt.month
    if "musim" not in df.columns:
        df["musim"] = np.where(df["bulan"].isin([6, 7, 8, 9, 10]), "kemarau", "hujan")
    for kolom, isi_default in (("frp", np.nan), ("confidence_num", np.nan), ("kabupaten", "Tidak diketahui"),
                               ("satellite", "-")):
        if kolom not in df.columns:
            df[kolom] = isi_default
    df["klaster"] = df["klaster"].astype(int)
    df = df.dropna(subset=["latitude", "longitude", "tahun"])
    df["tahun"] = df["tahun"].astype(int)
    df["bulan"] = df["bulan"].astype(int)
    return df.reset_index(drop=True)


def ringkas_klaster(frame):
    a = frame[frame["klaster"] != -1].copy()
    if a.empty:
        return pd.DataFrame()
    xy = proyeksi_km(a)
    a["x"], a["y"] = xy[:, 0], xy[:, 1]
    pusat = a.groupby("klaster")[["x", "y"]].transform("mean")
    a["jarak"] = np.hypot(a["x"] - pusat["x"], a["y"] - pusat["y"])
    hasil = a.groupby("klaster").agg(
        jumlah_titik=("klaster", "size"),
        lat_pusat=("latitude", "mean"),
        lon_pusat=("longitude", "mean"),
        sebaran_maks_km=("jarak", "max"),
        frp_rata2=("frp", "mean"),
        tahun_terbanyak=("tahun", modus),
        bulan_terbanyak=("bulan", modus),
        persen_kemarau=("musim", lambda s: (s == "kemarau").mean() * 100),
        wilayah_dominan=("kabupaten", modus),
    )
    hasil["tahun_aktif"] = (pd.crosstab(a["klaster"], a["tahun"]) >= MIN_TITIK_TAHUN_AKTIF).sum(axis=1)
    return hasil.sort_values("jumlah_titik", ascending=False).round(2)


@st.cache_data(show_spinner="Menjalankan DBSCAN...")
def eksperimen_dbscan(xy: np.ndarray, eps_km: float, min_samples: int):
    labels = DBSCAN(eps=eps_km, min_samples=min_samples).fit_predict(xy)
    ada = labels != -1
    n_klaster = len(set(labels[ada]))
    sil = dbi = None
    if n_klaster >= 2 and ada.sum() > n_klaster:
        sil = float(silhouette_score(xy[ada], labels[ada], sample_size=min(8000, int(ada.sum())), random_state=42))
        dbi = float(davies_bouldin_score(xy[ada], labels[ada]))
    ukuran = pd.Series(labels[ada]).value_counts().head(20)
    return dict(n_klaster=n_klaster, noise_pct=float((~ada).mean() * 100), silhouette=sil, dbi=dbi,
                ukuran=ukuran.reset_index(drop=True))


def warna_titik(frame, mode):
    if mode == "Tahun":
        tahun = sorted(frame["tahun"].unique())
        peta = {t: PALET[i % len(PALET)] for i, t in enumerate(tahun)}
        return [[*peta[t], 190] for t in frame["tahun"]]
    if mode == "Musim":
        return [[217, 72, 15, 190] if m == "kemarau" else [31, 120, 140, 190] for m in frame["musim"]]
    return [WARNA_NOISE if k == -1 else [*PALET[k % len(PALET)], 200] for k in frame["klaster"]]


def grafik_bulan(seri):
    """Diagram batang jumlah titik per bulan dengan urutan Jan-Des.
    (st.bar_chart mengurutkan label teks menurut abjad, sehingga urutannya menjadi Agu, Apr, Des, ...)"""
    jumlah = seri.reindex(range(1, 13), fill_value=0)
    data = pd.DataFrame({"Bulan": NAMA_BULAN, "Titik": jumlah.to_numpy()})
    return (
        alt.Chart(data)
        .mark_bar(color="#83C9FF")
        .encode(
            x=alt.X("Bulan:N", sort=NAMA_BULAN, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Titik:Q", title=None),
            tooltip=["Bulan", alt.Tooltip("Titik:Q", format=",")],
        )
        .properties(height=300)
    )


def tampil_grafik(grafik):
    """Tampilkan grafik Altair selebar kolom; cocok untuk Streamlit versi baru maupun lama."""
    try:
        st.altair_chart(grafik, width="stretch")
    except TypeError:
        st.altair_chart(grafik, use_container_width=True)


def fmt(angka, desimal=0):
    if angka is None or (isinstance(angka, float) and np.isnan(angka)):
        return "-"
    return f"{angka:,.{desimal}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ----------------------------------------------------------------------------------------------
# Memuat data
# ----------------------------------------------------------------------------------------------
st.title("Pola sebaran titik panas karhutla di Kalimantan Barat")
st.caption("Klasterisasi titik panas MODIS (NASA FIRMS) tahun 2019-2025 dengan DBSCAN.")

isi_csv = None
if DATA_FILE.exists():
    isi_csv = DATA_FILE.read_bytes()
else:
    st.info("File `hotspot_klaster.csv` belum ada di folder aplikasi. Unggah file hasil notebook DBSCAN untuk melanjutkan.")
    unggahan = st.file_uploader("Unggah hotspot_klaster.csv", type=["csv"])
    if unggahan is not None:
        isi_csv = unggahan.getvalue()

if isi_csv is None:
    st.stop()

try:
    data = siapkan_data(isi_csv)
except ValueError as e:
    st.error(str(e))
    st.stop()

param = {}
if PARAM_FILE.exists():
    try:
        param = json.loads(PARAM_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        param = {}

# ----------------------------------------------------------------------------------------------
# Filter di sisi kiri
# ----------------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Filter data")
    t_min, t_max = int(data["tahun"].min()), int(data["tahun"].max())
    if t_min < t_max:
        rentang = st.slider("Rentang tahun", min_value=t_min, max_value=t_max, value=(t_min, t_max), step=1)
    else:
        rentang = (t_min, t_max)
    musim_pilih = st.multiselect("Musim", options=["kemarau", "hujan"], default=["kemarau", "hujan"])
    daftar_wilayah = sorted(data["kabupaten"].dropna().astype(str).unique())
    wilayah_pilih = st.multiselect("Kabupaten/kota", options=daftar_wilayah, default=daftar_wilayah)
    conf_ada = data["confidence_num"].notna().any()
    if conf_ada:
        c_min = int(np.floor(data["confidence_num"].min()))
        c_max = int(np.ceil(data["confidence_num"].max()))
        conf_pilih = st.slider("Confidence minimal", min_value=c_min, max_value=c_max, value=c_min, step=1)
    else:
        conf_pilih = None
    st.caption("Confidence adalah tingkat kepercayaan deteksi satelit (MODIS: 0-100).")

filter_mask = data["tahun"].between(rentang[0], rentang[1]) & data["musim"].isin(musim_pilih) \
    & data["kabupaten"].astype(str).isin(wilayah_pilih)
if conf_pilih is not None:
    filter_mask &= data["confidence_num"] >= conf_pilih
f = data[filter_mask].copy()

if f.empty:
    st.warning("Tidak ada titik panas yang cocok dengan filter. Longgarkan filter di sisi kiri.")
    st.stop()

dalam = f[f["klaster"] != -1]
ringkasan = ringkas_klaster(f)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Titik panas", fmt(len(f)))
k2.metric("Klaster terbentuk", fmt(len(ringkasan)))
k3.metric("Titik noise", fmt((f["klaster"] == -1).mean() * 100, 1) + "%")
k4.metric("Klaster aktif 4 tahun atau lebih",
          fmt(int((ringkasan["tahun_aktif"] >= 4).sum()) if len(ringkasan) else 0))
st.caption("Angka di atas mengikuti filter. Label klaster berasal dari model final (parameter pada tab Tentang).")

tab_peta, tab_waktu, tab_klaster, tab_eksp, tab_tentang = st.tabs(
    ["Peta klaster", "Pola waktu", "Detail klaster", "Coba parameter", "Tentang"])

# ----------------------------------------------------------------------------------------------
# Tab 1: peta
# ----------------------------------------------------------------------------------------------
with tab_peta:
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        mode_warna = st.radio("Warna titik berdasarkan", ["Klaster", "Tahun", "Musim"], horizontal=True)
    with c2:
        tampil_noise = st.checkbox("Tampilkan titik noise", value=True)
    with c3:
        mode_ringan = st.checkbox("Mode ringan", value=True,
                                  help="Peta menampilkan contoh acak titik dan tanpa tooltip supaya lebih lancar "
                                       "digeser. Matikan untuk melihat semua titik dengan tooltip.")
    p = f if tampil_noise else dalam
    if p.empty:
        st.info("Tidak ada titik untuk ditampilkan dengan pilihan ini.")
    else:
        batas_titik = MAKS_TITIK_PETA_RINGAN if mode_ringan else MAKS_TITIK_PETA
        if len(p) > batas_titik:
            p = p.sample(batas_titik, random_state=42)
            st.caption(f"Peta menampilkan contoh acak {fmt(batas_titik)} titik agar tetap ringan. "
                       "Angka ringkasan tetap dihitung dari semua titik.")
        p = p.copy()
        p["color"] = warna_titik(p, mode_warna)
        if mode_ringan:
            kolom_peta = ["longitude", "latitude", "color"]
        else:
            p["klaster_label"] = np.where(p["klaster"] == -1, "noise", p["klaster"].astype(str))
            p["tgl"] = p["acq_date"].dt.strftime("%d-%m-%Y").fillna("-")
            p["frp_txt"] = p["frp"].round(1).astype(str)
            kolom_peta = ["longitude", "latitude", "color", "klaster_label", "tgl", "kabupaten", "frp_txt"]
        layer = pdk.Layer(
            "ScatterplotLayer",
            data=p[kolom_peta],
            get_position=["longitude", "latitude"],
            get_fill_color="color",
            get_radius=800,
            radius_min_pixels=2,
            radius_max_pixels=7,
            pickable=not mode_ringan,
        )
        tampilan = pdk.ViewState(latitude=float(p["latitude"].median()), longitude=float(p["longitude"].median()),
                                 zoom=6.2)
        tooltip = False if mode_ringan else {
            "html": "<b>Klaster {klaster_label}</b><br/>{tgl}<br/>{kabupaten}<br/>FRP: {frp_txt}",
            "style": {"backgroundColor": "#16241E", "color": "#FFFFFF", "border": "1px solid #4F6B60",
                      "padding": "6px 10px", "borderRadius": "6px"}}
        lapisan = [layer]
        batas = muat_batas()
        if batas is not None:
            lapisan.insert(0, pdk.Layer(
                "GeoJsonLayer", data=batas, stroked=True, filled=True,
                get_fill_color=[255, 255, 255, 18], get_line_color=[160, 185, 175, 210],
                line_width_min_pixels=1.2, pickable=False))
        st.pydeck_chart(pdk.Deck(layers=lapisan, initial_view_state=tampilan, tooltip=tooltip,
                                 map_provider=None, map_style=None))
        st.caption("Titik abu-abu transparan adalah noise: titik yang tidak cukup rapat untuk membentuk klaster.")

# ----------------------------------------------------------------------------------------------
# Tab 2: pola waktu
# ----------------------------------------------------------------------------------------------
with tab_waktu:
    w1, w2 = st.columns(2)
    with w1:
        st.subheader("Titik panas per tahun")
        per_tahun = f.assign(status=np.where(f["klaster"] == -1, "Noise", "Dalam klaster")) \
            .groupby(["tahun", "status"]).size().unstack(fill_value=0)
        st.bar_chart(per_tahun)
    with w2:
        st.subheader("Titik panas per bulan")
        tampil_grafik(grafik_bulan(f.groupby("bulan").size()))
    tabel_tahun = pd.DataFrame({
        "total_titik": f.groupby("tahun").size(),
        "titik_dalam_klaster": dalam.groupby("tahun").size(),
        "klaster_aktif": dalam.groupby("tahun")["klaster"].nunique(),
    }).fillna(0).astype(int)
    tabel_tahun["persen_dalam_klaster"] = (tabel_tahun["titik_dalam_klaster"] / tabel_tahun["total_titik"] * 100).round(1)
    st.subheader("Ringkasan per tahun")
    st.dataframe(tabel_tahun.reset_index().rename(columns={"tahun": "Tahun"}), hide_index=True)
    st.caption("Jumlah titik sangat berbeda antar tahun, jadi klaster dari gabungan semua tahun lebih dipengaruhi tahun "
               "dengan titik terbanyak. Gunakan filter tahun untuk melihat tiap tahun secara terpisah.")

# ----------------------------------------------------------------------------------------------
# Tab 3: detail klaster
# ----------------------------------------------------------------------------------------------
with tab_klaster:
    if ringkasan.empty:
        st.info("Tidak ada klaster pada data yang difilter.")
    else:
        top_n = st.number_input("Jumlah klaster terbesar yang ditampilkan", min_value=5, max_value=200, value=20, step=5)
        tampil = ringkasan.head(int(top_n)).reset_index().rename(columns={
            "klaster": "Klaster", "jumlah_titik": "Jumlah titik", "lat_pusat": "Lintang pusat",
            "lon_pusat": "Bujur pusat", "sebaran_maks_km": "Sebaran maks. (km)", "frp_rata2": "FRP rata-rata",
            "tahun_terbanyak": "Tahun terbanyak", "bulan_terbanyak": "Bulan terbanyak",
            "persen_kemarau": "% di musim kemarau", "wilayah_dominan": "Wilayah dominan",
            "tahun_aktif": "Jumlah tahun aktif"})
        st.dataframe(tampil, hide_index=True)

        st.subheader("Lihat satu klaster")
        pilihan = list(ringkasan.index)
        k_pilih = st.selectbox("Klaster", options=pilihan, index=0,
                               format_func=lambda k: f"Klaster {k} ({int(ringkasan.loc[k, 'jumlah_titik'])} titik)")
        d = f[f["klaster"] == k_pilih]
        r = ringkasan.loc[k_pilih]
        m1, m2, m3 = st.columns(3)
        m1.metric("Jumlah titik", fmt(int(r["jumlah_titik"])))
        m2.metric("Sebaran maksimum", f"{fmt(float(r['sebaran_maks_km']), 1)} km")
        m3.metric("Wilayah dominan", str(r["wilayah_dominan"]))
        d1, d2 = st.columns(2)
        with d1:
            st.caption("Titik per tahun")
            st.bar_chart(d.groupby("tahun").size())
        with d2:
            st.caption("Titik per bulan")
            tampil_grafik(grafik_bulan(d.groupby("bulan").size()))

# ----------------------------------------------------------------------------------------------
# Tab 4: coba parameter DBSCAN
# ----------------------------------------------------------------------------------------------
with tab_eksp:
    st.write("Jalankan DBSCAN baru pada data yang sedang difilter untuk melihat pengaruh parameter. "
             "Hasil ini hanya untuk eksplorasi dan tidak mengubah model final.")
    e1, e2 = st.columns(2)
    with e1:
        eps_uji = st.slider("eps (km)", min_value=0.5, max_value=10.0, value=float(param.get("eps_km", 3.0)), step=0.5)
    with e2:
        ms_uji = st.slider("min_samples", min_value=3, max_value=100, value=int(param.get("min_samples", 20)), step=1)
    if st.button("Jalankan DBSCAN"):
        bahan = f
        if len(bahan) > MAKS_TITIK_EKSPERIMEN:
            bahan = bahan.sample(MAKS_TITIK_EKSPERIMEN, random_state=42)
            st.caption(f"Memakai contoh acak {fmt(MAKS_TITIK_EKSPERIMEN)} titik agar cepat.")
        hasil = eksperimen_dbscan(proyeksi_km(bahan), float(eps_uji), int(ms_uji))
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Klaster", fmt(hasil["n_klaster"]))
        h2.metric("Noise", fmt(hasil["noise_pct"], 1) + "%")
        h3.metric("Silhouette Score", "-" if hasil["silhouette"] is None else fmt(hasil["silhouette"], 3))
        h4.metric("Davies-Bouldin Index", "-" if hasil["dbi"] is None else fmt(hasil["dbi"], 3))
        if len(hasil["ukuran"]):
            st.caption("Ukuran 20 klaster terbesar (jumlah titik)")
            st.bar_chart(hasil["ukuran"])
        st.caption("Silhouette dan Davies-Bouldin dihitung tanpa titik noise, jadi nilai yang bagus bisa semu bila "
                   "noise besar. Baca bersama persentase noise dan jumlah klaster.")

# ----------------------------------------------------------------------------------------------
# Tab 5: tentang
# ----------------------------------------------------------------------------------------------
with tab_tentang:
    st.subheader("Metode")
    st.write(
        "Titik panas (hotspot) dari satelit MODIS dikelompokkan berdasarkan kedekatan lokasinya dengan DBSCAN, "
        "algoritma klasterisasi berbasis kepadatan. Titik yang rapat membentuk klaster; titik yang terpencil "
        "ditandai noise. Jarak dihitung dalam kilometer.")
    if param:
        st.subheader("Model final")
        baris = {
            "Sumber data": param.get("sumber"),
            "Periode": param.get("periode"),
            "Confidence minimal": param.get("min_confidence"),
            "Penyaringan wilayah": param.get("metode_wilayah"),
            "eps (km)": param.get("eps_km"),
            "min_samples": param.get("min_samples"),
            "Jumlah titik": param.get("n_titik"),
            "Jumlah klaster": param.get("n_klaster"),
            "Titik noise": param.get("n_noise"),
            "Silhouette Score": param.get("silhouette"),
            "Davies-Bouldin Index": param.get("dbi"),
        }
        st.dataframe(pd.DataFrame({"Item": list(baris), "Nilai": [str(v) for v in baris.values()]}), hide_index=True)
    else:
        st.info("File `parameter_klaster.json` tidak ditemukan, jadi parameter model final tidak ditampilkan.")
    st.subheader("Cara membaca hasil")
    st.markdown(
        "- Klaster adalah area tempat titik panas menggerombol. Klaster yang aktif di banyak tahun menandakan lokasi yang berulang.\n"
        "- Titik panas adalah deteksi satelit, bukan garis depan api, jadi klaster menunjukkan pola sebaran dan "
        "bukan model penjalaran api.\n"
        "- Satu kebakaran bisa terdeteksi oleh dua satelit (Terra dan Aqua) pada waktu berbeda.\n"
        "- Tahun dengan titik terbanyak memengaruhi bentuk klaster gabungan.")
    st.subheader("Unduh data")
    st.download_button("Unduh data yang sedang difilter (CSV)", f.to_csv(index=False).encode("utf-8"),
                       file_name="titik_panas_terfilter.csv", mime="text/csv")
    st.caption("Sumber data: NASA FIRMS (MODIS Collection 6.1). Analisis: DBSCAN dengan scikit-learn.")