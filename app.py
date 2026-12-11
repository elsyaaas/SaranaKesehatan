import re

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Klaster Provinsi Sarana Kesehatan Desa", layout="wide")

KATEGORI = {1: "Tinggi", 2: "Rendah", 3: "Tersendiri"}
SKIP = re.compile(r"^(indonesia|total|jumlah|keterangan)$", re.I)


def ke_angka(v):
    if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v):
        return float(v)
    if isinstance(v, str):
        t = v.strip()
        if t in {"-", "–", "—"}:
            return 0.0
        if re.fullmatch(r"\d{1,3}([.,]\d{3})+", t):
            return float(re.sub(r"[.,]", "", t))
        if re.fullmatch(r"\d+", t):
            return float(t)
    return None


def baca_data(file):
    if file.name.lower().endswith(".csv"):
        raw = pd.read_csv(file, header=None)
    else:
        raw = pd.read_excel(file, header=None)
    header = [str(x).split(" - ")[-1].strip() for x in raw.iloc[0, 1:]]
    header = [h for h in header if h and h != "nan"]
    d = len(header)
    prov, rows = [], []
    for _, r in raw.iloc[1:].iterrows():
        nama = r.iloc[0]
        if not isinstance(nama, str) or not nama.strip() or SKIP.match(nama.strip()):
            continue
        vals = [ke_angka(x) for x in r.iloc[1 : d + 1]]
        if any(v is None for v in vals):
            continue
        prov.append(nama.strip())
        rows.append(vals)
    df = pd.DataFrame(rows, columns=header, index=prov)
    df.index.name = "Provinsi"
    return df


@st.cache_data(show_spinner=False)
def fit_kmeans(X, k):
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=42).fit(Z)
    sil = silhouette_score(Z, km.labels_)
    return Z, km, sil


def urutkan(km, k):
    """Peta label sklearn -> nomor cluster 1..k. Untuk K=3: 1 Tinggi, 2 Rendah, 3 Tersendiri."""
    ukuran = np.bincount(km.labels_, minlength=k)
    rata = km.cluster_centers_.mean(axis=1)
    if k == 3:
        ters = int(np.argmin(ukuran))
        sisa = [c for c in range(3) if c != ters]
        tinggi = max(sisa, key=lambda c: rata[c])
        rendah = [c for c in sisa if c != tinggi][0]
        return {tinggi: 1, rendah: 2, ters: 3}
    urut = np.argsort(-rata)
    return {int(c): i + 1 for i, c in enumerate(urut)}


st.title("Pengelompokan Provinsi di Indonesia Berdasarkan Ketersediaan Sarana Kesehatan Desa Menggunakan Algoritma K-Means")
st.caption(
    "Aplikasi ini mengelompokkan provinsi berdasarkan jumlah desa/kelurahan yang memiliki "
    "sarana kesehatan menggunakan K-Means Clustering."
)
st.divider()

st.header("Upload Dataset")
file = st.file_uploader(
    "Upload file Excel hasil penelitian",
    type=["xlsx", "xls", "csv"],
    help="Baris pertama = header, kolom pertama = provinsi",
)
if file is None:
    st.info("Silakan upload file dataset (BPS 2025) untuk memulai.")
    st.stop()

try:
    df = baca_data(file)
except Exception as e:
    st.error(f"File tidak bisa dibaca: {e}")
    st.stop()
if len(df) < 6 or df.shape[1] < 2:
    st.error("Data terlalu sedikit. Minimal 6 provinsi dan 2 kolom angka.")
    st.stop()

fitur = list(df.columns)
X = df.values.astype(float)

st.subheader("Data yang diupload")
st.caption(f"Data: jumlah desa/kelurahan yang memiliki sarana kesehatan. {len(df)} provinsi dan {len(fitur)} indikator.")
st.dataframe(df, use_container_width=True)

# ---- K=3 (model utama) ----
Z3, km3, sil3 = fit_kmeans(X, 3)
peta3 = urutkan(km3, 3)
hasil = df.copy()
hasil["Cluster"] = [peta3[l] for l in km3.labels_]
hasil["Kategori"] = hasil["Cluster"].map(KATEGORI)

st.header("Hasil pengelompokan provinsi")
pilih = st.multiselect("Filter kategori", list(KATEGORI.values()), default=list(KATEGORI.values()))
st.dataframe(hasil[hasil["Kategori"].isin(pilih)], use_container_width=True)

st.header("Jumlah provinsi per kategori")
jumlah = hasil["Kategori"].value_counts().reindex(list(KATEGORI.values())).fillna(0).astype(int)
st.bar_chart(jumlah)

st.header("Prediksi kategori data baru")
cols = st.columns(4)
nilai = []
for j, f in enumerate(fitur):
    with cols[j % 4]:
        nilai.append(st.number_input(f, min_value=0, step=1, value=int(np.median(X[:, j])), key=f"in_{j}"))

if "tampil" not in st.session_state:
    st.session_state.tampil = None
b1, b2, b3, _ = st.columns([1, 1.4, 1.2, 6])
if b1.button("Prediksi"):
    st.session_state.tampil = "prediksi"
if b2.button("Hasil Clustering"):
    st.session_state.tampil = "clustering"
if b3.button("Visualisasi"):
    st.session_state.tampil = "visual"

mode = st.session_state.tampil
if mode == "prediksi":
    scaler = StandardScaler().fit(X)
    pusat = km3.predict(scaler.transform(np.array([nilai], dtype=float)))[0]
    no = peta3[int(pusat)]
    st.success(f"Termasuk Cluster {no} (kategori {KATEGORI[no]})")

if mode in ("clustering", "visual"):
    k = st.selectbox("Jumlah cluster (K)", [2, 3, 4, 5], index=1)
    st.caption("StandardScaler · k-means++ · n_init=10 · max_iter=300 · random_state=42")
    Zk, kmk, silk = fit_kmeans(X, k)
    petak = urutkan(kmk, k)
    lab = np.array([petak[l] for l in kmk.labels_])
    cnt = [int((lab == i).sum()) for i in range(1, k + 1)]

    if mode == "clustering":
        st.header("Hasil clustering")
        a, b, c, d = st.columns(4)
        a.metric("Silhouette Score", f"{silk:.3f}".replace(".", ","))
        b.metric("Inertia", f"{kmk.inertia_:.3f}".replace(".", ","))
        c.metric("Iterasi", int(kmk.n_iter_))
        d.metric("Anggota cluster", " / ".join(map(str, cnt)))
    else:
        st.header("Visualisasi")
        v1, v2 = st.columns(2)
        with v1:
            st.caption("Provinsi per cluster")
            st.bar_chart(pd.Series(cnt, index=[f"Cluster {i}" for i in range(1, k + 1)]))
        with v2:
            st.caption("Silhouette per K")
            sils = {f"K={kk}": fit_kmeans(X, kk)[2] for kk in (2, 3, 4, 5)}
            st.bar_chart(pd.Series(sils))
        import matplotlib.pyplot as plt

        pca = PCA(n_components=2).fit(Zk)
        P = pca.transform(Zk)
        fig, ax = plt.subplots(figsize=(8, 5))
        for i in range(1, k + 1):
            m = lab == i
            ax.scatter(P[m, 0], P[m, 1], label=f"Cluster {i}", s=45)
            if m.sum() <= 3:
                for x, y, n in zip(P[m, 0], P[m, 1], df.index[m]):
                    ax.annotate(n, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8)
        ev = pca.explained_variance_ratio_
        ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% varians)")
        ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}%)")
        ax.set_title("Sebaran provinsi pada dua komponen utama (PCA, hanya untuk visualisasi)")
        ax.legend()
        st.pyplot(fig)
