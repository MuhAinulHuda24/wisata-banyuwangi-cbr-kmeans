import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Konfigurasi halaman (tanpa ikon emoji)
st.set_page_config(page_title="SPK Wisata Banyuwangi", layout="wide")


# 1. Load model dari file .pkl
@st.cache_resource
def load_model():
    return joblib.load("model_wisata_banyuwangi.pkl")


try:
    model_data = load_model()
except FileNotFoundError:
    st.error(
        "File 'model_wisata_banyuwangi.pkl' tidak ditemukan! Jalankan notebook tahap 4 terlebih dahulu."
    )
    st.stop()

df = model_data["df_wisata"]
df_sim_cosine = model_data["df_sim_cosine"]
df_sim_euclidean = model_data["df_sim_euclidean"]
df_ablasi = model_data["df_ablasi"]

# Judul Utama Aplikasi
st.title(
    "Sistem Pendukung Keputusan Rekomendasi Destinasi Wisata Banyuwangi"
)
st.write(
    "Pendekatan **Hybrid Klasterisasi K-Means** dan **Case-Based Reasoning"
    " (CBR)**"
)

# Navigasi Tab Utama
tab1, tab2, tab3, tab4 = st.tabs([
    "Rekomendasi Wisata",
    "Eksplorasi Data (EDA)",
    "Profil Klaster K-Means",
    "Evaluasi & Studi Ablasi",
])

# ==========================================
# TAB 1: REKOMENDASI WISATA (CBR + K-MEANS)
# ==========================================
with tab1:
    st.sidebar.header("Pengaturan Rekomendasi")

    # Pilih destinasi acuan (Query Case)
    daftar_wisata = sorted(df["nama_wisata"].tolist())
    default_idx = (
        daftar_wisata.index("Air Terjun Jagir")
        if "Air Terjun Jagir" in daftar_wisata
        else 0
    )
    target_wisata = st.sidebar.selectbox(
        "1. Pilih Destinasi Wisata Acuan:", daftar_wisata, index=default_idx
    )

    # Pilih metrik jarak
    metode_jarak = st.sidebar.radio(
        "2. Metode Pengukuran Kemiripan:",
        ["Cosine Similarity", "Euclidean Distance"],
    )

    # Saklar Studi Ablasi (Hybrid vs CBR Murni)
    pakai_klaster = st.sidebar.checkbox(
        "3. Gunakan Filter Klaster K-Means (Mode Hybrid)", value=True
    )

    # Filter Kendala / Revise CBR
    st.sidebar.subheader("Filter Kendala (Revise)")
    min_rating = st.sidebar.slider("Rating Minimum:", 3.0, 5.0, 4.0, 0.1)
    max_jarak = st.sidebar.slider(
        "Jarak Maksimal dari Pusat Kota (km):", 5.0, 65.0, 65.0, 5.0
    )
    top_n = st.sidebar.slider("Jumlah Rekomendasi (Top-N):", 3, 10, 5)

    # Tampilkan informasi destinasi acuan yang dipilih
    info_target = df[df["nama_wisata"] == target_wisata].iloc[0]
    st.subheader(f"Destinasi Acuan: {info_target['nama_wisata']}")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tema Wisata", info_target["tema"])
    col2.metric("Klaster K-Means", f"Klaster {info_target['klaster']}")
    col3.metric(
        "Rating",
        f"{info_target['rating']} ({int(info_target['jumlah_ulasan'])} ulasan)",
    )
    col4.metric(
        "Jarak dari Pusat Kota", f"{info_target['jarak_pusat_kota_km']} km"
    )

    st.divider()

    # Proses Retrieval CBR
    df_sim = (
        df_sim_cosine
        if metode_jarak == "Cosine Similarity"
        else df_sim_euclidean
    )
    skor = df_sim[target_wisata].drop(target_wisata)

    hasil = df[df["nama_wisata"] != target_wisata].copy()
    hasil["skor_similaritas"] = hasil["nama_wisata"].map(skor)

    # Filter Klaster (Jika Mode Hybrid Aktif)
    if pakai_klaster:
        hasil_klaster = hasil[hasil["klaster"] == info_target["klaster"]]
        if len(hasil_klaster) >= top_n:
            hasil = hasil_klaster

    # Terapkan Filter Kendala (Revise)
    hasil = hasil[
        (hasil["rating"] >= min_rating)
        & (hasil["jarak_pusat_kota_km"] <= max_jarak)
    ]
    rekomendasi_akhir = hasil.sort_values(
        by="skor_similaritas", ascending=False
    ).head(top_n)

    mode_teks = (
        "Hybrid (K-Means + CBR)"
        if pakai_klaster
        else "CBR Murni (Tanpa Filter Klaster)"
    )
    st.subheader(f"Top-{top_n} Rekomendasi Serupa — Mode: {mode_teks}")

    if len(rekomendasi_akhir) == 0:
        st.warning(
            "Tidak ada destinasi yang memenuhi filter kendala saat ini. Coba"
            " longgarkan batas rating atau jarak."
        )
    else:
        tampil_df = rekomendasi_akhir[[
            "nama_wisata",
            "tema",
            "klaster",
            "rating",
            "jumlah_ulasan",
            "jarak_pusat_kota_km",
            "skor_similaritas",
            "url",
        ]].copy()
        tampil_df["skor_similaritas"] = tampil_df["skor_similaritas"].round(4)
        tampil_df.columns = [
            "Nama Wisata",
            "Tema",
            "Klaster",
            "Rating",
            "Jumlah Ulasan",
            "Jarak Kota (km)",
            "Skor Kemiripan",
            "Link Google Maps",
        ]
        st.dataframe(
            tampil_df,
            column_config={
                "Link Google Maps": st.column_config.LinkColumn("Buka Maps")
            },
            use_container_width=True,
            hide_index=True,
        )

        # Peta Sebaran Koordinat Rekomendasi
        st.subheader("Peta Lokasi Rekomendasi")
        peta_df = rekomendasi_akhir[["latitude", "longitude"]].rename(
            columns={"latitude": "lat", "longitude": "lon"}
        )
        st.map(peta_df)

        # Simulasi Tahap Retain CBR (Umpan Balik Pengguna)
        st.subheader("Umpan Balik Rekomendasi (Tahap Retain CBR)")
        if "feedback" not in st.session_state:
            st.session_state["feedback"] = []
        col_fb1, col_fb2 = st.columns([1, 4])
        if col_fb1.button("Rekomendasi Relevan"):
            st.session_state["feedback"].append(
                (target_wisata, mode_teks, "Relevan")
            )
            st.success("Umpan balik 'Relevan' tersimpan pada sesi kasus!")
        if col_fb2.button("Kurang Relevan"):
            st.session_state["feedback"].append(
                (target_wisata, mode_teks, "Kurang Relevan")
            )
            st.info("Umpan balik tercatat untuk evaluasi sistem.")

# ==========================================
# TAB 2: EKSPLORASI DATA (EDA)
# ==========================================
with tab2:
    st.subheader("Ringkasan Dataset Destinasi Wisata Banyuwangi")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Destinasi Bersih", f"{len(df)} Tempat")
    c2.metric("Rata-Rata Rating", f"{df['rating'].mean():.2f}")
    c3.metric("Jumlah Kategori Tema", f"{df['tema'].nunique()} Tema")

    st.write("**Distribusi Jumlah Wisata per Tema:**")
    st.bar_chart(df["tema"].value_counts())

    st.write("**Tabel Data Wisata Bersih:**")
    st.dataframe(
        df[[
            "nama_wisata",
            "tema",
            "klaster",
            "rating",
            "jumlah_ulasan",
            "jarak_pusat_kota_km",
            "alamat_wilayah",
        ]],
        use_container_width=True,
    )

# ==========================================
# TAB 3: PROFIL KLASTER K-MEANS
# ==========================================
with tab3:
    st.subheader(
        "Segmentasi Destinasi Berdasarkan Profil Popularitas & Kelengkapan (k"
        " = 3)"
    )
    ringkasan_klaster = (
        df.groupby("klaster")
        .agg(
            Jumlah_Wisata=("nama_wisata", "count"),
            Rata_Rating=("rating", "mean"),
            Rata_Ulasan=("jumlah_ulasan", "mean"),
            Rata_Foto=("jumlah_foto", "mean"),
            Rata_Jarak_Km=("jarak_pusat_kota_km", "mean"),
        )
        .round(2)
        .reset_index()
    )
    st.dataframe(ringkasan_klaster, use_container_width=True, hide_index=True)

    pilih_klaster = st.selectbox(
        "Lihat Anggota Klaster:", sorted(df["klaster"].unique())
    )
    st.dataframe(
        df[df["klaster"] == pilih_klaster][[
            "nama_wisata",
            "tema",
            "rating",
            "jumlah_ulasan",
            "jarak_pusat_kota_km",
        ]],
        use_container_width=True,
    )

# ==========================================
# TAB 4: EVALUASI & STUDI ABLASI
# ==========================================
with tab4:
    st.subheader("Evaluasi Internal Klasterisasi (k = 3)")
    e1, e2, e3 = st.columns(3)
    e1.metric("Silhouette Coefficient", "0.6020", "Optimal (Mendekati +1)")
    e2.metric("Calinski-Harabasz Index", "135.33", "Tinggi = Baik")
    e3.metric("Davies-Bouldin Index", "0.6364", "Terendah = Baik")

    st.divider()
    st.subheader("Perbandingan Studi Ablasi Retrieval (Leave-One-Out @5)")
    st.write(
        "Membandingkan performa **CBR Murni** dengan **Hybrid (K-Means +"
        " CBR)** pada ukuran kemiripan *Cosine* dan *Euclidean*:"
    )
    st.dataframe(df_ablasi, use_container_width=True, hide_index=True)
    st.bar_chart(
        df_ablasi.set_index("Skenario")[
            ["Precision@5", "Recall@5", "F1-Score@5"]
        ]
    )