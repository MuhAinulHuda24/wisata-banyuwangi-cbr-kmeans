# SPK Rekomendasi Destinasi Wisata Banyuwangi (Hybrid K-Means & CBR)

Sistem Pendukung Keputusan (SPK) rekomendasi destinasi wisata Kabupaten Banyuwangi berbasis atribut destinasi Google Maps (`n = 105` destinasi bersih dari `125` data mentah hasil ekstraksi Apify), menggabungkan klasterisasi *K-Means* (*native* NumPy, `k = 3`, `seed = 42`) dan *Case-Based Reasoning* (CBR) *item-to-item* pada aplikasi web Streamlit.

## Fitur & Eksperimen Utama
- **Data Preparation:** Pembersihan data (*cold-start*, entitas non-wisata, duplikasi), transformasi logaritma (`np.log1p`) pada jumlah ulasan dan foto, *Min-Max Scaling*, serta perhitungan jarak ke Taman Blambangan (`jarak_pusat_kota_km`).
- **Klasterisasi *K-Means* (`k = 2..6`):** Evaluasi internal (SSE, *Silhouette Coefficient*, *Calinski-Harabasz Index*, *Davies-Bouldin Index*), evaluasi eksternal terhadap label tema (ARI, NMI, *homogeneity*, *completeness*, *V-measure*), serta uji stabilitas *seed*.
- **Studi Ablasi *Leave-One-Out* (LOO) Top-5:** Perbandingan *CBR Murni* vs *Hybrid* pada *Cosine Similarity* dan *Euclidean Distance* untuk konfigurasi 10 fitur (5 numerik + 5 *one-hot* tema) dan konfigurasi pembanding non-sirkular 5 fitur numerik, beserta *baseline* acak.
- **Aplikasi Streamlit (`app.py`):** Empat tab interaktif (*Rekomendasi Wisata*, *Eksplorasi Data*, *Profil Klaster*, serta *Evaluasi dan Studi Ablasi*), filter rating minimum dan jarak maksimal dari pusat kota, peta lokasi, serta pencatatan umpan balik dalam sesi (*retain*).

## Menjalankan Aplikasi
```bash
pip install numpy pandas scikit-learn joblib streamlit
streamlit run app.py
