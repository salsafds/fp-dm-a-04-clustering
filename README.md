# FP-DM-A-04 Clustering Kecamatan Surabaya

Penerapan Algoritma K-Means untuk Pengelompokan Kecamatan di Kota Surabaya Berdasarkan Karakteristik Pemerataan Sumber Daya Pendidikan pada Jenjang SD dan SMP.

Kelas A, Kelompok 4, Data Mining. Sumber data Open Data Surabaya, data sekolah, murid, guru, dan rasio murid guru menurut jenjang pendidikan per kecamatan (Januari 2022 sampai Oktober 2026).

## Isi folder

| File | Keterangan |
|---|---|
| FP-DM-A-04-DATASET.csv | Dataset mentah |
| FP_DM_A_04_KODEPROGRAM_1.ipynb | Data understanding |
| FP_DM_A_04_KODEPROGRAM_2.ipynb | Data preparation, menghasilkan FP-DM-A-04-DATA-PREPARED.csv |
| FP_DM_A_04_KODEPROGRAM_3.ipynb | Modeling dan evaluation, menghasilkan file HASIL-KLASTER, PERGERAKAN, EVALUASI-K, dan EVALUASI |
| app.py | Dashboard Streamlit |
| logo.svg | Logo di sidebar dashboard |
| .streamlit/config.toml | Tema warna dashboard |
| requirements.txt | Daftar library |

## Cara menjalankan

1. Install library dengan `pip install -r requirements.txt`
2. Jalankan notebook secara berurutan dari 1 sampai 3
3. Jalankan dashboard dengan `streamlit run app.py`
