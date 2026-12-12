import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples

st.set_page_config(page_title="Clustering", layout="wide")

BIRU, BIRU_MUDA, UNGU = "#2563EB", "#EEF4FF", "#8B5CF6"
G900, G700, G500, G200, G100 = "#111827", "#374151", "#6B7280", "#EAECF0", "#F3F4F6"
KLASTER = ["Beban Rendah", "Beban Sedang", "Beban Tinggi"]
WARNA = {"Beban Rendah": "#C7D7FE", "Beban Sedang": "#7AA2F7", "Beban Tinggi": "#1D4ED8"}
POLA = ["Stabil", "Membaik", "Fluktuatif", "Memburuk"]
BADGE_POLA = {"Stabil": "abu", "Membaik": "hijau", "Fluktuatif": "kuning", "Memburuk": "merah"}
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
         "Agustus", "September", "Oktober", "November", "Desember"]

FITUR = ["sd_rasio_murid_guru", "sd_murid_per_sekolah", "smp_rasio_murid_guru", "smp_murid_per_sekolah"]
KANDIDAT = ["sd_rasio_murid_guru", "sd_murid_per_sekolah", "sd_guru_per_sekolah",
            "smp_rasio_murid_guru", "smp_murid_per_sekolah", "smp_guru_per_sekolah"]
FITUR_Z = ["z_" + f for f in FITUR]
LABEL = {"sd_rasio_murid_guru": "Rasio murid-guru SD", "sd_murid_per_sekolah": "Murid per sekolah SD",
         "sd_guru_per_sekolah": "Guru per sekolah SD", "smp_rasio_murid_guru": "Rasio murid-guru SMP",
         "smp_murid_per_sekolah": "Murid per sekolah SMP", "smp_guru_per_sekolah": "Guru per sekolah SMP"}

# Ikon SVG untuk kartu KPI, ditulis langsung sebagai path
IKON = {
    "peta": '<path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/>',
    "kalender": '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "lapis": '<path d="m12 2 10 5-10 5L2 7l10-5Z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    "perisai": '<path d="M20 13c0 5-3.5 7.5-7.7 9a1 1 0 0 1-.6 0C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.2-2.7a1.2 1.2 0 0 1 1.6 0C14.5 3.8 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "turun": '<path d="M22 17 13.5 8.5l-5 5L2 7"/><path d="M16 17h6v-6"/>',
    "naik": '<path d="M22 7 13.5 15.5l-5-5L2 17"/><path d="M16 7h6v6"/>',
    "aktivitas": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "sekolah": '<path d="M3 21h18M5 21V7l7-4 7 4v14M9 21v-6h6v6"/>',
}
TINT = {"biru": ("#EEF4FF", "#2563EB"), "hijau": ("#ECFDF3", "#16A34A"), "kuning": ("#FFF7E6", "#D97706"),
        "ungu": ("#F3EEFF", "#7C3AED"), "merah": ("#FEF1F1", "#DC2626"), "abu": ("#F3F4F6", "#4B5563")}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, button, input, textarea, [data-testid="stMarkdownContainer"] {{ font-family: 'Inter', sans-serif; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1320px; padding: 2rem 2.2rem 1rem; }}
h1 {{ font-family: 'Inter', sans-serif !important; font-size: 1.75rem !important; font-weight: 600 !important; color: {G900}; padding: 0 !important; }}
.sub {{ color: {G500}; font-size: 0.9rem; margin-top: 0.2rem; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {G200}; }}
[data-testid="stSidebarNavLink"] {{ border-radius: 8px; padding: 0.45rem 0.7rem; margin: 1px 0; }}
[data-testid="stSidebarNavLink"] span {{ color: {G700} !important; font-weight: 500; font-size: 0.9rem; }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: {BIRU_MUDA}; }}
[data-testid="stSidebarNavLink"][aria-current="page"] span {{ color: {BIRU} !important; }}
div[class*="st-key-card_"] {{ background: #fff; border: 1px solid {G200} !important; border-radius: 14px;
    padding: 1.1rem 1.25rem 0.9rem; box-shadow: 0 1px 2px rgba(16,24,40,.04); }}
.ct {{ font-size: 0.98rem; font-weight: 600; color: {G900}; }}
.cs {{ font-size: 0.8rem; color: {G500}; margin-top: 0.1rem; }}
.kpi {{ background: #fff; border: 1px solid {G200}; border-radius: 14px; padding: 1.05rem 1.2rem; min-height: 124px; }}
.kpi .row {{ display: flex; gap: 0.85rem; align-items: center; }}
.kpi .ic {{ width: 42px; height: 42px; border-radius: 50%; display: grid; place-items: center; flex: none; }}
.kpi .lb {{ font-size: 0.82rem; color: {G500}; }}
.kpi .val {{ font-size: 1.6rem; font-weight: 600; color: {G900}; line-height: 1.25; }}
.kpi .ket {{ font-size: 0.78rem; color: {G500}; margin-top: 0.7rem; }}
.badge {{ display: inline-block; padding: 0.15rem 0.55rem; border-radius: 6px; font-size: 0.75rem; font-weight: 500; }}
.dot {{ display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.82rem; color: {G700}; }}
.dot::before {{ content: ""; width: 9px; height: 9px; border-radius: 50%; background: var(--c); }}
.legenda {{ display: flex; gap: 1.1rem; flex-wrap: wrap; margin: 0.5rem 0 0.2rem; }}
table.tb {{ width: 100%; border-collapse: collapse; border: none !important; font-size: 0.85rem; margin-top: 0.6rem; }}
table.tb th, table.tb td {{ border-left: none !important; border-right: none !important; border-top: none !important; }}
table.tb th {{ text-align: left; font-weight: 500; color: {G500}; font-size: 0.78rem; padding: 0.55rem 0.6rem; border-bottom: 1px solid {G200}; }}
table.tb td {{ padding: 0.62rem 0.6rem; border-bottom: 1px solid {G100}; color: {G900}; }}
table.tb td.num, table.tb th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.chip {{ display: inline-block; background: {G100}; color: {G700}; border-radius: 6px; padding: 0.2rem 0.55rem; font-size: 0.8rem; margin: 0 0.3rem 0.35rem 0; }}
.teks {{ font-size: 0.88rem; color: {G700}; line-height: 1.7; }}
.footer {{ color: {G500}; font-size: 0.76rem; padding: 1.6rem 0 0.4rem; border-top: 1px solid {G200}; margin-top: 1.6rem; }}
</style>
""", unsafe_allow_html=True)

pio.templates["mism"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, sans-serif", color=G500, size=12),
    colorway=[BIRU, UNGU, "#93B4F5", "#16A34A", "#D97706"],
    paper_bgcolor="white", plot_bgcolor="white", barcornerradius=5,
    xaxis=dict(gridcolor=G100, linecolor=G200, zeroline=False, automargin=True),
    yaxis=dict(gridcolor=G100, griddash="dot", linecolor="white", zeroline=False, automargin=True),
    legend=dict(title_text="", orientation="h", y=1.12, x=0, font=dict(color=G700)),
    margin=dict(l=8, r=8, t=30, b=8),
))
pio.templates.default = "mism"


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def kpi(kol, label, nilai, ikon, tint="biru", ket=""):
    bg, fg = TINT[tint]
    svg = (f'<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="{fg}" stroke-width="2" '
           f'stroke-linecap="round" stroke-linejoin="round">{IKON[ikon]}</svg>')
    kol.markdown(f'<div class="kpi"><div class="row"><div class="ic" style="background:{bg}">{svg}</div>'
                 f'<div><div class="lb">{label}</div><div class="val">{nilai}</div></div></div>'
                 f'<div class="ket">{ket}</div></div>', unsafe_allow_html=True)


def badge(teks, tint):
    bg, fg = TINT[tint]
    return f'<span class="badge" style="background:{bg};color:{fg}">{teks}</span>'


def dot(klaster, teks=None):
    return f'<span class="dot" style="--c:{WARNA[klaster]}">{klaster if teks is None else teks}</span>'


def legenda():
    html('<div class="legenda">' + "".join(dot(k) for k in KLASTER) + "</div>")


def kartu(key, judul, sub=None):
    box = st.container(border=True, key=f"card_{key}")
    box.markdown(f'<div class="ct">{judul}</div>' + (f'<div class="cs">{sub}</div>' if sub else ""),
                 unsafe_allow_html=True)
    return box


def tabel(df, num=()):
    head = "".join(f'<th class="{"num" if c in num else ""}">{c}</th>' for c in df.columns)
    rows = "".join("<tr>" + "".join(f'<td class="{"num" if c in num else ""}">{v}</td>' for c, v in r.items()) + "</tr>"
                   for _, r in df.iterrows())
    html(f'<table class="tb"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>')


def tampil(fig, tinggi=320):
    fig.update_layout(height=tinggi, legend_title_text="")
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def penjelasan(teks):
    with st.expander("Penjelasan grafik"):
        html(f'<div class="teks">{teks}</div>')


def header(judul, sub):
    st.title(judul)
    html(f'<div class="sub">{sub}</div>')
    st.write("")


def footer():
    html('<div class="footer">Sumber data Open Data Surabaya, Januari 2022 sampai Oktober 2026. '
         'Final Project Data Mining 2026.</div>')


@st.cache_data
def load_data():
    raw = pd.read_csv("FP-DM-A-04-DATASET.csv", sep=";")
    prep = pd.read_csv("FP-DM-A-04-DATA-PREPARED.csv")
    hasil = pd.read_csv("FP-DM-A-04-HASIL-KLASTER.csv")
    gerak = pd.read_csv("FP-DM-A-04-PERGERAKAN.csv")
    eval_k = pd.read_csv("FP-DM-A-04-EVALUASI-K.csv")
    evaluasi = pd.read_csv("FP-DM-A-04-EVALUASI.csv")
    hasil = hasil.merge(prep[["tahun", "kecamatan"] + FITUR_Z], on=["tahun", "kecamatan"])
    for d in [prep, hasil, gerak]:
        d["kec"] = d["kecamatan"].str.title()
    return raw, prep, hasil, gerak, eval_k, evaluasi


@st.cache_data
def kandidat_fitur(raw):
    # Mengulang langkah notebook 2 agar 6 kandidat fitur (termasuk guru per sekolah) bisa dikorelasikan
    d = raw.copy()
    d["kecamatan"] = d["kecamatan"].replace("ASEMROWO", "ASEM ROWO")
    d = d[(d["sd_sekolah"] > 0) & (d["sd_guru"] > 0) & (d["smp_sekolah"] > 0) & (d["smp_guru"] > 0)]
    d = d[d["periode"] != "Juni"].copy()
    for j in ["sd", "smp"]:
        d[f"{j}_rasio_murid_guru"] = d[f"{j}_murid"] / d[f"{j}_guru"]
        d[f"{j}_murid_per_sekolah"] = d[f"{j}_murid"] / d[f"{j}_sekolah"]
        d[f"{j}_guru_per_sekolah"] = d[f"{j}_guru"] / d[f"{j}_sekolah"]
    return d.groupby(["tahun", "kecamatan"])[KANDIDAT].mean().round(2).reset_index()


raw, prep, hasil, gerak, eval_k, evaluasi = load_data()
TAHUN = sorted(hasil["tahun"].unique())
pivot = hasil.pivot(index="kec", columns="tahun", values="Cluster")
URUT_KEC = pivot.mean(axis=1).sort_values(kind="stable").index.tolist()


def riwayat_dot(riwayat):
    return " ".join(dot(f"Beban {s}", "") for s in riwayat.split(" - "))


def ringkasan():
    header("Penerapan Algoritma K-Means untuk Pengelompokan Kecamatan di Kota Surabaya Berdasarkan "
           "Karakteristik Pemerataan Sumber Daya Pendidikan pada Jenjang SD dan SMP",
           "Pengelompokan 31 kecamatan berdasarkan beban relatif sumber daya pendidikan setiap tahun, 2022 sampai 2026")
    n_stabil = int((gerak["pola"] == "Stabil").sum())
    c = st.columns(4)
    kpi(c[0], "Kecamatan", 31, "peta", "biru", "Seluruh kecamatan Surabaya")
    kpi(c[1], "Periode", "2022–2026", "kalender", "hijau", "Clustering terpisah setiap tahun")
    kpi(c[2], "Jumlah klaster", "K = 3", "lapis", "biru", "Beban rendah, sedang, tinggi")
    kpi(c[3], "Kecamatan stabil", f"{n_stabil} / 31", "perisai", "ungu", "Tidak pernah berpindah klaster")
    st.write("")

    c1, c2 = st.columns([3, 2])
    with c1:
        with kartu("komposisi", "Komposisi klaster per tahun", "Jumlah kecamatan di setiap klaster"):
            kom = hasil.groupby(["tahun", "nama_klaster"]).size().reset_index(name="n")
            fig = px.bar(kom, x="tahun", y="n", color="nama_klaster", text="n", color_discrete_map=WARNA,
                         category_orders={"nama_klaster": KLASTER}, labels={"tahun": "", "n": "Jumlah kecamatan"})
            fig.update_traces(textposition="inside")
            fig.update_xaxes(type="category")
            tampil(fig, 340)
            penjelasan("Grafik ini menunjukkan berapa kecamatan yang masuk ke setiap klaster pada tiap tahun. "
                       "Stacked bar dipakai karena jumlah kecamatan selalu 31, sehingga setiap batang menggambarkan "
                       "pembagian satu kesatuan. Setiap batang adalah satu tahun dan setiap warna adalah satu klaster. "
                       "Hasilnya, Beban Sedang selalu menjadi klaster terbesar (15 sampai 20 kecamatan), sedangkan "
                       "Beban Tinggi hanya berisi 1 sampai 4 kecamatan. Hal ini menunjukkan sebagian besar kecamatan "
                       "memiliki beban mendekati rata-rata kota. Grafik ini menjawab tujuan pertama penelitian tentang "
                       "pengelompokan setiap tahun. Keterbatasannya, klaster dibentuk terpisah setiap tahun sehingga "
                       "perubahan jumlah anggota tidak bisa langsung dibaca sebagai perubahan kondisi pendidikan.")
    with c2:
        with kartu("temuan", "Temuan utama"):
            html('<div class="teks">Kenjeran berada di klaster Beban Tinggi selama lima tahun berturut-turut, '
                 'dengan rasio murid-guru SMP dan jumlah murid per sekolah jauh di atas kecamatan lain. '
                 f'{n_stabil} dari 31 kecamatan tidak pernah berpindah klaster. Benowo turun dari Beban Tinggi ke '
                 'Beban Sedang mulai 2025, bersamaan dengan kenaikan jumlah guru yang tercatat pada Februari 2025.'
                 '<br><br>Nilai silhouette untuk K = 3 berada di kisaran 0,22 sampai 0,28, sehingga batas antarklaster '
                 'tidak terlalu tegas. Klaster bersifat relatif per tahun, jadi perpindahan klaster menunjukkan posisi '
                 'kecamatan dibandingkan kecamatan lain, bukan perubahan kondisi secara absolut.</div>')
    footer()


def pemahaman_data():
    header("Pemahaman data", "Data understanding pada data mentah bulanan sebelum preprocessing")
    kolom = ["sd_sekolah", "sd_murid", "sd_guru", "sd_rasio", "smp_sekolah", "smp_murid", "smp_guru", "smp_rasio"]

    with kartu("raw", "Dataset mentah", f"{len(raw):,} baris dan {raw.shape[1]} atribut".replace(",", ".")):
        st.dataframe(raw, width="stretch", height=300)
    with kartu("desc", "Statistik deskriptif atribut SD dan SMP"):
        st.dataframe(raw[kolom].describe().round(2), width="stretch")
        st.caption("Nilai maksimum rasio mencapai ribuan dan jumlah murid ada yang mendekati 0, tanda format angka rusak.")

    tren = raw.copy()
    tren["waktu"] = pd.to_datetime(dict(year=tren["tahun"], day=1,
                                        month=tren["periode"].map({b: i + 1 for i, b in enumerate(BULAN)})))
    total = tren.groupby("waktu")[["sd_murid", "smp_murid", "sd_guru", "smp_guru"]].sum().reset_index()
    with kartu("tren", "Total murid dan guru per bulan", "Kota Surabaya, Januari 2022 sampai Oktober 2026"):
        pilih = st.segmented_control("Data", ["Murid", "Guru"], default="Murid", label_visibility="collapsed") or "Murid"
        kol = ["sd_murid", "smp_murid"] if pilih == "Murid" else ["sd_guru", "smp_guru"]
        fig = go.Figure()
        for k, w, nm in [(kol[0], BIRU, "SD"), (kol[1], UNGU, "SMP")]:
            fig.add_trace(go.Scatter(x=total["waktu"], y=total[k], name=nm, mode="lines+markers",
                                     line=dict(color=w, width=2), marker_size=4))
        juni = total[total["waktu"].dt.month == 6]
        fig.add_trace(go.Scatter(x=juni["waktu"], y=juni[kol[0]], name="Bulan Juni", mode="markers",
                                 marker=dict(size=10, color="rgba(0,0,0,0)", line=dict(color="#DC2626", width=2))))
        fig.add_vline(x=pd.Timestamp("2025-02-01").timestamp() * 1000, line_dash="dot", line_color=G500)
        fig.add_annotation(x=pd.Timestamp("2025-02-01"), y=1, yref="paper", text="Februari 2025", showarrow=False,
                           xanchor="left", font=dict(size=11, color=G500))
        fig.update_layout(yaxis_title=f"Jumlah {pilih.lower()}")
        tampil(fig, 340)
        penjelasan("Grafik ini dipakai untuk melihat perubahan jumlah murid dan guru setiap bulan. Grafik garis dipilih "
                   "karena datanya berurutan waktu, sehingga naik turunnya nilai mudah diikuti. Sumbu mendatar adalah "
                   "bulan, sumbu tegak adalah jumlah, dan lingkaran merah menandai bulan Juni. Hasilnya, jumlah murid "
                   "selalu turun di bulan Juni lalu naik lagi, sedangkan jumlah guru naik tajam pada Februari 2025 "
                   "sementara jumlah murid tetap. Penurunan Juni terjadi berulang setiap tahun sehingga dibaca sebagai "
                   "masa kelulusan, sedangkan penurunan ekstrem di Juni 2022 berasal dari format angka yang rusak. "
                   "Temuan ini menjadi dasar mengeluarkan data Juni dan mencatat lonjakan guru sebagai keterbatasan. "
                   "Keterbatasannya, grafik ini menampilkan total kota sehingga perbedaan antarkecamatan tidak terlihat.")

    with kartu("sekolah", "Jumlah sekolah per kecamatan"):
        a, b = st.columns(2)
        tahun = a.selectbox("Tahun", TAHUN, index=len(TAHUN) - 1, key="eda_tahun")
        jenjang = b.segmented_control("Jenjang", ["SD", "SMP"], default="SD") or "SD"
        akhir = tren[tren["tahun"] == tahun]["waktu"].max()
        snap = tren[(tren["waktu"] == akhir) & (tren["sd_sekolah"] > 0)].copy()
        snap["kecamatan"] = snap["kecamatan"].str.title()
        ks = "sd_sekolah" if jenjang == "SD" else "smp_sekolah"
        fig = px.bar(snap.sort_values(ks, ascending=False), x="kecamatan", y=ks,
                     labels={ks: f"Jumlah {jenjang}", "kecamatan": ""},
                     color_discrete_sequence=[BIRU if jenjang == "SD" else UNGU])
        fig.update_xaxes(tickangle=-50)
        tampil(fig, 360)
        st.caption(f"Data {BULAN[akhir.month - 1]} {tahun}.")
        penjelasan("Grafik ini membandingkan jumlah sekolah antarkecamatan. Bar chart dipakai karena datanya berupa "
                   "jumlah pada setiap kategori, sehingga perbandingan tinggi batang mudah dibaca. Kecamatan diurutkan "
                   "dari jumlah sekolah terbanyak. Hasilnya, jumlah sekolah sangat bervariasi, misalnya Sawahan memiliki "
                   "41 SD sedangkan Jambangan dan Asem Rowo hanya 7. Perbedaan ini lebih banyak dipengaruhi ukuran dan "
                   "jumlah penduduk kecamatan. Karena itu jumlah mutlak tidak dipakai sebagai fitur, melainkan diubah "
                   "menjadi rasio agar sesuai dengan tujuan mengukur pemerataan. Keterbatasannya, grafik hanya "
                   "menampilkan satu bulan pada tahun yang dipilih.")

    c1, c2 = st.columns(2)
    with c1:
        with kartu("missing", "Missing value", "Atribut SD dan SMP"):
            mv = raw[kolom].isnull().sum()
            tabel(pd.DataFrame({"Atribut": mv.index, "Jumlah": mv.values}), num=("Jumlah",))
    with c2:
        with kartu("bulan", "Ketersediaan bulan per tahun", "2024 tanpa Juli, 2026 sampai Oktober"):
            st.dataframe(pd.crosstab(raw["tahun"], pd.Categorical(raw["periode"], categories=BULAN, ordered=True)),
                         width="stretch")
    footer()


def persiapan_data():
    header("Persiapan data", "Data preparation, dari data bulanan menjadi fitur tahunan yang siap di-clustering")
    c1, c2 = st.columns([3, 2])
    with c1:
        with kartu("penanganan", "Temuan dan penanganan"):
            t = [("Atribut MI, MTs, dan identitas wilayah", "Dihapus", "abu"),
                 ("Penulisan ASEMROWO dan ASEM ROWO", "Diseragamkan", "biru"),
                 ("Dua baris Asem Rowo bernilai 0", "Dihapus", "abu"),
                 ("Kolom rasio bawaan tidak konsisten", "Dihitung ulang", "biru"),
                 ("Murid turun setiap Juni dan format rusak Juni 2022", "Dikeluarkan", "abu"),
                 ("Jumlah bulan per tahun berbeda", "Dirata-rata", "biru"),
                 ("Kenaikan jumlah guru Februari 2025", "Dicatat", "kuning"),
                 ("Outlier Kenjeran, Benowo, dan Bulak", "Dipertahankan", "hijau")]
            tabel(pd.DataFrame({"Temuan": [a for a, _, _ in t], "Penanganan": [badge(b, w) for _, b, w in t]}))
    with c2:
        with kartu("alur", "Alur jumlah data"):
            tabel(pd.DataFrame({
                "Langkah": ["Data awal", "Hapus baris bernilai 0", "Keluarkan bulan Juni", "Agregasi tahunan"],
                "Jumlah baris": ["1.767", "1.765", "1.610", "155"]}), num=("Jumlah baris",))
            st.caption("155 baris berasal dari 31 kecamatan dikali 5 tahun.")

    with kartu("korelasi", "Korelasi enam kandidat fitur",
               "Guru per sekolah tidak dipakai sebagai fitur clustering"):
        metode = st.segmented_control("Metode", ["Pearson", "Spearman"], default="Pearson",
                                      label_visibility="collapsed") or "Pearson"
        kor = kandidat_fitur(raw)[KANDIDAT].corr(method=metode.lower()).round(2)
        nama = [LABEL[k] + (" (tidak dipakai)" if k not in FITUR else "") for k in KANDIDAT]
        kor.index, kor.columns = nama, nama
        fig = px.imshow(kor, text_auto=True, zmin=-1, zmax=1, color_continuous_scale=[[0, "#DC2626"], [0.5, "#FFFFFF"], [1, BIRU]])
        tampil(fig, 440)
        penjelasan("Grafik ini dipakai untuk melihat kekuatan hubungan antar enam kandidat fitur sebelum dipilih. "
                   "Heatmap dipilih karena hasil korelasi berbentuk matriks, dan warna memudahkan melihat pasangan yang "
                   "hubungannya kuat. Warna biru berarti korelasi positif, merah negatif, dan putih mendekati nol. "
                   "Hasilnya, guru per sekolah SD berkorelasi 0,75 dengan murid per sekolah SD (Spearman 0,81), dan pada "
                   "SMP korelasinya 0,68. Selain berkorelasi tinggi, guru per sekolah juga bisa dihitung dari murid per "
                   "sekolah dibagi rasio murid-guru, sehingga informasinya sudah terwakili oleh dua fitur lain. Karena "
                   "itu guru per sekolah tidak dipakai agar aspek jumlah guru tidak terhitung dua kali dalam jarak "
                   "K-Means. Pearson dipakai karena fiturnya numerik kontinu dan Spearman sebagai pembanding karena ada "
                   "outlier. Keterbatasannya, korelasi hanya menunjukkan keterkaitan, bukan sebab akibat.")

    with kartu("box_tahun", "Sebaran fitur per tahun", "Hasil agregasi rata-rata bulanan tanpa Juni"):
        f = st.selectbox("Fitur", FITUR, format_func=LABEL.get)
        fig = px.box(prep, x="tahun", y=f, points="all", hover_name="kec", labels={f: LABEL[f], "tahun": ""},
                     color_discrete_sequence=[BIRU])
        fig.update_xaxes(type="category")
        tampil(fig, 340)
        penjelasan("Grafik ini dipakai untuk melihat sebaran nilai fitur dan nilai ekstrem pada setiap tahun. Boxplot "
                   "dipilih karena menampilkan median, kuartil, dan outlier sekaligus, sehingga tahun yang satu mudah "
                   "dibandingkan dengan tahun lain. Garis di tengah kotak adalah median, kotak adalah rentang kuartil "
                   "pertama sampai ketiga, dan setiap titik adalah satu kecamatan. Hasilnya, ada kecamatan yang nilainya "
                   "jauh di atas yang lain, misalnya Kenjeran pada rasio murid-guru. Outlier ini dipertahankan karena "
                   "menggambarkan kondisi nyata, dan kecamatan seperti inilah yang ingin ditemukan melalui clustering. "
                   "Keterbatasannya, boxplot tidak menunjukkan hubungan antar fitur.")

    with kartu("standar", "Sebelum dan sesudah standardisasi", "Standardisasi Z-score dengan StandardScaler"):
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Sebelum (satuan asli)", "Sesudah (Z-score)"])
        for f, z in zip(FITUR, FITUR_Z):
            fig.add_trace(go.Box(y=prep[f], name=LABEL[f], marker_color=BIRU, showlegend=False), 1, 1)
            fig.add_trace(go.Box(y=prep[z], name=LABEL[f], marker_color=UNGU, showlegend=False), 1, 2)
        fig.update_xaxes(tickangle=-25)
        tampil(fig, 380)
        penjelasan("Grafik ini dipakai untuk menunjukkan perubahan skala fitur akibat standardisasi. Boxplot berdampingan "
                   "dipilih agar skala keempat fitur bisa dibandingkan sebelum dan sesudah diubah. Panel kiri memakai "
                   "satuan asli dan panel kanan memakai Z-score. Hasilnya, sebelum standardisasi murid per sekolah "
                   "bernilai ratusan sedangkan rasio murid-guru hanya belasan sampai puluhan, sehingga murid per sekolah "
                   "akan mendominasi jarak Euclidean. Setelah standardisasi, keempat fitur memiliki rata-rata 0 dan "
                   "standar deviasi 1. Langkah ini perlu karena K-Means mengelompokkan berdasarkan jarak. Scaler di-fit "
                   "pada gabungan seluruh tahun agar skala setiap tahun sama. Keterbatasannya, standardisasi tidak "
                   "menghilangkan outlier, sehingga outlier tetap berpengaruh pada K-Means.")
    footer()


def pemodelan():
    header("Pemodelan", "Cek kecenderungan klaster dan penentuan jumlah klaster untuk setiap tahun")
    c = st.columns(len(TAHUN))
    for kol, (_, r) in zip(c, evaluasi.iterrows()):
        kpi(kol, f"Hopkins {int(r['tahun'])}", f"{r['hopkins']:.3f}", "target", "biru", "Di bawah 0,5")
    st.caption("Hopkins statistic mendekati 0 berarti data cenderung membentuk klaster, sekitar 0,5 berarti tersebar "
               "merata. Nilai 0,37 sampai 0,41 menunjukkan kecenderungan klaster yang tidak terlalu kuat.")

    pilih = st.segmented_control("Tahun", TAHUN, default=TAHUN, selection_mode="multi", key="k_tahun") or TAHUN
    data_k = eval_k[eval_k["tahun"].isin(pilih)].astype({"tahun": str})
    warna_tahun = dict(zip(map(str, TAHUN), ["#1D4ED8", "#7AA2F7", UNGU, "#16A34A", "#D97706"]))
    c1, c2 = st.columns(2)
    with c1:
        with kartu("elbow", "Metode elbow", "WCSS untuk K = 1 sampai 10"):
            fig = px.line(data_k.dropna(subset=["wcss"]), x="K", y="wcss", color="tahun", markers=True,
                          color_discrete_map=warna_tahun, labels={"wcss": "WCSS"})
            fig.add_vline(x=3, line_dash="dot", line_color=G500, annotation_text="K dipilih", annotation_font_size=11)
            tampil(fig, 300)
            penjelasan("Grafik ini dipakai untuk melihat penurunan WCSS (Within-Cluster Sum of Squares, jumlah kuadrat "
                       "jarak anggota ke centroid) saat jumlah klaster ditambah. Grafik garis dipilih karena K berurutan "
                       "dan yang dicari adalah titik siku saat penurunan mulai melandai. Hasilnya, penurunan terbesar "
                       "terjadi dari K = 1 ke K = 2, lalu penurunan berikutnya relatif mirip sampai K = 5, sehingga siku "
                       "tidak terlihat tegas. Garis putus-putus hanya menandai K yang dipilih, bukan letak siku. Grafik "
                       "ini menjadi salah satu dasar menentukan jumlah klaster. Keterbatasannya, WCSS selalu turun saat K "
                       "bertambah, sehingga metode ini perlu dibandingkan dengan silhouette.")
    with c2:
        with kartu("silhouette", "Metode silhouette", "Rata-rata silhouette untuk K = 2 sampai 7"):
            sil = data_k.dropna(subset=["silhouette"])
            fig = px.line(sil, x="K", y="silhouette", color="tahun", markers=True, color_discrete_map=warna_tahun,
                          labels={"silhouette": "Rata-rata silhouette"})
            maks = sil.loc[sil.groupby("tahun")["silhouette"].idxmax()]
            fig.add_trace(go.Scatter(x=maks["K"], y=maks["silhouette"], mode="markers", name="Tertinggi",
                                     marker=dict(symbol="star", size=14, color="#D97706")))
            fig.add_vline(x=3, line_dash="dot", line_color=G500, annotation_text="K dipilih", annotation_font_size=11)
            tampil(fig, 300)
            penjelasan("Grafik ini dipakai untuk melihat kualitas pemisahan klaster pada setiap nilai K. Silhouette "
                       "mengukur seberapa dekat suatu kecamatan dengan anggota klasternya dibandingkan dengan klaster "
                       "terdekat lain, dengan nilai antara minus 1 dan 1. Grafik garis dipilih agar nilai pada setiap K "
                       "mudah dibandingkan, dan tanda bintang menunjukkan nilai tertinggi di setiap tahun. Hasilnya, nilai "
                       "tertinggi ada pada K = 2 untuk 2022 sampai 2025 dan K = 5 untuk 2026. K = 3 tidak pernah menjadi "
                       "yang tertinggi. Berbeda dengan elbow yang hanya melihat kekompakan, silhouette juga melihat "
                       "keterpisahan antarklaster. Keterbatasannya, seluruh nilai berada di bawah 0,4 sehingga struktur "
                       "klaster tergolong lemah.")

    with st.expander("Tabel nilai silhouette per K"):
        t = eval_k.dropna(subset=["silhouette"]).pivot(index="K", columns="tahun", values="silhouette")
        t["rata-rata"] = t.mean(axis=1)
        st.dataframe(t.round(3), width="stretch")

    with kartu("keputusan", "Alasan memilih K = 3"):
        html('<div class="teks">Secara statistik K = 3 bukan pilihan terbaik, karena silhouette tertinggi ada pada K = 2 '
             'atau K = 5. K = 3 dipilih karena hasil elbow tidak tegas dan K = 3 masih berada di rentangnya. K = 2 hanya '
             'membagi kecamatan menjadi kelompok berat dan ringan, dengan jumlah anggota kelompok berat yang berubah '
             'dari 7 sampai 11 kecamatan pada 2022 hingga 2025 menjadi 14 kecamatan pada 2026. Tiga tingkat beban, '
             'yaitu rendah, sedang, dan tinggi, lebih berguna untuk menentukan prioritas kebijakan. K yang sama dipakai '
             'untuk semua tahun agar pergerakan klaster bisa dibandingkan.</div>')
    footer()


def evaluasi_klaster():
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    with c1:
        st.title("Evaluasi klaster")
        html('<div class="sub">Kualitas, karakteristik, dan keterbatasan hasil K-Means dengan K = 3</div>')
    tahun = c2.segmented_control("Tahun", TAHUN, default=TAHUN[-1], key="ev_tahun") or TAHUN[-1]
    st.write("")
    g = hasil[hasil["tahun"] == tahun].copy()
    ev = evaluasi[evaluasi["tahun"] == tahun].iloc[0]

    c = st.columns(4)
    for kol, k, tint in zip(c, KLASTER, ["biru", "biru", "ungu"]):
        kpi(kol, k, int((g["nama_klaster"] == k).sum()), "sekolah", tint, f"Kecamatan pada {tahun}")
    kpi(c[3], "Silhouette", f"{ev['silhouette']:.3f}", "target", "hijau",
        f"{int(ev['kecamatan_silhouette_negatif'])} kecamatan bernilai negatif")
    st.write("")

    c1, c2 = st.columns([2, 3])
    with c1:
        with kartu("validasi", "Validasi K = 3 setiap tahun"):
            tabel(pd.DataFrame({"Tahun": evaluasi["tahun"], "Silhouette": evaluasi["silhouette"].map("{:.3f}".format),
                                "Negatif": evaluasi["kecamatan_silhouette_negatif"],
                                "WCSS": evaluasi["wcss_k3"].map("{:.2f}".format)}),
                  num=("Silhouette", "Negatif", "WCSS"))
    with c2:
        with kartu("sil_plot", "Silhouette plot", f"Nilai silhouette setiap kecamatan, {tahun}"):
            g["sil"] = silhouette_samples(g[FITUR_Z], g["Cluster"])
            urut = g.sort_values(["Cluster", "sil"])
            fig = px.bar(urut, x="sil", y="kec", color="nama_klaster", orientation="h", color_discrete_map=WARNA,
                         category_orders={"nama_klaster": KLASTER}, labels={"sil": "Nilai silhouette", "kec": ""})
            fig.update_yaxes(categoryorder="array", categoryarray=urut["kec"].tolist(), tickfont_size=10)
            fig.add_vline(x=g["sil"].mean(), line_dash="dot", line_color="#DC2626")
            fig.update_layout(barcornerradius=2)
            tampil(fig, 560)
            penjelasan("Grafik ini dipakai untuk melihat kualitas pengelompokan pada setiap kecamatan, bukan hanya "
                       "rata-ratanya. Silhouette plot dipilih karena merupakan alat bantu visual untuk menilai hasil "
                       "clustering per anggota. Setiap batang adalah satu kecamatan, warnanya menunjukkan klaster, dan "
                       "garis merah adalah rata-rata silhouette tahun tersebut. Nilai positif berarti kecamatan lebih "
                       "dekat ke klasternya sendiri, sedangkan nilai negatif berarti kecamatan berada di perbatasan dan "
                       "lebih dekat ke klaster lain. Kecamatan bernilai negatif paling mudah berpindah klaster antartahun "
                       "walaupun perubahannya kecil. Klaster yang hanya berisi satu kecamatan diberi nilai 0. "
                       "Keterbatasannya, silhouette dihitung pada data Z-score sehingga tidak langsung menunjukkan "
                       "besarnya perbedaan dalam satuan asli.")

    with kartu("profil", "Profil centroid", f"Rata-rata fitur asli anggota setiap klaster, {tahun}"):
        p = g.groupby("nama_klaster")[FITUR].mean().reindex(KLASTER).round(1)
        p.insert(0, "Anggota", g["nama_klaster"].value_counts().reindex(KLASTER).values)
        p = p.rename(columns=LABEL).reset_index().rename(columns={"nama_klaster": "Klaster"})
        p["Klaster"] = p["Klaster"].map(dot)
        tabel(p, num=tuple(p.columns[1:]))
        st.caption("Ditampilkan sebagai tabel karena keempat fitur memiliki satuan berbeda.")

    c1, c2 = st.columns(2)
    with c1:
        with kartu("pca", "Proyeksi PCA", "Principal Component Analysis, hanya untuk visualisasi"):
            legenda()
            pca = PCA(n_components=2).fit(prep[FITUR_Z])
            xy = pca.transform(g[FITUR_Z])
            g["PC1"], g["PC2"] = xy[:, 0], xy[:, 1]
            v1, v2 = pca.explained_variance_ratio_ * 100
            fig = px.scatter(g, x="PC1", y="PC2", color="nama_klaster", hover_name="kec", color_discrete_map=WARNA,
                             category_orders={"nama_klaster": KLASTER},
                             labels={"PC1": f"PC1 ({v1:.1f}% variansi)", "PC2": f"PC2 ({v2:.1f}% variansi)"})
            fig.update_traces(marker=dict(size=11, line=dict(width=1, color="white")))
            pusat = pca.transform(g.groupby("nama_klaster")[FITUR_Z].mean())
            fig.add_trace(go.Scatter(x=pusat[:, 0], y=pusat[:, 1], mode="markers", name="Centroid", hoverinfo="skip",
                                     marker=dict(symbol="x", size=11, color=G900)))
            fig.update_layout(showlegend=False)
            tampil(fig, 340)
            penjelasan("Grafik ini dipakai untuk melihat posisi kecamatan dan pemisahan klaster dalam dua dimensi. Karena "
                       "clustering memakai empat fitur, PCA (Principal Component Analysis) dipakai untuk meringkasnya "
                       "menjadi dua komponen. Setiap titik adalah satu kecamatan dan tanda silang adalah centroid. "
                       f"Dua komponen ini menjelaskan {v1 + v2:.1f}% variasi data, sehingga gambarannya cukup mewakili. "
                       "Hasilnya, kecamatan Beban Tinggi terletak jauh di sisi kanan, sedangkan Beban Rendah dan Beban "
                       "Sedang letaknya berdekatan, sesuai dengan nilai silhouette yang rendah. PCA hanya dipakai untuk "
                       "visualisasi, tidak untuk proses clustering. Keterbatasannya, sumbu PC1 dan PC2 adalah gabungan "
                       "fitur sehingga tidak bisa dibaca dalam satuan asli.")
    with c2:
        with kartu("duafitur", "Dua fitur dalam satuan asli"):
            a, b = st.columns(2)
            x = a.selectbox("Sumbu X", FITUR, index=0, format_func=LABEL.get)
            y = b.selectbox("Sumbu Y", FITUR, index=2, format_func=LABEL.get)
            fig = px.scatter(g, x=x, y=y, color="nama_klaster", hover_name="kec", color_discrete_map=WARNA,
                             category_orders={"nama_klaster": KLASTER}, labels=LABEL)
            fig.update_traces(marker=dict(size=11, line=dict(width=1, color="white")))
            fig.update_layout(showlegend=False)
            tampil(fig, 300)
            penjelasan("Grafik ini melengkapi PCA dengan menampilkan dua fitur dalam satuan aslinya. Scatter plot dipilih "
                       "karena cocok untuk melihat hubungan dua variabel numerik. Setiap titik adalah satu kecamatan dan "
                       "warnanya menunjukkan klaster. Dengan memilih rasio murid-guru SD dan SMP, terlihat bahwa kecamatan "
                       "Beban Tinggi memiliki rasio yang jauh lebih besar. Grafik ini membantu menjelaskan alasan suatu "
                       "kecamatan masuk ke klaster tertentu. Keterbatasannya, hanya dua dari empat fitur yang terlihat, "
                       "sehingga klaster bisa tampak tumpang tindih walaupun terpisah pada fitur lain.")

    with kartu("anggota", "Anggota klaster", str(tahun)):
        cols = st.columns(3)
        for kol, k in zip(cols, KLASTER):
            nama = sorted(g[g["nama_klaster"] == k]["kec"])
            kol.markdown(f'<div style="margin:.6rem 0 .5rem">{dot(k)} <span class="cs">({len(nama)})</span></div>'
                         + "".join(f'<span class="chip">{n}</span>' for n in nama), unsafe_allow_html=True)

    with kartu("centroid_tahun", "Profil centroid antartahun", "Rata-rata fitur asli setiap klaster dari 2022 sampai 2026"):
        f = st.selectbox("Fitur", FITUR, format_func=LABEL.get, key="fitur_centroid")
        cen = hasil.groupby(["tahun", "nama_klaster"])[f].mean().reset_index()
        rata = prep.groupby("tahun")[f].mean().reset_index()
        fig = px.line(cen, x="tahun", y=f, color="nama_klaster", markers=True, color_discrete_map=WARNA,
                      category_orders={"nama_klaster": KLASTER}, labels={f: LABEL[f], "tahun": ""})
        fig.add_trace(go.Scatter(x=rata["tahun"], y=rata[f], name="Rata-rata kota", line=dict(dash="dot", color="#9CA3AF")))
        fig.update_xaxes(tickvals=TAHUN)
        tampil(fig, 320)
        penjelasan("Grafik ini dipakai untuk melihat perubahan karakteristik setiap klaster dari tahun ke tahun. Grafik "
                   "garis dipilih karena datanya berurutan waktu. Setiap garis berwarna adalah satu klaster dan garis "
                   "putus-putus adalah rata-rata kota. Hasilnya, pada rasio murid-guru SD ketiga klaster turun bersamaan "
                   "pada 2025, bersamaan dengan kenaikan jumlah guru yang tercatat pada Februari 2025. Artinya batas "
                   "klaster ikut bergeser setiap tahun, karena model dibentuk terpisah untuk setiap tahun. Karena itu "
                   "perpindahan kecamatan ke klaster beban rendah tidak otomatis membuktikan kondisi pendidikannya "
                   "membaik. Keterbatasannya, anggota klaster berbeda setiap tahun sehingga garis ini membandingkan "
                   "kelompok yang isinya tidak selalu sama.")
    footer()


def pergerakan():
    header("Pergerakan klaster", "Perubahan keanggotaan klaster setiap kecamatan dari 2022 sampai 2026")
    jml = gerak["pola"].value_counts()
    info = {"Stabil": ("perisai", "biru", "Kecamatan tidak pernah pindah"),
            "Membaik": ("turun", "hijau", "Kecamatan, 2026 lebih ringan"),
            "Fluktuatif": ("aktivitas", "kuning", "Kecamatan, pindah lalu kembali"),
            "Memburuk": ("naik", "merah", "Kecamatan, 2026 lebih berat")}
    c = st.columns(4)
    for kol, p in zip(c, POLA):
        ik, tint, ket = info[p]
        kpi(kol, p, int(jml.get(p, 0)), ik, tint, ket)
    st.caption("Membaik dan memburuk dibaca relatif terhadap kecamatan lain pada tahun yang sama.")

    c1, c2 = st.columns([2, 3])
    with c1:
        with kartu("peta", "Peta pergerakan"):
            legenda()
            p = pivot.loc[URUT_KEC]
            teks = p.replace(dict(enumerate(KLASTER)))
            fig = go.Figure(go.Heatmap(z=p.values, x=[str(t) for t in p.columns], y=p.index, customdata=teks.values,
                                       colorscale=[[0, WARNA[KLASTER[0]]], [0.5, WARNA[KLASTER[1]]], [1, WARNA[KLASTER[2]]]],
                                       zmin=0, zmax=2, showscale=False, xgap=3, ygap=3,
                                       hovertemplate="%{y}, %{x}<br>%{customdata}<extra></extra>"))
            fig.update_layout(xaxis=dict(type="category", showgrid=False), yaxis=dict(showgrid=False, autorange="reversed"))
            tampil(fig, 820)
            penjelasan("Grafik ini dipakai untuk melihat klaster setiap kecamatan dari tahun ke tahun dalam satu tampilan. "
                       "Heatmap dipilih karena datanya berbentuk matriks kecamatan dikali tahun dengan isi kategori "
                       "berurutan, yaitu rendah, sedang, dan tinggi. Setiap baris adalah satu kecamatan, setiap kolom satu "
                       "tahun, dan warna makin gelap berarti beban makin tinggi. Kecamatan diurutkan dari rata-rata beban "
                       "terendah. Hasilnya, sebagian besar baris memiliki warna yang sama sepanjang lima tahun, Kenjeran "
                       "selalu gelap, dan beberapa kecamatan berubah warna pada 2023 atau 2024. Grafik ini menjawab tujuan "
                       "kedua penelitian tentang perubahan keanggotaan klaster. Keterbatasannya, warna hanya menunjukkan "
                       "posisi relatif pada tahun tersebut, bukan nilai absolut.")
    with c2:
        with kartu("pola", "Pola per kecamatan"):
            fil = st.segmented_control("Pola", POLA, default=["Membaik", "Fluktuatif", "Memburuk"],
                                       selection_mode="multi", label_visibility="collapsed") or POLA
            d = gerak[gerak["pola"].isin(fil)].sort_values(["pola", "kec"])
            tabel(pd.DataFrame({"Kecamatan": d["kec"], "Pola": [badge(p, BADGE_POLA[p]) for p in d["pola"]],
                                "Pindah": d["jumlah_perpindahan"], "Riwayat 2022 sampai 2026": d["riwayat"].map(riwayat_dot)}),
                  num=("Pindah",))
        with kartu("antartahun", "Perpindahan antartahun", "Jumlah kecamatan yang berpindah klaster"):
            rows = [{"periode": f"{a}–{b}", "Ke beban lebih tinggi": int((pivot[b] > pivot[a]).sum()),
                     "Ke beban lebih rendah": int((pivot[b] < pivot[a]).sum())} for a, b in zip(TAHUN[:-1], TAHUN[1:])]
            pp = pd.DataFrame(rows).melt(id_vars="periode", var_name="arah", value_name="n")
            fig = px.bar(pp, x="periode", y="n", color="arah", barmode="group", text="n",
                         labels={"periode": "", "n": "Jumlah kecamatan"},
                         color_discrete_map={"Ke beban lebih tinggi": "#1D4ED8", "Ke beban lebih rendah": "#C7D7FE"})
            tampil(fig, 300)
            penjelasan("Grafik ini dipakai untuk mengetahui kapan perpindahan klaster paling banyak terjadi. Bar chart "
                       "berkelompok dipilih karena membandingkan dua arah perpindahan pada setiap periode. Setiap kelompok "
                       "batang adalah pasangan dua tahun berurutan. Hasilnya, perpindahan terbanyak terjadi pada 2023 ke "
                       "2024 (7 kecamatan ke beban lebih rendah) dan 2024 ke 2025 (5 kecamatan ke beban lebih tinggi). "
                       "Sebagian besar perpindahan ini bersifat sementara karena kecamatan tersebut kembali ke klaster "
                       "awalnya. Keterbatasannya, arah perpindahan bersifat relatif terhadap kecamatan lain pada tahun yang "
                       "sama, jadi tidak bisa dibaca sebagai membaik atau memburuk secara absolut.")

    c1, c2 = st.columns([2, 3])
    with c1:
        with kartu("transisi", "Matriks transisi", "Gabungan seluruh pasangan tahun berurutan"):
            nama = dict(enumerate(KLASTER))
            dari = pd.concat([pivot[a].map(nama) for a in TAHUN[:-1]], ignore_index=True).rename("Dari")
            ke = pd.concat([pivot[b].map(nama) for b in TAHUN[1:]], ignore_index=True).rename("Ke")
            tr = pd.crosstab(dari, ke).reindex(index=KLASTER, columns=KLASTER, fill_value=0)
            fig = px.imshow(tr, text_auto=True, color_continuous_scale=[[0, "#FFFFFF"], [1, BIRU]])
            fig.update_layout(coloraxis_showscale=False)
            tampil(fig, 330)
            penjelasan("Grafik ini dipakai untuk melihat seberapa sering kecamatan berpindah dari satu klaster ke klaster "
                       "lain pada tahun berikutnya. Matriks transisi ditampilkan sebagai heatmap karena berupa tabel silang "
                       "jumlah perpindahan. Baris adalah klaster asal, kolom adalah klaster tujuan, dan angka di diagonal "
                       "berarti tidak berpindah. Hasilnya, 105 dari 124 transisi berada di diagonal, sehingga posisi "
                       "kecamatan cukup stabil. Tidak ada perpindahan langsung antara Beban Rendah dan Beban Tinggi. "
                       "Keterbatasannya, matriks ini menggabungkan semua tahun sehingga waktu perpindahan tidak terlihat. "
                       "Kekurangan itu dilengkapi oleh grafik perpindahan antartahun.")
    with c2:
        with kartu("detail", "Indikator asli per kecamatan", "Nilai fitur kecamatan dibandingkan rata-rata kota"):
            a, b = st.columns(2)
            kec = a.selectbox("Kecamatan", URUT_KEC[::-1])
            f = b.selectbox("Fitur", FITUR, format_func=LABEL.get, key="fitur_kec")
            inf = gerak[gerak["kec"] == kec].iloc[0]
            dk = hasil[hasil["kec"] == kec].sort_values("tahun")
            html(f'<div style="margin:.3rem 0">{badge(inf["pola"], BADGE_POLA[inf["pola"]])} '
                 f'<span class="cs">{inf["riwayat"]}</span></div>')
            rata = prep.groupby("tahun")[f].mean().reset_index()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=rata["tahun"], y=rata[f], mode="lines", name="Rata-rata kota",
                                     line=dict(dash="dot", color="#9CA3AF")))
            fig.add_trace(go.Scatter(x=dk["tahun"], y=dk[f], mode="lines+markers", name=kec, line=dict(color=BIRU, width=2),
                                     customdata=dk["nama_klaster"], hovertemplate="%{x}: %{y:.1f}<br>%{customdata}<extra></extra>",
                                     marker=dict(size=12, color=[WARNA[k] for k in dk["nama_klaster"]], line=dict(width=1.5, color=BIRU))))
            fig.update_layout(xaxis=dict(tickvals=TAHUN), yaxis_title=LABEL[f])
            tampil(fig, 260)
            penjelasan("Grafik ini dipakai untuk melihat perubahan nilai asli satu kecamatan dari tahun ke tahun. Grafik "
                       "garis dipilih karena datanya berurutan waktu, dan garis rata-rata kota dipakai sebagai pembanding. "
                       "Warna titik menunjukkan klaster kecamatan pada tahun tersebut. Grafik ini penting karena klaster "
                       "dibentuk terpisah setiap tahun, sehingga perpindahan klaster perlu dicek pada nilai aslinya. "
                       "Contohnya Benowo, rasio murid-guru SMP turun dari 37,7 pada 2024 menjadi 20,7 pada 2025, bersamaan "
                       "dengan turunnya rata-rata kota dari 21,2 menjadi 16,4, sedangkan murid per sekolah SMP tetap sekitar "
                       "535. Jadi perpindahannya ke Beban Sedang perlu dibaca hati-hati. Keterbatasannya, grafik hanya "
                       "menampilkan satu fitur dalam satu waktu.")
    footer()


st.logo("logo.svg", size="large")
nav = st.navigation({
    "Ringkasan": [st.Page(ringkasan, title="Ringkasan", icon=":material/space_dashboard:", default=True)],
    "Tahapan penelitian": [
        st.Page(pemahaman_data, title="Pemahaman data", icon=":material/table_chart:", url_path="pemahaman-data"),
        st.Page(persiapan_data, title="Persiapan data", icon=":material/cleaning_services:", url_path="persiapan-data"),
        st.Page(pemodelan, title="Pemodelan", icon=":material/tune:", url_path="pemodelan"),
        st.Page(evaluasi_klaster, title="Evaluasi klaster", icon=":material/bubble_chart:", url_path="evaluasi"),
        st.Page(pergerakan, title="Pergerakan klaster", icon=":material/swap_horiz:", url_path="pergerakan")],
})
with st.sidebar:
    st.divider()
    st.caption("Sumber data Open Data Surabaya, data sekolah, murid, dan guru per kecamatan.")
    st.caption("Kelompok 4, Data Mining A")
nav.run()
