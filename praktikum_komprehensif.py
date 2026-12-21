#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Praktikum 8 - Data Mining Komprehensif
Alur: Advanced Data Cleaning -> K-Means (Elbow) -> Apriori & FP-Growth
      -> Prediksi IPK & Lama Studi (Random Forest) -> Laporan Kesimpulan.

Jalankan:  python3 praktikum_komprehensif.py
(file perilaku_mahasiswa.csv harus berada di folder yang sama / folder kerja)
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # backend non-interaktif (tanpa jendela grafik)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, f1_score)
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

SEED = 42                                   # seed tetap agar hasil bisa direproduksi
np.random.seed(SEED)

HASIL = "hasil"
os.makedirs(HASIL, exist_ok=True)           # folder keluaran dibuat di dalam skrip

# ---------------------------------------------------------------------------
# Konfigurasi kolom
# ---------------------------------------------------------------------------
KOLOM_NUMERIK = [
    "semester", "umur", "jam_belajar_per_hari", "jam_sosmed_per_hari",
    "jam_tidur_mlm", "jam_olahraga_minggu", "pct_kehadiran", "jml_tugas_smt",
    "jml_praktikum_smt", "kegiatan_organisasi", "akses_lms_minggu",
    "stress_level", "ipk_smt_lalu", "ipk", "lama_studi_tahun",
]
KOLOM_KATEGORIKAL = ["gender", "prodi", "status"]
KOLOM_BULAT = ["semester", "umur", "jml_tugas_smt", "jml_praktikum_smt",
               "kegiatan_organisasi", "akses_lms_minggu", "stress_level"]

# Batas nilai yang MASIH masuk akal (di luar batas = absurd -> dijadikan NaN)
BATAS_WAJAR = {
    "semester": (1, 14), "umur": (15, 60),
    "jam_belajar_per_hari": (0, 16), "jam_sosmed_per_hari": (0, 16),
    "jam_tidur_mlm": (2, 14), "jam_olahraga_minggu": (0, 30),
    "pct_kehadiran": (0, 100), "jml_tugas_smt": (0, 50),
    "jml_praktikum_smt": (0, 30), "kegiatan_organisasi": (0, 15),
    "akses_lms_minggu": (0, 100), "stress_level": (1, 10),
    "ipk_smt_lalu": (0, 4), "ipk": (0, 4), "lama_studi_tahun": (0.5, 14),
}

# Fitur perilaku untuk K-Means (tanpa ipk, lama studi, status)
FITUR_KLASTER = [
    "jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
    "jam_olahraga_minggu", "pct_kehadiran", "jml_tugas_smt",
    "jml_praktikum_smt", "kegiatan_organisasi", "akses_lms_minggu",
    "stress_level",
]
# Fitur untuk prediksi = perilaku + profil akademik awal (tanpa target)
FITUR_PRED = ["semester", "umur"] + FITUR_KLASTER + ["ipk_smt_lalu"]

LAPORAN = {}                                # tempat tiap tahap menitipkan hasil untuk laporan akhir


def simpan(fig, nama):
    """Simpan figure ke folder hasil/ lalu tutup agar memori tidak menumpuk."""
    fig.tight_layout()
    fig.savefig(os.path.join(HASIL, nama), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"   [simpan] {HASIL}/{nama}")


def judul(teks):
    print("\n" + "=" * 78 + f"\n{teks}\n" + "=" * 78)


# ============= TAHAP 1: ADVANCED DATA CLEANING =============
def cleaning(df):
    """Urutan: eksplorasi -> missing -> drop kolom kosong -> duplikat -> label
    -> tipe -> outlier -> imputasi -> validasi."""
    judul("TAHAP 1 - ADVANCED DATA CLEANING")

    # ---- 4.1 Eksplorasi awal ------------------------------------------------
    # Dilihat dulu kondisi mentah agar tahu masalah apa saja yang ada.
    print("\n[4.1] Eksplorasi awal")
    print("Shape   :", df.shape)
    print("Kolom   :", list(df.columns))
    print("\nTipe data:\n", df.dtypes.to_string())
    print("\nContoh 10 baris:\n", df.head(10).to_string())
    LAPORAN["baris_awal"] = len(df)

    num_mentah = [c for c in KOLOM_NUMERIK if pd.api.types.is_numeric_dtype(df[c])]
    n = len(num_mentah)
    kolom_g = 4
    baris_g = int(np.ceil(n / kolom_g))
    fig, axes = plt.subplots(baris_g, kolom_g, figsize=(16, 3.2 * baris_g))
    for ax, c in zip(axes.ravel(), num_mentah):
        ax.hist(df[c].dropna(), bins=40, color="#4C72B0")
        ax.set_title(c, fontsize=9)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("T01 - Histogram kolom numerik (data MASIH KOTOR)", y=1.01)
    simpan(fig, "T01_eksplorasi.png")

    # ---- 4.2 Analisis missing -----------------------------------------------
    print("\n[4.2] Analisis missing value")
    miss = pd.DataFrame({"jumlah_NaN": df.isna().sum(),
                         "persen": (df.isna().mean() * 100).round(2)})
    print(miss.to_string())
    miss.to_csv(os.path.join(HASIL, "T02_missing.csv"))

    fig, ax = plt.subplots(figsize=(10, 5))
    ms = miss.sort_values("persen", ascending=False)
    sns.barplot(x=ms["persen"], y=ms.index, color="#DD8452", ax=ax)
    ax.axvline(90, color="red", ls="--", label="ambang drop 90%")
    ax.set_xlabel("% missing"); ax.set_title("T02 - Persentase missing per kolom")
    ax.legend()
    simpan(fig, "T02_missing.png")

    # Kolom dengan >90% kosong tidak informatif -> dibuang
    kolom_kosong = miss.index[miss["persen"] > 90].tolist()
    print("\nKolom >90% kosong yang di-DROP:", kolom_kosong)
    df = df.drop(columns=kolom_kosong)

    # ---- 4.3 Duplikat (tahap pertama: baris identik) ------------------------
    print("\n[4.3] Duplikat")
    n_sebelum = len(df)
    n_dup = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Baris identik : {n_dup}  | sebelum = {n_sebelum} -> sesudah = {len(df)}")

    # ---- 4.4 Standardisasi label kategorikal --------------------------------
    print("\n[4.4] Standardisasi label kategorikal")
    for c in ["gender", "prodi", "status"]:
        df[c] = df[c].astype(str).str.strip()               # buang spasi liar
    peta_gender = {"pria": "Laki-laki", "laki-laki": "Laki-laki", "laki laki": "Laki-laki",
                   "l": "Laki-laki", "wanita": "Perempuan", "perempuan": "Perempuan",
                   "p": "Perempuan"}
    df["gender"] = df["gender"].str.lower().map(peta_gender)
    peta_prodi = {"teknik info": "Teknik Informatika", "teknik informatika": "Teknik Informatika",
                  "ti": "Teknik Informatika", "si": "Sistem Informasi",
                  "sistem informasi": "Sistem Informasi", "manajemen": "Manajemen",
                  "akuntansi": "Akuntansi", "teknik sipil": "Teknik Sipil",
                  "teknik elektro": "Teknik Elektro"}
    df["prodi"] = df["prodi"].str.lower().map(peta_prodi)
    df["status"] = df["status"].str.title().replace({"Tepat Waktu": "Tepat Waktu"})
    # Label di luar kamus (jika ada) menjadi NaN dan akan diimputasi dengan modus
    print("gender :", df["gender"].value_counts(dropna=False).to_dict())
    print("prodi  :", df["prodi"].value_counts(dropna=False).to_dict())
    print("status :", df["status"].value_counts(dropna=False).to_dict())

    fig, ax = plt.subplots(figsize=(9, 4.5))
    urut = df["prodi"].value_counts().index
    sns.countplot(y="prodi", data=df, order=urut, color="#55A868", ax=ax)
    ax.set_title("T03 - Distribusi program studi (setelah standardisasi)")
    simpan(fig, "T03_prodi.png")

    # ---- 4.5 Koreksi tipe data ----------------------------------------------
    print("\n[4.5] Koreksi tipe data")
    for c in KOLOM_NUMERIK:
        if not pd.api.types.is_numeric_dtype(df[c]):
            sebelum = df[c].isna().sum()
            df[c] = pd.to_numeric(df[c].astype(str).str.strip(), errors="coerce")
            print(f"  {c}: terbaca teks -> numerik, placeholder jadi NaN "
                  f"(+{df[c].isna().sum() - sebelum} NaN)")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # ---- 4.3b Duplikat tahap kedua: ID kembar --------------------------------
    # Setelah label & tipe dirapikan, masih ada id_mahasiswa kembar karena salinan
    # baris itu berbeda hanya pada sel yang kosong/"?". Satu id = satu mahasiswa,
    # jadi simpan salinan yang paling lengkap.
    n_id_dup = df.duplicated(subset="id_mahasiswa").sum()
    df["_n_nan"] = df.isna().sum(axis=1)
    df = (df.sort_values(["id_mahasiswa", "_n_nan"], kind="stable")
            .drop_duplicates(subset="id_mahasiswa", keep="first")
            .drop(columns="_n_nan").sort_index().reset_index(drop=True))
    print(f"\n[4.3b] ID mahasiswa kembar dibuang (simpan baris paling lengkap): "
          f"{n_id_dup} -> total baris sekarang {len(df)}")
    LAPORAN["dup_identik"] = int(n_dup)
    LAPORAN["dup_id"] = int(n_id_dup)

    # ---- 4.6 Outlier ----------------------------------------------------------
    print("\n[4.6] Outlier (IQR + nilai mustahil)")
    kolom_iqr = [c for c in KOLOM_NUMERIK]
    baris = []
    for c in kolom_iqr:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        bawah, atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_iqr = int(((df[c] < bawah) | (df[c] > atas)).sum())
        lo, hi = BATAS_WAJAR[c]
        n_absurd = int(((df[c] < lo) | (df[c] > hi)).sum())
        baris.append({"kolom": c, "Q1": q1, "Q3": q3, "batas_bawah_IQR": round(bawah, 2),
                      "batas_atas_IQR": round(atas, 2), "n_di_luar_IQR": n_iqr,
                      "batas_wajar": f"{lo}..{hi}", "n_absurd": n_absurd})
    tabel_iqr = pd.DataFrame(baris)
    print(tabel_iqr.to_string(index=False))
    tabel_iqr.to_csv(os.path.join(HASIL, "T04_iqr.csv"), index=False)

    # Boxplot SEBELUM penanganan (nilai absurd masih ada)
    n = len(kolom_iqr)
    baris_g = int(np.ceil(n / 4))
    fig, axes = plt.subplots(baris_g, 4, figsize=(16, 3 * baris_g))
    for ax, c in zip(axes.ravel(), kolom_iqr):
        sns.boxplot(x=df[c], ax=ax, color="#8172B3", fliersize=2)
        ax.set_title(c, fontsize=9); ax.set_xlabel("")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("T04 - Boxplot SEBELUM penanganan outlier", y=1.01)
    simpan(fig, "T04_boxplot.png")

    # IQR saja akan ikut membuang nilai ekstrem yang wajar (mis. IPK 4,00), maka
    # yang dikoreksi hanyalah nilai ABSURD (di luar batas wajar) -> NaN, bukan hapus baris.
    total_absurd = 0
    for c in kolom_iqr:
        lo, hi = BATAS_WAJAR[c]
        m = (df[c] < lo) | (df[c] > hi)
        total_absurd += int(m.sum())
        df.loc[m, c] = np.nan
    print(f"\nTotal nilai absurd diubah menjadi NaN: {total_absurd}")
    LAPORAN["absurd"] = total_absurd

    # ---- 4.7 Imputasi ---------------------------------------------------------
    print("\n[4.7] Imputasi")
    # Penanda baris yang target-nya diimputasi. Nilai median pada target hanya
    # tambalan; jangan dipakai sebagai "jawaban benar" saat melatih/menguji model.
    df["ipk_imputasi"] = df["ipk"].isna()
    df["lama_studi_imputasi"] = df["lama_studi_tahun"].isna()
    print("Missing sebelum imputasi:", int(df[KOLOM_NUMERIK + KOLOM_KATEGORIKAL].isna().sum().sum()))
    for c in KOLOM_NUMERIK:
        df[c] = df[c].fillna(df[c].median())            # median: tahan terhadap outlier
    for c in KOLOM_KATEGORIKAL:
        df[c] = df[c].fillna(df[c].mode()[0])           # modus untuk kategorikal
    for c in KOLOM_BULAT:
        df[c] = df[c].round().astype(int)
    sisa = int(df.isna().sum().sum())
    print("Missing tersisa:", sisa)
    LAPORAN["ipk_imputasi"] = int(df["ipk_imputasi"].sum())
    LAPORAN["lama_imputasi"] = int(df["lama_studi_imputasi"].sum())

    # ---- 4.8 Validasi & korelasi ---------------------------------------------
    print("\n[4.8] Validasi akhir")
    print("Shape            :", df.shape)
    print("Total missing    :", int(df.isna().sum().sum()))
    print("Duplikat (baris) :", int(df.duplicated().sum()))
    print("Duplikat (id)    :", int(df.duplicated(subset='id_mahasiswa').sum()))
    assert df.isna().sum().sum() == 0 and df.duplicated().sum() == 0

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(df[KOLOM_NUMERIK].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, annot_kws={"size": 7}, ax=ax)
    ax.set_title("T05 - Korelasi variabel numerik (data bersih)")
    simpan(fig, "T05_korelasi.png")

    df.to_csv(os.path.join(HASIL, "T06_data_bersih.csv"), index=False)
    print(f"   [simpan] {HASIL}/T06_data_bersih.csv")
    LAPORAN["baris_bersih"], LAPORAN["kolom_bersih"] = df.shape
    return df


# ============= TAHAP 2: K-MEANS + ELBOW =============
def titik_siku(ks, wcss):
    """Titik siku = titik kurva WCSS yang paling jauh dari garis lurus antara
    titik pertama dan terakhir (setelah dinormalisasi)."""
    ks = np.asarray(ks, float); w = np.asarray(wcss, float)
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (w - w.min()) / (w.max() - w.min())
    jarak = 1 - (x + y)          # garis dari (0,1) ke (1,0) -> x + y = 1
    return int(ks[np.argmax(jarak)])


def clustering(df):
    judul("TAHAP 2 - K-MEANS CLUSTERING (METODE ELBOW)")
    X = df[FITUR_KLASTER].values
    # Standardisasi wajib: jam_tidur, pct_kehadiran, dll. berbeda skala sehingga
    # tanpa standardisasi jarak Euclidean didominasi kolom bernilai besar.
    Xs = StandardScaler().fit_transform(X)

    ks = list(range(2, 11))
    wcss, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
        wcss.append(km.inertia_)
        # Silhouette dihitung pada sampel 10.000 titik (n=50 ribu terlalu berat, O(n^2))
        sil.append(silhouette_score(Xs, km.labels_, sample_size=10000, random_state=SEED))
        print(f"  k={k:2d}  WCSS={km.inertia_:12.1f}  silhouette={sil[-1]:.4f}")

    k_siku = titik_siku(ks, wcss)
    k_sil = ks[int(np.argmax(sil))]
    # Aturan pemilihan: ambil k pada siku elbow bila silhouette-nya masih >= 90% dari
    # silhouette terbaik; kalau tidak, pakai k dengan silhouette terbaik.
    sil_siku = sil[ks.index(k_siku)]
    k_opt = k_siku if sil_siku >= 0.9 * max(sil) else k_sil
    print(f"\n  k menurut siku elbow     : {k_siku} (silhouette {sil_siku:.4f})")
    print(f"  k silhouette tertinggi   : {k_sil} (silhouette {max(sil):.4f})")
    print(f"  --> k optimal terpilih   : {k_opt}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(ks, wcss, "o-", color="#4C72B0")
    axes[0].axvline(k_siku, color="red", ls="--", label=f"siku k={k_siku}")
    axes[0].set_xlabel("k"); axes[0].set_ylabel("WCSS (inertia)")
    axes[0].set_title("Kurva Elbow"); axes[0].legend()
    axes[1].plot(ks, sil, "s-", color="#55A868")
    axes[1].axvline(k_opt, color="red", ls="--", label=f"k terpilih={k_opt}")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("Silhouette score")
    axes[1].set_title("Silhouette vs k"); axes[1].legend()
    fig.suptitle("T07 - Penentuan jumlah klaster")
    simpan(fig, "T07_elbow.png")

    km = KMeans(n_clusters=k_opt, n_init=10, random_state=SEED).fit(Xs)
    df = df.copy()
    df["klaster"] = km.labels_
    print("\n  Ukuran klaster:", df["klaster"].value_counts().sort_index().to_dict())
    LAPORAN.update(k_opt=k_opt, k_siku=k_siku, k_sil=k_sil, sil_opt=sil[ks.index(k_opt)],
                   ukuran_klaster=df["klaster"].value_counts().sort_index().to_dict())

    # PCA 2D untuk visualisasi
    pca = PCA(n_components=2, random_state=SEED)
    Z = pca.fit_transform(Xs)
    cent = pca.transform(km.cluster_centers_)
    idx = np.random.RandomState(SEED).choice(len(df), size=min(8000, len(df)), replace=False)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sc = ax.scatter(Z[idx, 0], Z[idx, 1], c=df["klaster"].values[idx], cmap="tab10",
                    s=8, alpha=0.6)
    ax.scatter(cent[:, 0], cent[:, 1], c="black", marker="X", s=200, label="centroid")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% varian)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% varian)")
    ax.set_title(f"T08 - Sebaran klaster (PCA 2D, k={k_opt}, sampel 8.000 titik)")
    ax.legend(*sc.legend_elements(), title="Klaster", loc="best")
    simpan(fig, "T08_klaster.png")

    # Profil klaster. Nilai target hasil imputasi TIDAK ikut dirata-ratakan.
    dtmp = df.copy()
    dtmp.loc[dtmp["ipk_imputasi"], "ipk"] = np.nan
    dtmp.loc[dtmp["lama_studi_imputasi"], "lama_studi_tahun"] = np.nan
    kolom_profil = FITUR_KLASTER + ["ipk_smt_lalu", "ipk", "lama_studi_tahun"]
    profil = dtmp.groupby("klaster")[kolom_profil].mean().round(2)
    profil.insert(0, "jumlah_mahasiswa", dtmp["klaster"].value_counts().sort_index())
    print("\n  Profil klaster:\n", profil.to_string())
    profil.to_csv(os.path.join(HASIL, "T09_profil_klaster.csv"))
    LAPORAN["profil_klaster"] = profil

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.boxplot(x="klaster", y="ipk", data=dtmp, ax=axes[0], palette="tab10")
    axes[0].set_title("IPK per klaster")
    sns.boxplot(x="klaster", y="lama_studi_tahun", data=dtmp, ax=axes[1], palette="tab10")
    axes[1].set_title("Lama studi (tahun) per klaster")
    fig.suptitle("T10 - IPK dan lama studi menurut klaster")
    simpan(fig, "T10_klaster_ipk.png")
    return df


# ============= TAHAP 3: APRIORI & FP-GROWTH =============
def diskritisasi(s, prefix):
    """Ubah numerik -> kategori berdasarkan tersil (33%/67%), diberi prefix agar
    item terbaca, mis. 'belajar=Tinggi'."""
    q = s.quantile([1 / 3, 2 / 3]).values
    batas = np.unique(np.round(q, 6))
    tepi = [-np.inf, *batas, np.inf]
    label = {3: ["Rendah", "Sedang", "Tinggi"], 2: ["Rendah", "Tinggi"], 1: ["Semua"]}[len(tepi) - 1]
    return pd.cut(s, bins=tepi, labels=label, right=True).astype(str)


def _rapikan_rules(r):
    """Ubah frozenset menjadi teks dan urutkan berdasarkan lift."""
    r = r.copy()
    r["antecedents"] = r["antecedents"].apply(lambda s: " & ".join(sorted(s)))
    r["consequents"] = r["consequents"].apply(lambda s: " & ".join(sorted(s)))
    kolom = ["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]
    kolom = [c for c in kolom if c in r.columns]
    return r.sort_values(["lift", "confidence"], ascending=False)[kolom].reset_index(drop=True)


def _buat_rules(itemsets, n_trans):
    try:
        r = association_rules(itemsets, num_itemsets=n_trans, metric="lift", min_threshold=1.0)
    except TypeError:                                  # versi mlxtend lama
        r = association_rules(itemsets, metric="lift", min_threshold=1.0)
    return r[r["confidence"] >= 0.55]


def asosiasi(df):
    judul("TAHAP 3 - ASOSIASI: APRIORI & FP-GROWTH")
    MIN_SUP, MIN_CONF = 0.10, 0.55

    # Hanya baris dengan target ASLI (bukan hasil imputasi) yang dipakai sebagai transaksi,
    # supaya item ipk=/lama= tidak diisi "Sedang" secara palsu oleh median.
    d = df[~df["ipk_imputasi"] & ~df["lama_studi_imputasi"]].copy()
    print(f"  Transaksi memakai {len(d)} dari {len(df)} baris (target asli, bukan imputasi)")

    peta = {  # kolom -> prefix item
        "jam_belajar_per_hari": "belajar", "jam_sosmed_per_hari": "sosmed",
        "jam_tidur_mlm": "tidur", "jam_olahraga_minggu": "olahraga",
        "pct_kehadiran": "hadir", "akses_lms_minggu": "lms",
        "stress_level": "stres", "jml_tugas_smt": "tugas",
        "ipk_smt_lalu": "ipk_lalu", "ipk": "ipk", "lama_studi_tahun": "lama_studi",
    }
    disk = pd.DataFrame({k: diskritisasi(d[k], p) for k, p in peta.items()})
    for k, p in peta.items():
        print(f"  {p:11s} batas tersil: {d[k].quantile([1/3, 2/3]).round(2).tolist()}")
    # 'status' sengaja tidak dipakai: ia turunan langsung lama_studi (<=4,2 th = Tepat Waktu)
    # sehingga hanya menghasilkan aturan trivial.

    # Transaksi one-hot Boolean
    trans = pd.get_dummies(disk, prefix=[peta[k] + "=" for k in peta], prefix_sep="", dtype=bool)
    print(f"  Matriks transaksi: {trans.shape[0]} transaksi x {trans.shape[1]} item")

    t0 = time.time()
    its_ap = apriori(trans, min_support=MIN_SUP, use_colnames=True)
    t_ap = time.time() - t0
    rules_ap = _buat_rules(its_ap, len(trans))

    t0 = time.time()
    its_fp = fpgrowth(trans, min_support=MIN_SUP, use_colnames=True)
    t_fp = time.time() - t0
    rules_fp = _buat_rules(its_fp, len(trans))

    print(f"\n  min_support={MIN_SUP}, lift>=1.0, confidence>={MIN_CONF}")
    print(f"  Apriori   : {len(its_ap):5d} itemset | {len(rules_ap):5d} aturan | {t_ap:.2f} dtk")
    print(f"  FP-Growth : {len(its_fp):5d} itemset | {len(rules_fp):5d} aturan | {t_fp:.2f} dtk")

    kunci = lambda r: set(zip(r["antecedents"], r["consequents"]))
    sama_itemset = set(its_ap["itemsets"]) == set(its_fp["itemsets"])
    sama_rule = kunci(rules_ap) == kunci(rules_fp)
    print(f"  Itemset sama? {sama_itemset} | Aturan sama? {sama_rule}")
    LAPORAN.update(n_trans=len(trans), its_ap=len(its_ap), its_fp=len(its_fp),
                   r_ap=len(rules_ap), r_fp=len(rules_fp), sama=(sama_itemset and sama_rule),
                   t_ap=t_ap, t_fp=t_fp, min_sup=MIN_SUP, min_conf=MIN_CONF)

    def unik(r, n):
        """Ambil n aturan teratas dengan gabungan item berbeda (buang pasangan cermin A->B / B->A)."""
        gab = r.apply(lambda x: frozenset((x["antecedents"] + " & " + x["consequents"]).split(" & ")), axis=1)
        return r[~gab.duplicated()].head(n)

    ap = _rapikan_rules(rules_ap)
    fp = _rapikan_rules(rules_fp)
    ap.head(30).to_csv(os.path.join(HASIL, "T11_rules_apriori.csv"), index=False)
    fp.head(30).to_csv(os.path.join(HASIL, "T11_rules_fpgrowth.csv"), index=False)
    print("\n  Top 10 aturan (Apriori, urut lift):")
    print(ap.head(10).round(3).to_string(index=False))
    LAPORAN["top3"] = unik(ap, 3)

    # T12: bar top-15 aturan menurut lift
    top = unik(ap, 15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(top["antecedents"] + "  →  " + top["consequents"], top["lift"], color="#4C72B0")
    ax.axvline(1, color="red", ls="--", lw=1)
    ax.set_xlabel("Lift"); ax.set_title("T12 - 15 aturan teratas berdasarkan lift (Apriori, tanpa pasangan cermin)")
    ax.tick_params(axis="y", labelsize=7)
    simpan(fig, "T12_top_rules.png")

    # T13: support-confidence-lift, Apriori vs FP-Growth
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True)
    vmin = min(ap["lift"].min(), fp["lift"].min()); vmax = max(ap["lift"].max(), fp["lift"].max())
    for ax, r, nm in zip(axes, [ap, fp], ["Apriori", "FP-Growth"]):
        sc = ax.scatter(r["support"], r["confidence"], c=r["lift"], cmap="viridis",
                        s=25, vmin=vmin, vmax=vmax, alpha=0.8)
        ax.set_title(f"{nm} ({len(r)} aturan)")
        ax.set_xlabel("Support"); ax.set_ylabel("Confidence")
    fig.colorbar(sc, ax=axes, label="Lift")
    fig.suptitle("T13 - Support vs Confidence (warna = lift)")
    simpan(fig, "T13_support_conf.png")


# ============= TAHAP 4: PREDIKSI =============
def prediksi(df):
    judul("TAHAP 4 - PREDIKSI IPK & LAMA STUDI (RANDOM FOREST)")
    target = {"ipk": "ipk_imputasi", "lama_studi_tahun": "lama_studi_imputasi"}
    nama = {"ipk": "IPK", "lama_studi_tahun": "Lama studi"}
    model, hasil, imp, pred_uji = {}, {}, {}, {}

    for t, flag in target.items():
        # Hanya baris dengan target asli yang dipakai (nilai median hasil imputasi bukan data nyata)
        d = df[~df[flag]]
        X, y = d[FITUR_PRED], d[t]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=SEED)
        rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=5, n_jobs=-1,
                                   random_state=SEED).fit(Xtr, ytr)
        p = rf.predict(Xte)
        hasil[t] = {"MAE": mean_absolute_error(yte, p),
                    "RMSE": float(np.sqrt(mean_squared_error(yte, p))),
                    "R2": r2_score(yte, p), "n_latih": len(Xtr), "n_uji": len(Xte)}
        model[t] = rf
        imp[t] = pd.Series(rf.feature_importances_, index=FITUR_PRED)
        pred_uji[t] = (yte.values, p)
        h = hasil[t]
        print(f"  {nama[t]:11s} latih={h['n_latih']} uji={h['n_uji']} | "
              f"MAE={h['MAE']:.4f}  RMSE={h['RMSE']:.4f}  R2={h['R2']:.4f}")
    LAPORAN["metrik"] = hasil

    # T14: aktual vs prediksi
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, t in zip(axes, target):
        yt, p = pred_uji[t]
        i = np.random.RandomState(SEED).choice(len(yt), size=min(3000, len(yt)), replace=False)
        ax.scatter(yt[i], p[i], s=8, alpha=0.4, color="#4C72B0")
        lim = [min(yt.min(), p.min()), max(yt.max(), p.max())]
        ax.plot(lim, lim, "r--", label="prediksi sempurna")
        ax.set_xlabel("Aktual"); ax.set_ylabel("Prediksi")
        ax.set_title(f"{nama[t]}  (R²={hasil[t]['R2']:.3f}, MAE={hasil[t]['MAE']:.3f})")
        ax.legend()
    fig.suptitle("T14 - Aktual vs prediksi (data uji, sampel 3.000 titik)")
    simpan(fig, "T14_prediksi.png")

    # T15 & T16: feature importance
    tabel = pd.DataFrame({"fitur": FITUR_PRED,
                          "importance_ipk": imp["ipk"].values,
                          "importance_lama_studi": imp["lama_studi_tahun"].values})
    tabel = tabel.sort_values("importance_ipk", ascending=False)
    tabel.to_csv(os.path.join(HASIL, "T16_importance.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, t in zip(axes, target):
        s = imp[t].sort_values()
        ax.barh(s.index, s.values, color="#55A868")
        ax.set_title(f"Target: {nama[t]}"); ax.set_xlabel("Importance")
    fig.suptitle("T15 - Feature importance Random Forest")
    simpan(fig, "T15_feature_importance.png")
    print("\n  Feature importance:\n", tabel.round(4).to_string(index=False))
    LAPORAN["importance"] = {t: imp[t].sort_values(ascending=False) for t in target}
    return model


# ============= BONUS: SKENARIO PROFIL =============
def skenario(df, model):
    judul("BONUS - PREDIKSI SKENARIO PROFIL MAHASISWA")
    median = df[FITUR_PRED].median()
    profil = {
        "Disiplin": {"jam_belajar_per_hari": 8, "jam_sosmed_per_hari": 1, "jam_tidur_mlm": 7,
                     "pct_kehadiran": 98, "stress_level": 4},
        "Candu sosmed": {"jam_belajar_per_hari": 2, "jam_sosmed_per_hari": 9, "jam_tidur_mlm": 5,
                         "pct_kehadiran": 62, "stress_level": 8},
        "Umum/rata-rata": {},
    }
    baris = []
    for nm, ubah in profil.items():
        x = median.copy()
        for k, v in ubah.items():
            x[k] = v
        x = pd.DataFrame([x], columns=FITUR_PRED)
        baris.append({"profil": nm,
                      "pred_ipk": round(float(model["ipk"].predict(x)[0]), 2),
                      "pred_lama_studi_tahun": round(float(model["lama_studi_tahun"].predict(x)[0]), 2)})
    hasil = pd.DataFrame(baris)
    print(hasil.to_string(index=False))
    hasil.to_csv(os.path.join(HASIL, "T17_skenario.csv"), index=False)
    LAPORAN["skenario"] = hasil


# ============= PRAKTIKUM TAMBAHAN: FORECASTING DATA BARU =============
# File forecasting memiliki kolom BERBEDA dari data latih. Hanya variabel yang maknanya
# sepadan yang dipakai sebagai jembatan (kolom forecasting -> kolom data latih).
PETA_FORECAST = {
    "semester": "semester",
    "jam_sosmed_per_hari": "jam_sosmed_per_hari",
    "jam_tidur_per_malam": "jam_tidur_mlm",
    "tingkat_kehadiran_persen": "pct_kehadiran",
    # studi_jam_per_minggu (jam/minggu) dibagi 7 -> jam_belajar_per_hari (jam/hari)
}
FITUR_FORECAST = ["semester", "jam_belajar_per_hari", "jam_sosmed_per_hari",
                  "jam_tidur_mlm", "pct_kehadiran"]


def cari_file(*nama):
    """Cari file di folder kerja lalu di folder skrip (nama ditulis 'forcasting' atau 'forecasting')."""
    for n in nama:
        for lok in (n, os.path.join(os.path.dirname(os.path.abspath(__file__)), n)):
            if os.path.exists(lok):
                return lok
    raise FileNotFoundError(f"File tidak ditemukan: {nama}")


def forecasting(df, lokasi_csv):
    """Latih 3 model (IPK, lama studi semester, lulus tepat waktu) pada data bersih memakai
    fitur yang tersedia di file forecasting, lalu prediksi tiap mahasiswa di file tersebut."""
    judul("PRAKTIKUM TAMBAHAN - FORECASTING IPK, LAMA STUDI & LULUS TEPAT WAKTU")

    # ---- 1. Baca & rapikan data baru ----------------------------------------
    f = pd.read_csv(lokasi_csv)
    print(f"File forecasting: {lokasi_csv} -> {f.shape[0]} mahasiswa, {f.shape[1]} kolom")
    fx = pd.DataFrame({"nim": f["nim"]})
    for k_baru, k_latih in PETA_FORECAST.items():
        fx[k_latih] = pd.to_numeric(f[k_baru], errors="coerce")
    fx["jam_belajar_per_hari"] = pd.to_numeric(f["studi_jam_per_minggu"], errors="coerce") / 7
    # Nilai kosong diisi median data latih; nilai absurd dibatasi pada batas wajar
    for c in FITUR_FORECAST:
        lo, hi = BATAS_WAJAR[c]
        fx[c] = fx[c].clip(lo, hi).fillna(df[c].median())
    fx = fx[["nim"] + FITUR_FORECAST]

    # ---- 2. Data latih: hanya baris dengan target asli (bukan imputasi) -------
    d = df[~df["ipk_imputasi"] & ~df["lama_studi_imputasi"]].copy()
    d["lama_studi_semester"] = d["lama_studi_tahun"] * 2
    d["lulus_tepat_waktu"] = (d["status"] == "Tepat Waktu").astype(int)
    X = d[FITUR_FORECAST]
    Xtr, Xte, idx_tr, idx_te = train_test_split(X, d.index, test_size=0.30, random_state=SEED)

    reg = dict(n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=SEED)
    model, metrik = {}, {}
    for t in ["ipk", "lama_studi_semester"]:
        rf = RandomForestRegressor(**reg).fit(Xtr, d.loc[idx_tr, t])
        p = rf.predict(Xte); y = d.loc[idx_te, t]
        metrik[t] = {"MAE": mean_absolute_error(y, p),
                     "RMSE": float(np.sqrt(mean_squared_error(y, p))), "R2": r2_score(y, p)}
        model[t] = rf
        print(f"  {t:20s} MAE={metrik[t]['MAE']:.3f} RMSE={metrik[t]['RMSE']:.3f} R2={metrik[t]['R2']:.3f}")
    clf = RandomForestClassifier(**reg).fit(Xtr, d.loc[idx_tr, "lulus_tepat_waktu"])
    yc = d.loc[idx_te, "lulus_tepat_waktu"]; pc = clf.predict(Xte)
    metrik["lulus_tepat_waktu"] = {"Akurasi": accuracy_score(yc, pc), "F1": f1_score(yc, pc)}
    print(f"  {'lulus_tepat_waktu':20s} Akurasi={metrik['lulus_tepat_waktu']['Akurasi']:.3f} "
          f"F1={metrik['lulus_tepat_waktu']['F1']:.3f}")

    # ---- 3. Forecasting ----------------------------------------------------------
    Xn = fx[FITUR_FORECAST]
    hasil = pd.DataFrame({"nim": fx["nim"]})
    hasil["prodi"] = f["prodi"].values
    hasil["semester"] = fx["semester"].astype(int)
    hasil["ipk"] = model["ipk"].predict(Xn).round(2)
    hasil["lama_studi_semester"] = np.round(model["lama_studi_semester"].predict(Xn)).astype(int)
    prob = clf.predict_proba(Xn)[:, list(clf.classes_).index(1)]
    hasil["peluang_tepat_waktu"] = prob.round(3)
    hasil["lulus_tepat_waktu"] = np.where(prob >= 0.5, "Ya", "Tidak")
    print("\n  HASIL FORECASTING:\n", hasil.to_string(index=False))
    hasil.to_csv(os.path.join(HASIL, "T18_forecasting.csv"), index=False)
    print(f"   [simpan] {HASIL}/T18_forecasting.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    lab = hasil["nim"].astype(str).str[-3:]
    axes[0].bar(lab, hasil["ipk"], color="#4C72B0"); axes[0].set_ylim(0, 4)
    axes[0].set_title("Forecast IPK"); axes[0].set_xlabel("3 digit akhir NIM")
    axes[1].bar(lab, hasil["peluang_tepat_waktu"],
                color=np.where(prob >= 0.5, "#55A868", "#C44E52"))
    axes[1].axhline(0.5, color="black", ls="--"); axes[1].set_ylim(0, 1)
    axes[1].set_title("Peluang lulus tepat waktu"); axes[1].set_xlabel("3 digit akhir NIM")
    fig.suptitle("T19 - Hasil forecasting mahasiswa")
    simpan(fig, "T19_forecasting.png")
    LAPORAN["forecast"] = hasil
    LAPORAN["forecast_metrik"] = metrik
    return hasil


# ============= TAHAP 5: LAPORAN =============
def tulis_laporan(df):
    judul("TAHAP 5 - LAPORAN KESIMPULAN")
    L = LAPORAN
    m = L["metrik"]
    imp_ipk, imp_lama = L["importance"]["ipk"], L["importance"]["lama_studi_tahun"]

    # Arah pengaruh fitur (korelasi Spearman pada data target asli)
    d_ipk = df[~df["ipk_imputasi"]]
    d_lama = df[~df["lama_studi_imputasi"]]
    kor_ipk = d_ipk[FITUR_PRED].corrwith(d_ipk["ipk"], method="spearman")
    kor_lama = d_lama[FITUR_PRED].corrwith(d_lama["lama_studi_tahun"], method="spearman")

    def arah(k, bagus_naik):
        return "naik" if k > 0 else "turun"

    s = []
    s.append("LAPORAN KESIMPULAN - PRAKTIKUM 8 DATA MINING KOMPREHENSIF")
    s.append("=" * 64)
    s.append("\n1. DATA BERSIH")
    s.append(f"   Jumlah baris : {L['baris_bersih']:,} (awal {L['baris_awal']:,})")
    s.append(f"   Jumlah kolom : {L['kolom_bersih']} (termasuk 2 kolom penanda imputasi)")
    s.append(f"   Duplikat dibuang: {L['dup_identik']} baris identik + {L['dup_id']} id kembar; "
             f"nilai absurd -> NaN: {L['absurd']}")
    s.append(f"   Target diimputasi (median): ipk {L['ipk_imputasi']}, lama studi {L['lama_imputasi']}; "
             f"baris ini tidak dipakai untuk melatih/menguji model & transaksi asosiasi.")

    s.append("\n2. K-MEANS")
    s.append(f"   Jumlah klaster terpilih: k = {L['k_opt']} (siku elbow k = {L['k_siku']}, "
             f"silhouette tertinggi k = {L['k_sil']}; silhouette k terpilih = {L['sil_opt']:.3f}).")
    pk = L["profil_klaster"]
    for kl, r in pk.iterrows():
        s.append(f"   Klaster {kl}: n={int(r['jumlah_mahasiswa'])}, belajar {r['jam_belajar_per_hari']} jam, "
                 f"sosmed {r['jam_sosmed_per_hari']} jam, stres {r['stress_level']}, "
                 f"IPK {r['ipk']}, lama studi {r['lama_studi_tahun']} th")
    kb = pk["ipk"].idxmax(); kj = pk["ipk"].idxmin()
    s.append(f"   Klaster IPK tertinggi: {kb} ({pk.loc[kb,'ipk']}); terendah: {kj} ({pk.loc[kj,'ipk']}).")
    if L["sil_opt"] < 0.25:
        s.append("   Catatan: silhouette rendah -> klaster saling tumpang tindih (data berperilaku "
                 "kontinu), jadi klaster lebih tepat dibaca sebagai kecenderungan, bukan kelompok tegas.")

    s.append("\n3. APRIORI vs FP-GROWTH (min_support = %.2f, lift >= 1, confidence >= %.2f)"
             % (L["min_sup"], L["min_conf"]))
    s.append(f"   Transaksi: {L['n_trans']:,}")
    s.append(f"   Apriori  : {L['its_ap']} itemset, {L['r_ap']} aturan ({L['t_ap']:.2f} dtk)")
    s.append(f"   FP-Growth: {L['its_fp']} itemset, {L['r_fp']} aturan ({L['t_fp']:.2f} dtk)")
    s.append("   Hasil kedua metode " + ("SAMA (itemset dan aturan identik); perbedaan hanya pada waktu hitung."
                                          if L["sama"] else "BERBEDA."))

    s.append("\n4. TIGA ATURAN ASOSIASI TERKUAT (urut lift)")
    for i, r in L["top3"].reset_index(drop=True).iterrows():
        s.append(f"   {i+1}. {r['antecedents']}  ->  {r['consequents']}  "
                 f"(lift={r['lift']:.2f}, confidence={r['confidence']:.2f}, support={r['support']:.3f})")

    s.append("\n5. AKURASI MODEL PREDIKSI (Random Forest, 150 pohon, split 70/30)")
    for t, nm in [("ipk", "IPK"), ("lama_studi_tahun", "Lama studi")]:
        h = m[t]
        s.append(f"   {nm:11s}: MAE = {h['MAE']:.3f} | RMSE = {h['RMSE']:.3f} | R2 = {h['R2']:.3f} "
                 f"(latih {h['n_latih']}, uji {h['n_uji']})")

    s.append("\n6. FITUR PALING BERPENGARUH")
    for t, nm, imp, kor in [("ipk", "IPK", imp_ipk, kor_ipk),
                            ("lama_studi_tahun", "Lama studi", imp_lama, kor_lama)]:
        s.append(f"   {nm}:")
        for f in imp.index[:3]:
            s.append(f"     - {f}: importance {imp[f]:.3f}, korelasi Spearman {kor[f]:+.2f} "
                     f"(semakin besar nilainya, {nm.lower()} cenderung {arah(kor[f], True)})")

    s.append("\n7. KESIMPULAN PERILAKU")
    pos = kor_ipk.drop(["ipk_smt_lalu", "semester", "umur"], errors="ignore")
    naik = pos[pos > 0.1].sort_values(ascending=False).index.tolist()
    turun = pos[pos < -0.1].sort_values().index.tolist()
    s.append("   Perilaku yang mendukung IPK tinggi : " + (", ".join(naik) if naik else "-"))
    s.append("   Perilaku yang menekan IPK          : " + (", ".join(turun) if turun else "-"))
    lama_neg = kor_lama.drop(["ipk_smt_lalu", "semester", "umur"], errors="ignore")
    cepat = lama_neg[lama_neg < -0.1].sort_values().index.tolist()
    lambat = lama_neg[lama_neg > 0.1].sort_values(ascending=False).index.tolist()
    s.append("   Perilaku yang mendukung lulus cepat : " + (", ".join(cepat) if cepat else "-"))
    s.append("   Perilaku yang memperlambat lulus    : " + (", ".join(lambat) if lambat else "-"))
    s.append("   Rekomendasi: tingkatkan jam belajar yang konsisten, kelola stres (layanan konseling), "
             "batasi media sosial berlebih, dan pantau mahasiswa dengan IPK semester lalu rendah sejak dini.")
    s.append("   Catatan: data adalah simulasi; hubungan yang ditemukan bersifat asosiasi, bukan sebab-akibat.")

    if "skenario" in L:
        s.append("\n8. (BONUS) PREDIKSI SKENARIO")
        for _, r in L["skenario"].iterrows():
            s.append(f"   {r['profil']:15s}: IPK {r['pred_ipk']}, lama studi {r['pred_lama_studi_tahun']} th")

    if "forecast" in L:
        km_ = L["forecast_metrik"]
        s.append("\n9. FORECASTING DATA BARU (forecasting_mahasiswa.csv)")
        s.append("   Model dilatih ulang dengan 5 fitur yang sepadan di kedua file: semester, jam belajar/hari "
                 "(= jam/minggu dibagi 7), jam sosmed, jam tidur, kehadiran.")
        s.append(f"   Akurasi uji: IPK R2={km_['ipk']['R2']:.2f} (MAE {km_['ipk']['MAE']:.2f}); "
                 f"lama studi R2={km_['lama_studi_semester']['R2']:.2f} (MAE {km_['lama_studi_semester']['MAE']:.2f} smt); "
                 f"lulus tepat waktu akurasi={km_['lulus_tepat_waktu']['Akurasi']:.2f}")
        for _, r in L["forecast"].iterrows():
            s.append(f"   NIM {r['nim']}: IPK {r['ipk']}, lama studi {r['lama_studi_semester']} semester, "
                     f"lulus tepat waktu: {r['lulus_tepat_waktu']} (peluang {r['peluang_tepat_waktu']})")
        s.append("   Catatan: fitur seperti ipk_smt_lalu, stres, dan nilai UTS/UAS tidak ada di salah satu file, "
                 "sehingga akurasi forecasting lebih rendah daripada model Tahap 4. Jam belajar di file forecasting "
                 "(rata-rata sekitar 1,1 jam/hari) jauh lebih rendah daripada data latih (rata-rata 4,5 jam/hari), "
                 "sehingga hasil cenderung pesimis; baca sebagai perkiraan relatif, bukan nilai pasti.")

    teks = "\n".join(s) + "\n"
    with open("laporan_kesimpulan.txt", "w", encoding="utf-8") as f:
        f.write(teks)
    print(teks)
    print("   [simpan] laporan_kesimpulan.txt")


# ============= MAIN =============
if __name__ == "__main__":
    lokasi = "perilaku_mahasiswa.csv"
    if not os.path.exists(lokasi):               # cari juga di folder skrip
        lokasi = os.path.join(os.path.dirname(os.path.abspath(__file__)), "perilaku_mahasiswa.csv")
    df = pd.read_csv(lokasi)
    df = cleaning(df)
    df = clustering(df)
    asosiasi(df)
    model = prediksi(df)
    skenario(df, model)
    forecasting(df, cari_file("forecasting_mahasiswa.csv", "forcasting_mahasiswa.csv"))
    tulis_laporan(df)
    print("\nSELESAI - seluruh keluaran ada di folder 'hasil/' dan 'laporan_kesimpulan.txt'.")