"""Prototipe Streamlit: Klasifikasi Aktivitas Manusia dari Sensor Smartphone (UCI HAR).

Jalankan:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model" / "rf_har.joblib"
META_PATH = BASE / "model" / "metadata.json"
SAMPLES = {
    "Berjalan (WALKING)": BASE / "samples" / "contoh_berjalan.csv",
    "Duduk (SITTING)": BASE / "samples" / "contoh_duduk.csv",
    "Berbaring (LAYING)": BASE / "samples" / "contoh_berbaring.csv",
    "Campuran 6 aktivitas (berlabel)": BASE / "samples" / "contoh_campuran_berlabel.csv",
}
LABEL_COLS = ("label", "activity", "aktivitas")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH), json.loads(META_PATH.read_text())


def prepare_features(df: pd.DataFrame, features: list[str]):
    """Validasi dan susun ulang kolom input. Mengembalikan (X, label_asli | None, pesan_error | None)."""
    df = df.copy()
    label = None
    for c in df.columns:
        if str(c).strip().lower() in LABEL_COLS:
            label = df.pop(c).astype(str).str.strip().str.upper()
            break
    n = len(features)
    if set(features).issubset(df.columns):
        X = df[features]
    elif df.shape[1] == n:
        X = df.copy()
        X.columns = features  # CSV tanpa nama kolom: asumsikan urutan sesuai features.txt
    else:
        return None, None, (
            f"Jumlah kolom fitur tidak sesuai: ditemukan {df.shape[1]}, dibutuhkan {n} "
            "(561 fitur UCI HAR, urutan sesuai features.txt)."
        )
    X = X.apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        bad = int(X.isna().any(axis=1).sum())
        return None, None, f"Terdapat {bad} baris dengan nilai kosong atau bukan angka."
    out_of_range = int(((X < -1.05) | (X > 1.05)).any(axis=1).sum())
    if out_of_range:
        st.warning(
            f"{out_of_range} baris memiliki nilai di luar rentang [-1, 1]. Fitur UCI HAR sudah "
            "dinormalisasi ke rentang tersebut, jadi hasil prediksi baris ini perlu dicermati."
        )
    return X, label, None


def read_csv(src) -> pd.DataFrame:
    """Baca CSV dengan atau tanpa baris header (header dikenali jika baris pertama bukan angka)."""
    df = pd.read_csv(src, header=None)
    first = pd.to_numeric(df.iloc[0], errors="coerce")
    if first.isna().any():  # baris pertama berisi teks -> itu header
        df.columns = df.iloc[0].astype(str).str.strip()
        df = df.iloc[1:].reset_index(drop=True)
    return df


def main():
    st.set_page_config(page_title="Klasifikasi Aktivitas Manusia", page_icon="🏃", layout="wide")
    model, meta = load_model()
    features, id_map = meta["features"], meta["label_id"]

    st.title("🏃 Klasifikasi Aktivitas Manusia dari Sensor Smartphone")
    st.caption(
        "Prototipe TAS BD002 Artificial Intelligence. Model Random Forest dilatih pada dataset UCI HAR "
        "(561 fitur dari akselerometer dan giroskop, 6 kelas aktivitas)."
    )

    with st.sidebar:
        st.header("Info model")
        st.metric("Akurasi data uji", f"{meta['test_accuracy']:.2%}")
        st.metric("F1-score makro", f"{meta['test_f1_macro']:.2%}")
        st.write(f"Pohon: {meta['n_estimators']} · random_state: {meta['random_state']}")
        st.write(f"Data latih: {meta['n_train']:,} · Data uji: {meta['n_test']:,}")
        st.write("Kelas: " + ", ".join(f"{id_map[c]}" for c in meta["classes"]))

    tab1, tab2 = st.tabs(["📋 Input contoh", "📤 Unggah CSV"])
    df = None
    with tab1:
        choice = st.selectbox("Pilih skenario contoh (diambil dari data uji UCI HAR):", list(SAMPLES))
        df = read_csv(SAMPLES[choice])
        st.write(f"{len(df)} baris × {df.shape[1]} kolom")
        with st.expander("Lihat data contoh"):
            st.dataframe(df.head(10))
        st.download_button("Unduh CSV contoh ini", SAMPLES[choice].read_bytes(),
                           file_name=SAMPLES[choice].name, mime="text/csv")
        run_sample = st.button("Prediksi data contoh", type="primary")
    with tab2:
        st.markdown(
            "Unggah CSV berisi **561 kolom fitur** UCI HAR (dengan header sesuai `features.txt` "
            "atau tanpa header dengan urutan yang sama). Kolom `label` opsional untuk membandingkan "
            "prediksi dengan aktivitas sebenarnya."
        )
        up = st.file_uploader("File CSV", type="csv")
        run_upload = st.button("Prediksi file unggahan", type="primary", disabled=up is None)

    if run_upload and up is not None:
        df = read_csv(up)
    elif not run_sample:
        return

    X, label, err = prepare_features(df, features)
    if err:
        st.error(err)
        return

    proba = model.predict_proba(X)
    pred = model.classes_[proba.argmax(axis=1)]
    res = pd.DataFrame({
        "Baris": np.arange(1, len(X) + 1),
        "Prediksi": [id_map[p] for p in pred],
        "Keyakinan": proba.max(axis=1),
    })
    if label is not None:
        res["Aktivitas sebenarnya"] = [id_map.get(l, l) for l in label]
        res["Benar?"] = np.where(pred == label.values, "✅", "❌")

    st.subheader("Hasil prediksi")
    c1, c2, c3 = st.columns(3)
    top = res["Prediksi"].mode()[0]
    c1.metric("Prediksi terbanyak", top)
    c2.metric("Rata-rata keyakinan", f"{res['Keyakinan'].mean():.1%}")
    if label is not None:
        c3.metric("Akurasi pada data ini", f"{(pred == label.values).mean():.1%}")
    else:
        c3.metric("Jumlah baris", len(res))

    st.dataframe(res.style.format({"Keyakinan": "{:.1%}"}), width="stretch", hide_index=True)

    st.markdown("**Rata-rata probabilitas tiap kelas**")
    prob_df = pd.DataFrame(proba, columns=[id_map[c] for c in model.classes_]).mean().sort_values()
    st.bar_chart(prob_df, horizontal=True)

    if label is not None:
        st.markdown("**Confusion matrix (baris = sebenarnya, kolom = prediksi)**")
        order = [id_map[c] for c in model.classes_]
        cm = pd.crosstab(res["Aktivitas sebenarnya"], res["Prediksi"]).reindex(index=order, columns=order, fill_value=0)
        st.dataframe(cm, width="stretch")

    st.download_button("Unduh hasil prediksi (CSV)", res.to_csv(index=False).encode(),
                       file_name="hasil_prediksi.csv", mime="text/csv")


if __name__ == "__main__":
    main()
