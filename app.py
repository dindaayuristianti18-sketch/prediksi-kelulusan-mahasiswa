# =========================================
# IMPORT LIBRARY
# =========================================
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =========================================
# KONFIGURASI HALAMAN
# =========================================
st.set_page_config(
    page_title="Sistem Prediksi Kelulusan Mahasiswa",
    page_icon="🎓",
    layout="wide"
)

# =========================================
# CUSTOM CSS
# =========================================
st.markdown("""
<style>

/* BACKGROUND UTAMA */
.stApp {
    background-color: #ffffff;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #0b2c6b,
        #123d91
    );
    color: white;
}

/* TEXT SIDEBAR */
section[data-testid="stSidebar"] * {
    color: white !important;
}

/* JUDUL */
.main-title {
    font-size: 45px;
    font-weight: bold;
    color: #0b2c6b;
}

/* SUBTITLE */
.subtitle {
    font-size: 18px;
    color: #555;
}

/* CARD */
.card {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
    border-left: 7px solid #0b2c6b;
}

/* BUTTON */
.stButton > button {
    background-color: #0b2c6b;
    color: white;
    border-radius: 10px;
    border: none;
    height: 3em;
    width: 100%;
    font-size: 16px;
    font-weight: bold;
}

/* METRIC */
[data-testid="metric-container"] {
    background-color: white;
    border: 1px solid #ddd;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 2px 10px rgba(0,0,0,0.08);
}

/* DATAFRAME */
[data-testid="stDataFrame"] {
    border-radius: 10px;
}

/* RADIO BUTTON */
.stRadio > div {
    gap: 10px;
}

</style>
""", unsafe_allow_html=True)

# =========================================
# SIDEBAR MENU
# =========================================
st.sidebar.markdown("""
# 🎓 MENU SISTEM
""")

menu = st.sidebar.radio(
    "Pilih Menu",
    [
        "Dashboard",
        "Upload Dataset",
        "Data Understanding",
        "Visualisasi Data",
        "Modeling",
        "Evaluation",
        "Prediksi"
    ]
)

# =========================================
# DASHBOARD
# =========================================
if menu == "Dashboard":

    st.markdown("""
    <div class="main-title">
    🎓 Sistem Prediksi Kelulusan Mahasiswa
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="subtitle">
    Sistem ini menggunakan algoritma Random Forest untuk
    memprediksi kelulusan mahasiswa.
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    # CARD METRIC
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🤖 Algoritma",
            "Random Forest"
        )

    with col2:
        st.metric(
            "📚 Metode",
            "CRISP-DM"
        )

    with col3:
        st.metric(
            "✅ Status",
            "Aktif"
        )

    st.write("")
    st.write("")

    # CONTENT
    col1, col2 = st.columns([1,2])

    with col1:
        st.image(
            "https://cdn-icons-png.flaticon.com/512/3135/3135755.png",
            width=300
        )

    with col2:

        st.markdown("""
        <div class="card">

        <h2 style='color:#0b2c6b;'>
        📌 Tentang Sistem
        </h2>

        <p style='font-size:18px; color:#444;'>
        Sistem ini dibuat untuk membantu perguruan tinggi
        dalam memprediksi kemungkinan kelulusan mahasiswa
        berdasarkan data akademik.
        </p>

        <hr>

        <h3 style='color:#0b2c6b;'>
        🔥 Tahapan CRISP-DM
        </h3>

        <ol style='font-size:17px; color:#333;'>
            <li>Business Understanding</li>
            <li>Data Understanding</li>
            <li>Data Preparation</li>
            <li>Modeling</li>
            <li>Evaluation</li>
            <li>Deployment</li>
        </ol>

        </div>
        """, unsafe_allow_html=True)

# =========================================
# UPLOAD DATASET
# =========================================
elif menu == "Upload Dataset":

    st.title("📂 Upload Dataset")

    uploaded_file = st.file_uploader(
        "Upload File CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.session_state["df"] = df

        st.success("✅ Dataset berhasil diupload!")

        st.write("Jumlah Data:", df.shape)

        st.dataframe(df.head())

# =========================================
# DATA UNDERSTANDING
# =========================================
elif menu == "Data Understanding":

    st.title("📊 Data Understanding")

    if "df" not in st.session_state:
        st.warning("⚠️ Upload dataset terlebih dahulu!")
        st.stop()

    df = st.session_state["df"]

    st.subheader("Preview Dataset")
    st.dataframe(df.head())

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📌 Tipe Data")
        st.dataframe(df.dtypes)

    with col2:
        st.subheader("📌 Missing Values")
        st.dataframe(df.isnull().sum())

    st.divider()

    st.subheader("📈 Statistik Deskriptif")
    st.dataframe(df.describe())

# =========================================
# VISUALISASI DATA
# =========================================
elif menu == "Visualisasi Data":

    st.title("📈 Visualisasi Data")

    if "df" not in st.session_state:
        st.warning("⚠️ Upload dataset terlebih dahulu!")
        st.stop()

    df = st.session_state["df"]

    target = st.selectbox(
        "Pilih Kolom Target",
        df.columns
    )

    st.subheader("Distribusi Target")

    fig, ax = plt.subplots()

    sns.countplot(
        x=df[target],
        palette="Blues",
        ax=ax
    )

    st.pyplot(fig)

    st.divider()

    st.subheader("🔥 Heatmap Korelasi")

    df_temp = df.copy()

    le = LabelEncoder()

    for col in df_temp.select_dtypes(include='object').columns:
        df_temp[col] = le.fit_transform(df_temp[col])

    fig2, ax2 = plt.subplots(figsize=(12,6))

    sns.heatmap(
        df_temp.corr(),
        annot=True,
        cmap="Blues",
        ax=ax2
    )

    st.pyplot(fig2)

# =========================================
# MODELING
# =========================================
elif menu == "Modeling":

    st.title("🤖 Modeling")

    if "df" not in st.session_state:
        st.warning("⚠️ Upload dataset terlebih dahulu!")
        st.stop()

    df = st.session_state["df"]

    target = st.selectbox(
        "Pilih Kolom Target",
        df.columns
    )

    # HAPUS NULL
    df = df.dropna()

    # ENCODING
    le = LabelEncoder()

    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col])

    # SPLIT FITUR & TARGET
    X = df.drop(target, axis=1)
    y = df[target]

    # SPLIT DATA
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # MODEL RANDOM FOREST
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    # SAVE MODEL
    joblib.dump(
        model,
        "saved_model.pkl"
    )

    # PREDIKSI
    y_pred = model.predict(X_test)

    # ACCURACY
    acc = accuracy_score(y_test, y_pred)

    # SESSION
    st.session_state["model"] = model
    st.session_state["X"] = X
    st.session_state["accuracy"] = acc
    st.session_state["y_test"] = y_test
    st.session_state["y_pred"] = y_pred

    st.success("✅ Model berhasil ditraining!")

    st.metric(
        "Accuracy",
        f"{acc*100:.2f}%"
    )

# =========================================
# EVALUATION
# =========================================
elif menu == "Evaluation":

    st.title("📈 Evaluation")

    if "model" not in st.session_state:
        st.warning("⚠️ Jalankan modeling terlebih dahulu!")
        st.stop()

    model = st.session_state["model"]
    X = st.session_state["X"]
    y_test = st.session_state["y_test"]
    y_pred = st.session_state["y_pred"]

    # ACCURACY
    acc = st.session_state["accuracy"]

    st.metric(
        "Accuracy Model",
        f"{acc*100:.2f}%"
    )

    st.divider()

    # CONFUSION MATRIX
    st.subheader("🔥 Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        ax=ax
    )

    st.pyplot(fig)

    st.divider()

    # REPORT
    st.subheader("📄 Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(report_df)

    st.divider()

    # FEATURE IMPORTANCE
    st.subheader("🚀 Feature Importance")

    importance = model.feature_importances_

    feature_df = pd.DataFrame({
        'Fitur': X.columns,
        'Importance': importance
    })

    feature_df = feature_df.sort_values(
        by='Importance',
        ascending=False
    )

    st.dataframe(feature_df)

# =========================================
# PREDIKSI
# =========================================
elif menu == "Prediksi":

    st.title("🎯 Prediksi Kelulusan Mahasiswa")

    if "model" not in st.session_state:
        st.warning("⚠️ Jalankan modeling terlebih dahulu!")
        st.stop()

    model = st.session_state["model"]
    X = st.session_state["X"]

    st.write("Masukkan data mahasiswa:")

    input_data = {}

    col1, col2 = st.columns(2)

    for i, col in enumerate(X.columns):

        if i % 2 == 0:
            input_data[col] = col1.number_input(
                col,
                value=0.0
            )
        else:
            input_data[col] = col2.number_input(
                col,
                value=0.0
            )

    st.write("")

    if st.button("🔮 Prediksi Kelulusan"):

        data_baru = np.array([
            list(input_data.values())
        ])

        hasil = model.predict(data_baru)[0]

        st.write("")

        if hasil == 1:
            st.success(
                "🎉 Mahasiswa diprediksi LULUS TEPAT WAKTU"
            )
        else:
            st.error(
                "⚠️ Mahasiswa diprediksi TERLAMBAT"
            )