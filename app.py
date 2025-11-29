# app.py - Streamlit app (simple, robust, dark/light safe)
import streamlit as st
import pandas as pd
import joblib
import os

MODEL_FILE = "model_car_price.pkl"
CSV_FILE = "CarPrice_Assignment.csv"  # optional, used to populate dropdowns
USD_TO_IDR = 16000

st.set_page_config(page_title="Prediksi Harga Mobil", layout="wide")

# debug: list files in cwd (only shows in logs)
# st.write(os.listdir('.'))

# Load model (with clear error message + listing)
if not os.path.exists(MODEL_FILE):
    st.error(f"Model '{MODEL_FILE}' tidak ditemukan di root repository. Pastikan file {MODEL_FILE} berada di folder yang sama dengan app.py.")
    st.stop()

try:
    model = joblib.load(MODEL_FILE)
except Exception as e:
    st.error(f"Gagal memuat model '{MODEL_FILE}': {e}")
    st.stop()

# Attempt to load CSV for brand/model dropdowns (optional)
brands = []
models = []
if os.path.exists(CSV_FILE):
    try:
        df_all = pd.read_csv(CSV_FILE)
        df_all["CarName"] = df_all["CarName"].astype(str)
        df_all["CarBrand"] = df_all["CarName"].apply(lambda s: s.split()[0].title() if isinstance(s, str) and s.strip() else "Unknown")
        df_all["CarModel"] = df_all["CarName"].apply(lambda s: " ".join(s.split()[1:]).title() if isinstance(s, str) and len(s.split())>1 else "Unknown")
        brands = sorted(df_all["CarBrand"].unique().tolist())
        models = sorted(df_all["CarModel"].unique().tolist())
    except Exception:
        brands = []
        models = []

# Fallback defaults
if not brands:
    brands = ["Toyota", "Honda", "Bmw", "Audi", "Mercedes", "Nissan", "Hyundai"]
if not models:
    models = ["Standard", "Unknown"]

# Minimal safe styling (works both in dark and light)
st.markdown("""
<style>
.page-title {font-size:28px; font-weight:600; text-align:center; margin-bottom:6px;}
.page-sub {text-align:center; color:var(--slate); margin-bottom:12px;}
.result-box {padding:14px; border-radius:8px; text-align:center; font-weight:700; font-size:22px; border:1px solid rgba(100,100,100,0.12); margin-top:10px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="page-title">Prediksi Harga Mobil</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Pilih brand/model (dari CSV jika tersedia), lalu masukkan beberapa fitur penting</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    brand = st.selectbox("Brand Mobil", brands)
    model_choice = st.selectbox("Model Mobil", ["(Select)"] + models + ["Other"])
    if model_choice == "Other" or model_choice == "(Select)":
        model_text = st.text_input("Ketik model mobil (jika tidak ada di daftar)")
        model_name = model_text.strip().title() if model_text.strip() != "" else "Unknown"
    else:
        model_name = model_choice
    # year optional (not used by model, included for UX)
    year = st.number_input("Tahun Produksi (opsional)", min_value=1980, max_value=2025, value=2015, step=1)

with col2:
    wheelbase = st.number_input("Wheelbase", 80.0, 140.0, 100.0)
    carlength = st.number_input("Car Length", 130.0, 220.0, 160.0)
    carwidth = st.number_input("Car Width", 60.0, 90.0, 66.0)
    curbweight = st.number_input("Curb Weight", 1000, 5000, 2500)
    enginesize = st.number_input("Engine Size (cc)", 50, 500, 150)
    horsepower = st.number_input("Horsepower", 40, 400, 120)

if st.button("Prediksi Harga"):
    input_df = pd.DataFrame([{
        "CarBrand": brand,
        "CarModel": model_name,
        "year": int(year),
        "enginesize": float(enginesize),
        "curbweight": float(curbweight)
    }])

    try:
        # The pipeline was trained to expect CarBrand, CarModel, year, enginesize, curbweight
        pred_usd = model.predict(input_df)[0]
        pred_idr = pred_usd * USD_TO_IDR
        st.markdown(f'<div class="result-box">Perkiraan Harga: Rp {pred_idr:,.0f}</div>', unsafe_allow_html=True)
    except Exception as e:
        st.error("Terjadi kesalahan saat prediksi. Pastikan model dilatih dengan fitur yang sama (CarBrand, CarModel, year, enginesize, curbweight).")
        st.exception(e)

st.markdown("<div style='text-align:center; color:gray; margin-top:10px'>Model: RandomForest pipeline — features: CarBrand, CarModel, year, enginesize, curbweight</div>", unsafe_allow_html=True)
