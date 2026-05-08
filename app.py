import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from io import StringIO, BytesIO
import os
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# ----------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------
st.set_page_config(page_title="Waterborne Predictor", layout="wide")

# ----------------------------------------------------
# HIDE UI
# ----------------------------------------------------
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
header {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stSidebar"] {display: none;}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# BACKGROUND FUNCTION (URL)
# ----------------------------------------------------
def set_bg(url):
    st.markdown(f"""
    <style>
    .stApp {{
        background-image: url("{url}");
        background-size: cover;
        background-position: center;
    }}
    </style>
    """, unsafe_allow_html=True)

# ----------------------------------------------------
# SESSION STATE
# ----------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "home"
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "result_df" not in st.session_state:
    st.session_state.result_df = None
if "confidence" not in st.session_state:
    st.session_state.confidence = None

def go_to(p):
    st.session_state.page = p

# ----------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------
scaler = joblib.load("neurofuzzy_scaler.pkl")

class FuzzyLayer(tf.keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
    def build(self, input_shape):
        self.centers = self.add_weight(shape=(input_shape[-1], self.units))
        self.sigmas = self.add_weight(shape=(input_shape[-1], self.units))
    def call(self, inputs):
        x = tf.expand_dims(inputs, -1)
        return tf.reshape(tf.exp(-tf.square(x - self.centers)), (-1, inputs.shape[1]*self.units))

model = tf.keras.models.load_model(
    "neurofuzzy_model_high_accuracy_fixed.keras",
    custom_objects={"FuzzyLayer": FuzzyLayer},
    compile=False
)

dataset = pd.read_csv("MODEL_DATASET.csv")
feature_columns = dataset.drop(["Outbreak_Risk", "Potability"], axis=1).columns
risk_labels = ["Low Risk", "Medium Risk", "High Risk"]

# ====================================================
# HOME
# ====================================================
if st.session_state.page == "home":
    set_bg("data:image/jpeg;base64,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")

    st.title("💧 Waterborne Disease Predictor")
    st.write("AI-powered Neuro-Fuzzy system for outbreak detection")

    if st.button("🔐 Login"):
        go_to("login")

# ====================================================
# LOGIN
# ====================================================
elif st.session_state.page == "login":
    set_bg("https://content.presentermedia.com/files/clipart/00031000/31043/bubbles_in_blue_water_800_wht.jpg")

    st.title("🔐 Login")

    u = st.text_input("Username")
    p = st.text_input("Password", type="password")

    if st.button("Login"):
        if u == "admin" and p == "1234":
            st.session_state.logged_in = True
            go_to("detect")
        else:
            st.error("Invalid credentials")

    if st.button("Back"):
        go_to("home")

# ====================================================
# DETECTION
# ====================================================
elif st.session_state.page == "detect":
    set_bg("https://png.pngtree.com/background/20250126/original/pngtree-ethereal-texture-tranquil-ripples-and-reflective-patterns-on-a-dark-water-picture-image_13591789.jpg")

    if not st.session_state.logged_in:
        go_to("login")

    st.title("🔍 Detection")

   
    text = st.text_area(" Upload features")

    if st.button("🚀 Predict"):
        try:
            
            if text.strip() != "":
                df = pd.read_csv(StringIO(text), header=None)
                df.columns = feature_columns

            scaled = scaler.transform(df)
            pred = model.predict(scaled)

            classes = np.argmax(pred, axis=1)
            confidence = np.max(pred, axis=1)

            df["Predicted_Risk"] = [risk_labels[i] for i in classes]
            df["Confidence"] = confidence

            st.session_state.result_df = df
            st.session_state.confidence = confidence

            go_to("result")

        except Exception as e:
            st.error(e)

    if st.button("Logout"):
        st.session_state.logged_in = False
        go_to("home")

# ====================================================
# RESULT
# ====================================================
elif st.session_state.page == "result":
    set_bg("https://t3.ftcdn.net/jpg/18/18/49/74/240_F_1818497477_3ETfFZP4TQlLAF4G7oE0LvjkgkO10h58.jpg")

    st.title("📊 Results")

    df = st.session_state.result_df

    if df is not None:
        st.dataframe(df)

        # ---------------- MESSAGE ----------------
        risk = df["Predicted_Risk"].value_counts().idxmax()

        st.subheader("🚨 Analysis")

        if risk == "Low Risk":
            st.success("✅ Safe water. No immediate concern.")
        elif risk == "Medium Risk":
            st.warning("⚠ Moderate risk. Treatment advised.")
        else:
            st.error("🚨 HIGH RISK! Unsafe water detected.")

        # ---------------- CONFIDENCE ----------------
        st.subheader("📈 Confidence Score")
        st.write(f"Average Confidence: {np.mean(df['Confidence'])*100:.2f}%")

        # ---------------- EXPLAINABLE AI ----------------
        st.subheader("🧠 Feature Influence")

        importance = np.mean(df[feature_columns], axis=0)
        imp_df = pd.DataFrame({"Feature": feature_columns, "Importance": importance})
        imp_df = imp_df.sort_values(by="Importance", ascending=False)

        st.bar_chart(imp_df.set_index("Feature"))

        # ---------------- GRAPHS ----------------
        st.subheader("📊 Model Graphs")

        if os.path.exists("graphs"):
            for f in os.listdir("graphs"):
                st.image(os.path.join("graphs", f))

        # ---------------- PDF REPORT ----------------
        st.subheader("📄 Download Report")

        def generate_pdf():
            buffer = BytesIO()
            doc = SimpleDocTemplate(buffer)
            styles = getSampleStyleSheet()

            content = []
            content.append(Paragraph("Waterborne Disease Report", styles['Title']))
            content.append(Spacer(1, 12))
            content.append(Paragraph(f"Risk Level: {risk}", styles['Normal']))
            content.append(Paragraph(f"Confidence: {np.mean(df['Confidence'])*100:.2f}%", styles['Normal']))

            doc.build(content)
            buffer.seek(0)
            return buffer

        pdf = generate_pdf()

        st.download_button(
            "📥 Download PDF",
            pdf,
            file_name="report.pdf",
            mime="application/pdf"
        )

    # NAV
    if st.button("🔄 New Prediction"):
        go_to("detect")

    if st.button("🚪 Logout"):
        st.session_state.logged_in = False
        go_to("home")