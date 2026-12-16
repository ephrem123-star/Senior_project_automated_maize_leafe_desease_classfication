
import os
import json
import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

# =========================================
# PAGE CONFIGURATION
# =========================================
st.set_page_config(
    page_title="Maize Disease Detection",
    page_icon="🌽",
    layout="centered"
)

# =========================================
# PROJECT PATHS
# =========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "best_efficientnet_model.keras"
)

CLASS_PATH = os.path.join(
    BASE_DIR, "class_names.json"
)

# =========================================
# CUSTOM CSS
# =========================================
st.markdown("""
<style>
.main {
    padding-top: 1rem;
}
.title-style {
    text-align: center;
    color: #2E7D32;
    font-size: 40px;
    font-weight: bold;
}
.subtitle-style {
    text-align: center;
    font-size: 18px;
    color: gray;
    margin-bottom: 25px;
}
.prediction-card {
    background-color: #1B4332;
    padding: 15px;
    border-radius: 12px;
    color: white;
    text-align: center;
    margin-bottom: 10px;
}
.confidence-card {
    background-color: #1D3557;
    padding: 15px;
    border-radius: 12px;
    color: white;
    text-align: center;
    margin-bottom: 15px;
}
</style>
""", unsafe_allow_html=True)

# =========================================
# LOAD MODEL AND CLASS NAMES
# =========================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_class_names():
    with open(CLASS_PATH, "r") as f:
        return json.load(f)

model = load_model()
class_names = load_class_names()

# =========================================
# DISEASE INFORMATION
# =========================================
disease_info = {
    "Common Rust": {
        "desc": "A fungal disease causing orange or brown pustules on maize leaves.",
        "treatment": "Apply recommended fungicides and follow local agricultural guidance."
    },
    "Gray Leaf Spot": {
        "desc": "A fungal disease characterized by gray rectangular lesions on leaves.",
        "treatment": "Improve airflow, manage crop residue, and follow local agricultural guidance."
    },
    "Healthy": {
        "desc": "The maize leaf appears healthy with no visible disease symptoms.",
        "treatment": "Continue regular crop monitoring and good agricultural practices."
    },
    "Northern Leaf Blight": {
        "desc": "A fungal disease causing elongated gray-green lesions on maize leaves.",
        "treatment": "Use resistant varieties and follow local agricultural guidance."
    }
}

# =========================================
# HEADER
# =========================================
st.markdown(
    '<div class="title-style">🌽 Maize Disease Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle-style">Powered by EfficientNetB0 Deep Learning Model</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload a maize leaf image to obtain a model-based prediction."
)

# =========================================
# IMAGE UPLOADER
# =========================================
uploaded_file = st.file_uploader(
    "📤 Upload a Maize Leaf Image",
    type=["jpg", "jpeg", "png"]
)

# =========================================
# PREDICTION
# =========================================
if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 1.3])

        with col1:
            st.image(
                image,
                caption="Uploaded Maize Leaf",
                width=280
            )

        with st.spinner("🔍 Analyzing image..."):

            img = image.resize((224, 224))
            img = np.array(img)

            img = tf.keras.applications.efficientnet.preprocess_input(img)
            img = np.expand_dims(img, axis=0)

            preds = model.predict(img, verbose=0)[0]

        pred_class = int(np.argmax(preds))
        confidence = float(np.max(preds) * 100)
        label = class_names[pred_class]

        with col2:

            st.markdown(
                f"""
                <div class="prediction-card">
                    <h3>Prediction</h3>
                    <h2>{label}</h2>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="confidence-card">
                    <h3>Confidence</h3>
                    <h2>{confidence:.2f}%</h2>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(int(np.clip(confidence, 0, 100)))

            st.subheader("📊 Confidence Chart")

            fig, ax = plt.subplots(figsize=(4, 3))
            ax.barh(class_names, preds * 100, color="green")
            ax.set_xlim(0, 100)
            ax.set_xlabel("Confidence (%)")
            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

        with st.expander("📋 Detailed Prediction Scores"):

            df = pd.DataFrame({
                "Class": class_names,
                "Confidence (%)": np.round(preds * 100, 2)
            })

            st.dataframe(df, use_container_width=True)

        if label in disease_info:

            with st.expander("🧠 Disease Information & Management"):

                st.subheader("Description")
                st.write(disease_info[label]["desc"])

                st.subheader("Recommended Management")
                st.write(disease_info[label]["treatment"])

        st.caption(
            "Note: This is an AI model prediction, not a substitute "
            "for professional agricultural diagnosis."
        )

    except Exception as e:
        st.error(f"Unable to process the image: {e}")

# =========================================
# FOOTER
# =========================================
st.markdown("---")
st.caption(
    "EfficientNetB0 • TensorFlow • Streamlit • Deep Learning"
)
