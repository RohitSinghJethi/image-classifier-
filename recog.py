
import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import json, os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

st.set_page_config(page_title="Offline Image Classifier", layout="centered")
st.title("Image Recognition")
st.text("Software engineering project")
MODEL_DIR = r"D:\deep learning\image classsifier\saved_model"


CLASS_FILE = os.path.join(MODEL_DIR, "class_indices.json")
IMG_SIZE = (224, 224)

@st.cache_resource
def load_model_and_map():
    model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "model.keras"))

    with open(CLASS_FILE, "r") as f:
        class_indices = json.load(f)
    idx_to_class = {int(v): k for k, v in class_indices.items()}
    return model, idx_to_class

try:
    model, idx_to_class = load_model_and_map()
except Exception as e:
    st.error(f"Could not load model from {MODEL_DIR}: {e}")
    st.stop()

uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded image", width="stretch")

    img_resized = img.resize(IMG_SIZE)
    arr = np.array(img_resized) / 255.0
    arr = np.expand_dims(arr, 0)

    preds = model.predict(arr)[0]
    top_idx = int(preds.argmax())
    label = idx_to_class.get(top_idx, "Unknown")
    conf = float(preds[top_idx])

    st.markdown(f"### Prediction: **{label}**")
    st.markdown(f"Confidence: **{conf:.3f}**")
    top3 = preds.argsort()[-3:][::-1]
    st.write("Top-3:")
    for i in top3:
        st.write(f"{idx_to_class.get(int(i),'Unknown')} — {preds[i]:.4f}")
 