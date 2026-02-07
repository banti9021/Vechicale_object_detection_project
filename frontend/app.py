import sys
import os
import streamlit as st
from PIL import Image

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from pipeline.inference import predict_image

st.title("🚗 Vehicle Detection – YOLOv8")

img = st.file_uploader("Upload Image", type=["jpg", "png"])

if img:
    with open("temp.jpg", "wb") as f:
        f.write(img.read())

    st.subheader("📥 Uploaded Image")
    st.image(Image.open("temp.jpg"), use_column_width=True)

    output_path = predict_image("temp.jpg")

    st.subheader("📤 Detection Output")
    st.image(output_path, use_column_width=True)

    st.success("Detection Done ✔️")
