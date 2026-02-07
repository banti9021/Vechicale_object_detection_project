import sys
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

import streamlit as st
from pipeline.inference import predict_image
from PIL import Image

st.title("🚗 Vehicle Detection – YOLOv8")

img = st.file_uploader("Upload Image", type=["jpg", "png"])

if img:
    with open("temp.jpg", "wb") as f:
        f.write(img.read())

    st.image(Image.open("temp.jpg"), caption="Uploaded Image")
    predict_image("temp.jpg")
    st.success("Detection Done ✔️")
