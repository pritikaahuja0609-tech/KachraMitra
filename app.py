
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="KachraMitra",
    page_icon="♻️",
    layout="centered"
)

st.title("♻️ KachraMitra")
st.subheader("Your Smart Waste Segregation Assistant")

st.write(
    "Upload a picture of a waste item and KachraMitra "
    "will help you identify the correct waste category."
)

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("keras_model.h5")
    return model

@st.cache_data
def load_labels():
    with open("labels.txt", "r") as file:
        labels = file.readlines()
    return [label.strip().split(maxsplit=1)[-1] for label in labels]

try:
    model = load_model()
    class_names = load_labels()
except Exception as e:
    st.error(f"Unable to load the model or labels: {e}")
    st.stop()

st.write("### Upload or capture an image")

option = st.radio(
    "Choose an option:",
    ["Upload Image", "Use Camera"]
)

image = None

if option == "Upload Image":
    uploaded_file = st.file_uploader(
        "Choose a waste item image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

else:
    camera_image = st.camera_input("Take a picture")

    if camera_image is not None:
        image = Image.open(camera_image).convert("RGB")

if image is not None:
    st.image(image, caption="Your uploaded image",
             use_container_width=True)

    if st.button("Identify Waste"):
        with st.spinner("Identifying your waste..."):

            resized_image = image.resize((224, 224))

            image_array = np.asarray(
                resized_image, dtype=np.float32
            )

            normalized_image = (
                image_array / 127.5
            ) - 1

            input_data = np.expand_dims(
                normalized_image, axis=0
            )

            prediction = model.predict(
                input_data, verbose=0
            )

            index = np.argmax(prediction[0])
            confidence = float(prediction[0][index])

            st.write("### Result")

            if confidence >= 0.70:
                st.success(
                    f"Predicted Category: {class_names[index]}"
                )

                st.write(
                    f"Confidence: {confidence * 100:.2f}%"
                )

            else:
                st.warning(
                    "Low confidence! Please retake the photo "
                    "with better lighting and a clear background."
                )

st.divider()

st.caption(
    "KachraMitra | Making Waste Segregation Easier ♻️"
)
