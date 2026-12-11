import streamlit as st
from PIL import Image
from src import predict

st.set_page_config(page_title="Pneumonia X-ray Classifier")

@st.cache_resource            # load the model once, not on every rerun
def get_model():
    return predict.load_model()

st.title("Chest X-ray Pneumonia Classifier")
st.warning("Educational demo, not a medical device. Trained on pediatric X-rays "
           "(ages 1-5) from one hospital, so results on adult X-rays are unreliable.")

file = st.file_uploader("Upload a chest X-ray", type=["jpg", "jpeg", "png",'webp'])
if file:
    img = Image.open(file)
    st.image(img, caption="Uploaded image")
    with st.spinner("Analyzing..."):
        label, p = predict.predict(get_model(), img)
    st.subheader(f"Prediction: {label}")
    st.metric("Pneumonia probability", f"{p:.1%}")
    st.progress(p)