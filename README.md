# Pneumonia Detection from Chest X-Rays

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pneumonia-x-ray-classifier-udq8qg8zpa7kkyg84fheux.streamlit.app/)

A modular deep learning web application built with **TensorFlow/Keras** and **Streamlit** that classifies chest X-ray images into **Normal** or **Pneumonia** using a Convolutional Neural Network (CNN).

🔗 **Live Demo:** [Launch Pneumonia X-Ray Classifier](https://pneumonia-x-ray-classifier-udq8qg8zpa7kkyg84fheux.streamlit.app/)  
*(Note: If the app has been inactive, Streamlit Cloud may take ~15–30 seconds to wake the container on first visit.)*

---

## Key Features
- **End-to-End Modular ML Pipeline:** Separates configuration, data preprocessing, CNN architecture, training, evaluation, and inference into dedicated modules inside `src/`.
- **Real-Time Web Inference:** Upload a chest X-ray image (`.jpg`, `.jpeg`, `.png`) in the Streamlit UI to get instant class predictions and confidence scores.
- **Training History & Saved Artifacts:** Persists training metrics (`models/history.csv`) alongside the trained Keras model (`models/pneumonia_cnn.keras`).

---

## Project Structure
```text
pneumonia_detection/
├── chest_xray/                # Dataset directory (gitignored)
├── models/
│   ├── history.csv            # Epoch-by-epoch training & validation metrics
│   └── pneumonia_cnn.keras    # Saved trained CNN model
├── notebooks/
│   └── metadata.ipynb         # Exploratory data analysis & dataset metadata inspection (gitignored)
├── src/
│   ├── __init__.py
│   ├── config.py              # Hyperparameters, image dimensions, and file paths
│   ├── data.py                # Dataset loading, preprocessing, and augmentation pipeline
│   ├── model.py               # CNN architecture definition
│   ├── train.py               # Model training loop and artifact saving
│   ├── evaluate.py            # Test set evaluation and classification metrics
│   └── predict.py             # Inference pipeline for single X-ray images
├── .gitignore
├── app.py                     # Streamlit web application
├── README.md
└── requirements.txt           # Dependencies for Streamlit Community Cloud