import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from . import config

def load_model(path=config.MODEL_PATH):
    return keras.models.load_model(path)

def preprocess(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("L"), dtype="float32")[..., None]   # (H, W, 1)
    arr = tf.image.resize(arr, config.IMG_SIZE).numpy()              # bilinear, as in training
    return arr[None, ...]                                            # (1, 128, 128, 1)

def predict(model, img: Image.Image):
    p = float(model.predict(preprocess(img), verbose=0)[0, 0])
    return config.CLASS_NAMES[int(p > config.THRESHOLD)], p