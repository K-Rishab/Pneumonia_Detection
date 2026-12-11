from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Input, Rescaling, RandomRotation,
                                     RandomZoom,Conv2D,MaxPooling2D,
                                     Flatten,Dropout,Dense) 

from . import config

def build_model():
    h, w = config.IMG_SIZE
    return Sequential(
        [
            Input(shape=(h, w, 1)),
            Rescaling(1./255),
            RandomRotation(0.05),
            RandomZoom(0.1),
            Conv2D(32, 3, activation="relu"),
            MaxPooling2D(),
            Conv2D(64, 3, activation="relu"),
            MaxPooling2D(),
            Conv2D(128, 3, activation="relu"),
            MaxPooling2D(),
            Flatten(),
            Dropout(0.3),
            Dense(1, activation="sigmoid")
    ]
)