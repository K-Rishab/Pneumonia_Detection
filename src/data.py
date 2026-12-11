import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory 
from sklearn.utils.class_weight import compute_class_weight
from . import config

def _common():
    return dict(label_mode="binary", color_mode="grayscale",
                image_size=config.IMG_SIZE, batch_size=config.BATCH_SIZE,
                class_names=config.CLASS_NAMES)   # pins NORMAL=0, PNEUMONIA=1

def get_train_val(): 
    kw = dict(validation_split=config.VAL_SPLIT, seed=config.SEED, **_common())
    path = str(config.DATA_DIR / "train")
    train = image_dataset_from_directory(path, subset="training", **kw)
    val = image_dataset_from_directory(path, subset="validation", **kw)
    auto = tf.data.AUTOTUNE
    return train.cache().prefetch(auto), val.cache().prefetch(auto)

def get_test():
    return image_dataset_from_directory(
        str(config.DATA_DIR / "test"), shuffle=False, **_common())

def get_class_weight():
    counts = [len(list((config.DATA_DIR / "train" / c).glob("*.jp*g")))
              for c in config.CLASS_NAMES]
    y = np.repeat([0, 1], counts)
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    return dict(enumerate(w))