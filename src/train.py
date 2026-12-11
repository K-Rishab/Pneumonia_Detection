import pandas as pd

from tensorflow.keras.utils import set_random_seed
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.metrics import AUC,Recall,Precision
from . import config, data
from .model import build_model

def main():
    set_random_seed(config.SEED)
    train_ds, val_ds = data.get_train_val()
    model = build_model()
    model.compile(
        optimizer='adam',
        loss="binary_crossentropy",
        metrics=["accuracy",AUC(name="auc"),
                Recall(name="recall"),
                Precision(name="precision")],
    )
    early = EarlyStopping(monitor="val_auc", mode="max",
                                          patience=3, restore_best_weights=True)
    
    history = model.fit(train_ds, validation_data=val_ds, epochs=config.EPOCHS,
                        class_weight=data.get_class_weight(), callbacks=[early])
    
    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save(config.MODEL_PATH)
    
    pd.DataFrame(history.history).to_csv(config.MODEL_PATH.parent / "history.csv", index=False)

if __name__ == "__main__":
    main()