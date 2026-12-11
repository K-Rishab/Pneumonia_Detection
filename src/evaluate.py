import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from . import config, data
from .predict import load_model

def main():
    model, test_ds = load_model(), data.get_test()
    y_true = np.concatenate([y.numpy() for _, y in test_ds]).ravel()
    y_prob = model.predict(test_ds).ravel()
    y_pred = (y_prob > config.THRESHOLD).astype(int)
    print(classification_report(y_true, y_pred, target_names=config.CLASS_NAMES))
    print(confusion_matrix(y_true, y_pred))
    print("AUC:", roc_auc_score(y_true, y_prob))

if __name__ == "__main__":
    main()
    