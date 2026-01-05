import tensorflow as tf
import numpy as np
from src.data.dataloader import get_datasets
from src.evaluation.metrics import evaluate_predictions


def evaluate():
    _, _, test_ds = get_datasets("images", batch_size=1)

    model = tf.keras.models.load_model("models/mobilenetv2_frozen.keras")

    y_true = []
    y_pred = []

    for x, y in test_ds:
        pred = model.predict(x)[0][0]
        y_true.append(int(y.numpy()[0]))
        y_pred.append(1 if pred >= 0.5 else 0)

    evaluate_predictions(y_true, y_pred)


if __name__ == "__main__":
    evaluate()
