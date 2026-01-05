import tensorflow as tf
from src.data.dataloader import get_datasets
from src.model.build_model import build_model
from src.training.callbacks import get_callbacks


def finetune():
    train_ds, val_ds, _ = get_datasets("images", batch_size=4)

    model = tf.keras.models.load_model("models/mobilenetv2_frozen.keras")

    backbone = model.layers[2]
    for layer in backbone.layers[-20:]:
        layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="binary_crossentropy",
        metrics=["precision", "recall"]
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=get_callbacks()
    )

    model.save("models/mobilenetv2_finetuned.keras")


if __name__ == "__main__":
    finetune()
