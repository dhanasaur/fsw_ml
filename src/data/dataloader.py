import tensorflow as tf
from tensorflow.keras import layers
from pathlib import Path

IMG_SIZE = (224, 224)
AUTOTUNE = tf.data.AUTOTUNE


def get_datasets(data_dir, batch_size=4):
    data_dir = Path(data_dir)

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir / "train",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=True
    )

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir / "val",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False
    )

    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir / "test",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False
    )

    return train_ds, val_ds, test_ds
