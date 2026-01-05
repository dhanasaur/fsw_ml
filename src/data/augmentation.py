import tensorflow as tf
from tensorflow.keras import layers


def get_augmentation():
    return tf.keras.Sequential(
        [
            layers.RandomRotation(0.2),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomZoom(0.2),
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomBrightness(0.2),
            layers.RandomContrast(0.2),
        ],
        name="augmentation"
    )
