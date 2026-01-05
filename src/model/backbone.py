import tensorflow as tf


def get_backbone(input_shape=(224, 224, 3), unfreeze_top_layers=0):
    backbone = tf.keras.applications.EfficientNetB0(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    # Freeze entire backbone initially
    backbone.trainable = False

    if unfreeze_top_layers > 0:
        backbone.trainable = True
        # Fine-tune from this layer onwards
        # We take the last N layers
        for layer in backbone.layers[:-unfreeze_top_layers]:
            layer.trainable = False

    return backbone
