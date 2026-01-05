import tensorflow as tf
from tensorflow.keras import layers
from src.model.backbone import get_backbone


def build_model(num_classes=1, unfreeze_top_layers=0):
    inputs = tf.keras.Input(shape=(224, 224, 3))

    # Normalization (ImageNet-style)
    # Normalization (EfficientNet-style)
    # EfficientNet has internal preprocessing (rescaling), but using the utility ensures compatibility
    # tf.keras.applications.efficientnet.preprocess_input does nothing for B0-B7 as they expect 0-255 inputs
    # but we will keep it for consistency or if using standard TF utilities that might require it.
    # Actually, EfficientNet models in tf.keras expects [0-255] range inputs.
    # So we can remove specific preprocessing if we ensure input is 0-255. 
    # However, safe bet is to use the API or just Rescaling if needed. 
    # For tf.keras.applications.EfficientNetB0, it expects 0-255.
    x = inputs # EfficientNet takes raw 0-255 images

    backbone = get_backbone(unfreeze_top_layers=unfreeze_top_layers)
    x = backbone(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4)
    )(x)

    x = layers.Dropout(0.5)(x)

    if num_classes == 1:
        outputs = layers.Dense(1, activation="sigmoid")(x)
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)

    return model
