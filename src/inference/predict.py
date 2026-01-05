import tensorflow as tf
from src.inference.preprocess import preprocess_image


def predict(image_path, threshold=0.5):
    model = tf.keras.models.load_model("models/mobilenetv2_frozen.keras")
    img = preprocess_image(image_path)

    prob = model.predict(img)[0][0]
    label = 1 if prob >= threshold else 0

    return {
        "prediction": label,
        "confidence": float(prob)
    }


if __name__ == "__main__":
    result = predict("sample.jpg")
    print(result)
