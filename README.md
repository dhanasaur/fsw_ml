# FSW Microstructure Classification Model

This repository contains a TensorFlow/Keras implementation of a deep learning model designed for classifying Friction Stir Welding (FSW) microstructure images. It leverages Transfer Learning with a pre-trained **MobileNetV2** backbone to achieve efficient and accurate classification.

## 📂 Project Structure

```
FSW_MODEL/
├── images/                 # Dataset directory (expected structure below)
├── logs/                   # TensorBoard logs
├── models/                 # Saved model artifacts (.keras files)
├── src/
│   ├── data/               # Data loading and augmentation scripts
│   ├── model/              # Model architecture definitions
│   └── training/           # Training loop and callbacks
├── main.py                 # Entry point for training
└── requirements.txt        # Project dependencies
```

## 🧠 Model Architecture

The model uses **EfficientNetB0** as a backbone for superior feature extraction on small datasets.

*   **Input Shape**: (224, 224, 3)
*   **Backbone**: EfficientNetB0 (ImageNet weights).
*   **Strategy**:
    *   **Stage 1**: Train classification head with frozen backbone.
    *   **Stage 2**: Fine-tune top 30 layers of the backbone with low learning rate (1e-5).
*   **Head**:
    *   GlobalAveragePooling2D
    *   Dense (128 units, ReLU, L2 Regularization)
    *   Dropout (0.5)
    *   Output Layer (Sigmoid/Softmax)

## 🔧 Improvements for Small Dataset
To handle the limited dataset size (~30 images), the following techniques are applied:
*   **Strong Augmentation**: Rotation (20%), Zoom (20%), Contrast, Brightness, and Vertical/Horizontal flips.
*   **Two-Stage Training**: Ensures the model head converges before perturbing the backbone weights.
*   **Callbacks**: Early Stopping and ReduceLROnPlateau to prevent overfitting.

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed. Install the dependencies:

```bash
pip install -r requirements.txt
```

### Data Setup

The project expects the dataset to be organized in the `images` directory with the following structure:

```
images/
├── train/
│   ├── class_1/
│   └── class_2/
├── val/
│   ├── class_1/
│   └── class_2/
└── test/
    ├── class_1/
    └── class_2/
```

### Training

To train the model with the default configuration (Batch Size: 4, Epochs: 50):

```bash
python main.py
```

Or directly run the training module:

```bash
python -m src.training.train
```

The trained model will be saved to `models/mobilenetv2_frozen.keras`.

## 📊 Metrics

The training process monitors:
*   **Loss**: Binary Crossentropy
*   **Precision**
*   **Recall**

Check the `logs/` directory for training progress if TensorBoard callbacks are enabled.
