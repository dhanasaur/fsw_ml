import tensorflow as tf
from src.data.dataloader import get_datasets
from src.data.augmentation import get_augmentation
from src.model.build_model import build_model
from src.training.callbacks import get_callbacks


def train():
    train_ds, val_ds, _ = get_datasets("images", batch_size=4)

    augmentation = get_augmentation()

    train_ds = train_ds.map(
        lambda x, y: (augmentation(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # --- STAGE 1: Train Head (Backbone Frozen) ---
    print("\n[INFO] Stage 1: Training Head (Backbone Frozen)...")
    
    model = build_model(num_classes=1, unfreeze_top_layers=0)

    callbacks = get_callbacks()
    # Add ReduceLROnPlateau for stage 1
    callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6, verbose=1
    ))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            "accuracy"
        ]
    )

    history_stage1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=30,  # Increased epochs for small dataset convergence
        callbacks=callbacks
    )

    # --- STAGE 2: Fine-Tuning (Unfreeze Top Layers) ---
    print("\n[INFO] Stage 2: Fine-Tuning Backbone (Top 30 Layers)...")
    
    # Re-build model with unfrozen layers
    # Note: In Keras, we can just unfreeze layers in the existing model object, 
    # but re-building ensures clean state if logic in build_model changes. 
    # However, to keep weights, we should modify the EXISTING model's backbone.
    # Actually, simpler to just set trainable = True on the backbone layer of the model
    # and recompile. The build_model unfreeze arg is good for initial build, 
    # but here we want to continue training.
    
    # Access the backbone layer (it's the second layer after input usually, or finding by name)
    # Let's rely on the structure: Input -> Backbone -> GlobalAveragePooling...
    # The backbone is a Functional model inside our model.
    
    # Let's find the backbone layer
    backbone_layer = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "efficientnet" in layer.name:
            backbone_layer = layer
            break
            
    if backbone_layer:
        backbone_layer.trainable = True
        # Freeze all except top 30 layers
        for layer in backbone_layer.layers[:-30]:
            layer.trainable = False
        print(f"[INFO] Unfroze top 30 layers of {backbone_layer.name}")
    else:
        print("[WARNING] Could not find backbone layer for fine-tuning. Skipping unfreeze.")

    # Recompile with very low learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5), # Low LR for fine-tuning
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            "accuracy"
        ]
    )

    # Callbacks for fine-tuning (Early Stopping is critical here)
    ft_callbacks = get_callbacks()
    ft_callbacks.append(tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True, verbose=1
    ))

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20, # Additional epochs
        callbacks=ft_callbacks
    )

    model.save("models/efficientnetb0_finetuned.keras")


if __name__ == "__main__":
    train()
