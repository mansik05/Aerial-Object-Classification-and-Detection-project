from pathlib import Path
import json
import tensorflow as tf
from .config import MODEL_DIR, REPORT_DIR, IMAGE_SIZE
from .data_utils import make_datasets

def build_model():
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.06)(x)
    # MobileNetV2 expects pixel values in [-1, 1].
    x = tf.keras.layers.Rescaling(1./127.5, offset=-1)(x)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs, name="mobilenetv2_bird_drone")
    return model, backbone

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    train, valid, _ = make_datasets()
    model, backbone = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                           tf.keras.metrics.Recall(name="recall")])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(MODEL_DIR / "mobilenetv2_best.keras",
                                           monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
    ]
    history1 = model.fit(train, validation_data=valid, epochs=12, callbacks=callbacks)
    # Fine-tune only the top portion of the backbone with a low learning rate.
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                           tf.keras.metrics.Recall(name="recall")])
    history2 = model.fit(train, validation_data=valid, epochs=8, callbacks=callbacks)
    combined = {}
    for source in (history1.history, history2.history):
        for key, vals in source.items():
            combined.setdefault(key, []).extend(float(v) for v in vals)
    with open(REPORT_DIR / "mobilenetv2_history.json", "w") as f:
        json.dump(combined, f, indent=2)
    print(f"Best model saved to {MODEL_DIR / 'mobilenetv2_best.keras'}")

if __name__ == "__main__":
    main()
