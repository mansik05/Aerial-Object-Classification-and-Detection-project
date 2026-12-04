
import json
import numpy as np
import tensorflow as tf

from .config import MODEL_DIR, REPORT_DIR, IMAGE_SIZE
from .data_utils import make_datasets


def calculate_class_weights(dataset):
    """Calculate balanced class weights from training labels."""

    labels = []

    for _, batch_labels in dataset:
        labels.extend(
            batch_labels.numpy().reshape(-1).astype(int)
        )

    counts = np.bincount(labels, minlength=2)
    total = counts.sum()

    weights = {
        class_id: total / (2.0 * count)
        for class_id, count in enumerate(counts)
    }

    print("\nTraining class distribution:")
    print(f"Bird (0): {counts[0]}")
    print(f"Drone (1): {counts[1]}")
    print("Class weights:", weights)

    return weights


def build_custom_cnn_v2():

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.04),
        tf.keras.layers.RandomZoom(0.08),
        tf.keras.layers.RandomContrast(0.08),
    ], name="augmentation")

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))

    x = augmentation(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 255)(x)

    # Lightweight convolutional feature extractor
    for filters in (16, 32, 64):

        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            kernel_regularizer=tf.keras.regularizers.l2(1e-4)
        )(x)

        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)

        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            kernel_regularizer=tf.keras.regularizers.l2(1e-4)
        )(x)

        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)

        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(0.25)(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dense(
        64,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4)
    )(x)

    x = tf.keras.layers.Dropout(0.4)(x)

    outputs = tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )(x)

    return tf.keras.Model(
        inputs,
        outputs,
        name="custom_cnn_v2"
    )


def main():

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    print("Loading datasets...")

    train, valid, _ = make_datasets()

    class_weights = calculate_class_weights(train)

    print("\nBuilding lightweight Custom CNN V2...")

    model = build_custom_cnn_v2()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0002
        ),
        loss=tf.keras.losses.BinaryCrossentropy(
            label_smoothing=0.02
        ),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )

    model.summary()

    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / "custom_cnn_v2_best.keras",
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )
    ]

    print("\nStarting CPU-optimised training...")

    history = model.fit(
        train,
        validation_data=valid,
        epochs=12,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    history_path = REPORT_DIR / "custom_cnn_v2_history.json"

    with open(history_path, "w") as file:
        json.dump(
            {
                key: [float(value) for value in values]
                for key, values in history.history.items()
            },
            file,
            indent=2
        )

    print("\nTraining completed.")
    print(f"Best model: {MODEL_DIR / 'custom_cnn_v2_best.keras'}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()
