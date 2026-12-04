import tensorflow as tf
from .config import DATA_DIR, IMAGE_SIZE, BATCH_SIZE, SEED

def load_split(split, training=False):
    folder = DATA_DIR / split
    if not folder.exists():
        raise FileNotFoundError(
            f"Missing dataset folder: {folder}. See README.md for the required structure."
        )
    ds = tf.keras.utils.image_dataset_from_directory(
        folder,
        labels="inferred",
        label_mode="binary",
        class_names=["bird", "drone"],
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=training,
        seed=SEED,
    )
    return ds

def make_datasets():
    train = load_split("train", training=True)
    valid = load_split("valid")
    test = load_split("test")
    autotune = tf.data.AUTOTUNE
    train = train.prefetch(autotune)
    valid = valid.prefetch(autotune)
    test = test.prefetch(autotune)
    return train, valid, test
