from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image
from .config import IMAGE_SIZE

def predict_image(model, image):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)
    probability_drone = float(model.predict(array[None, ...], verbose=0)[0][0])
    label = "drone" if probability_drone >= 0.5 else "bird"
    confidence = probability_drone if label == "drone" else 1.0 - probability_drone
    return label, confidence, probability_drone
