
import argparse
import csv
import json
import time

from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from .config import REPORT_DIR
from .data_utils import load_split


def evaluate_model(model_path, x_test, y_true):

    print(f"\nEvaluating: {model_path}")

    model = tf.keras.models.load_model(model_path)

    # Resize test images to the model's expected resolution.
    input_height = model.input_shape[1]
    input_width = model.input_shape[2]

    resized_images = tf.image.resize(
        x_test,
        (input_height, input_width)
    )

    started = time.perf_counter()

    probabilities = model.predict(
        resized_images,
        batch_size=32,
        verbose=0
    ).reshape(-1)

    elapsed = time.perf_counter() - started

    predictions = (probabilities >= 0.5).astype(int)

    # Calculate evaluation metrics.
    results = {
        "model": Path(model_path).name,
        "input_resolution": f"{input_height}x{input_width}",
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_macro": float(
            precision_score(
                y_true, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "test_inference_seconds": float(elapsed)
    }

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            predictions,
            target_names=["bird", "drone"],
            zero_division=0
        )
    )

    # Save confusion matrix.
    matrix = confusion_matrix(y_true, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Bird", "Drone"]
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title(f"Confusion Matrix - {Path(model_path).stem}")
    plt.tight_layout()

    matrix_path = (
        REPORT_DIR /
        f"{Path(model_path).stem}_comparison_confusion_matrix.png"
    )

    plt.savefig(matrix_path, dpi=150)
    plt.close()

    print(f"Confusion matrix saved: {matrix_path}")

    # Save detailed classification report.
    report = classification_report(
        y_true,
        predictions,
        target_names=["bird", "drone"],
        output_dict=True,
        zero_division=0
    )

    report_path = (
        REPORT_DIR /
        f"{Path(model_path).stem}_comparison_report.json"
    )

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    return results


def main():

    parser = argparse.ArgumentParser(
        description="Compare Bird vs Drone classification models."
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "models/custom_cnn_best.keras",
            "models/custom_cnn_v2_best.keras",
            "models/mobilenetv2_best.keras"
        ]
    )

    args = parser.parse_args()

    REPORT_DIR.mkdir(exist_ok=True)

    print("Loading test dataset...")

    test_dataset = load_split("test")

    # Load test images and labels once.
    x_test = np.concatenate(
        [images.numpy() for images, _ in test_dataset],
        axis=0
    )

    y_true = np.concatenate(
        [labels.numpy().reshape(-1) for _, labels in test_dataset],
        axis=0
    ).astype(int)

    print(f"Test images: {len(x_test)}")
    print(f"Bird images: {np.sum(y_true == 0)}")
    print(f"Drone images: {np.sum(y_true == 1)}")

    results = []

    for model_path in args.models:

        if not Path(model_path).exists():
            print(f"\nSkipping missing model: {model_path}")
            continue

        result = evaluate_model(
            model_path,
            x_test,
            y_true
        )

        results.append(result)

    if not results:
        raise FileNotFoundError(
            "No trained models found."
        )

    # Save CSV comparison.
    csv_path = REPORT_DIR / "model_comparison.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    # Save JSON comparison.
    json_path = REPORT_DIR / "model_comparison.json"

    with open(json_path, "w") as file:
        json.dump(results, file, indent=4)

    print("\n========== FINAL MODEL COMPARISON ==========")

    for result in results:

        print(f"\nModel: {result['model']}")
        print(f"Resolution: {result['input_resolution']}")
        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"Precision: {result['precision_macro']:.4f}")
        print(f"Recall: {result['recall_macro']:.4f}")
        print(f"F1-score: {result['f1_macro']:.4f}")
        print(
            f"Inference time: "
            f"{result['test_inference_seconds']:.3f} seconds"
        )

    print("\nComparison files saved:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
