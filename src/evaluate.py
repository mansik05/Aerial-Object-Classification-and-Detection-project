import argparse, json, time
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from .config import MODEL_DIR, REPORT_DIR
from .data_utils import load_split

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/mobilenetv2_best.keras")
    args = parser.parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Train a model first.")
    REPORT_DIR.mkdir(exist_ok=True)
    ds = load_split("test")
    model = tf.keras.models.load_model(model_path)
    y_true, y_prob = [], []
    for images, labels in ds:
        probs = model.predict(images, verbose=0).reshape(-1)
        y_prob.extend(probs.tolist())
        y_true.extend(labels.numpy().reshape(-1).astype(int).tolist())
    y_pred = (np.array(y_prob) >= 0.5).astype(int)
    report = classification_report(y_true, y_pred, target_names=["bird", "drone"], output_dict=True, zero_division=0)
    report["accuracy"] = accuracy_score(y_true, y_pred)
    with open(REPORT_DIR / f"{model_path.stem}_classification_report.json", "w") as f:
        json.dump(report, f, indent=2)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["bird", "drone"], yticklabels=["bird", "drone"])
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(f"Confusion Matrix - {model_path.stem}")
    plt.tight_layout()
    out = REPORT_DIR / f"{model_path.stem}_confusion_matrix.png"
    plt.savefig(out, dpi=160)
    print(json.dumps(report, indent=2))
    print(f"Confusion matrix saved to {out}")

if __name__ == "__main__":
    main()
