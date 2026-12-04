
import argparse
from pathlib import Path
from ultralytics import YOLO


def evaluate_model(model, project_root):
    """Evaluate the trained model on the held-out test dataset."""

    yaml_path = project_root / "detection" / "data.yaml"

    print("\nStarting YOLOv8 test evaluation...")
    print(f"Dataset configuration: {yaml_path}")

    metrics = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=320,
        batch=8,
        device="cpu",
        workers=0,
        plots=True,
        project=str(project_root / "runs" / "evaluation"),
        name="yolov8n_test",
        exist_ok=True,
        verbose=True,
    )

    print("\n========== TEST RESULTS ==========")
    print(f"Precision:   {metrics.box.mp:.4f}")
    print(f"Recall:      {metrics.box.mr:.4f}")
    print(f"mAP@50:      {metrics.box.map50:.4f}")
    print(f"mAP@50-95:   {metrics.box.map:.4f}")

    print("\nClass-wise results:")
    for class_id, class_name in metrics.names.items():
        print(f"\n{class_name}")
        print(f"  Precision: {metrics.box.p[class_id]:.4f}")
        print(f"  Recall:    {metrics.box.r[class_id]:.4f}")
        print(f"  mAP@50:    {metrics.box.ap50[class_id]:.4f}")
        print(f"  mAP@50-95: {metrics.box.ap[class_id]:.4f}")

    print("\nEvaluation completed.")
    print(
        "Reports and plots saved in:",
        project_root / "runs" / "evaluation" / "yolov8n_test"
    )


def predict_images(model, source, project_root, confidence):
    """Run object detection on a supplied image, folder or video."""

    print(f"\nRunning predictions on: {source}")

    model.predict(
        source=source,
        conf=confidence,
        imgsz=320,
        device="cpu",
        save=True,
        project=str(project_root / "runs" / "predictions"),
        name="yolov8n_bird_drone",
        exist_ok=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Bird and Drone YOLOv8 evaluation and prediction"
    )

    parser.add_argument(
        "--weights",
        default="runs/aerial_detection/yolov8n_bird_drone_fast/weights/best.pt"
    )

    parser.add_argument(
        "--source",
        default=None,
        help="Optional image path, folder or video path for prediction"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Run prediction without test evaluation"
    )

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    weights_path = project_root / args.weights

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Trained weights not found: {weights_path}"
        )

    model = YOLO(str(weights_path))

    if not args.predict_only:
        evaluate_model(model, project_root)

    if args.source:
        predict_images(
            model,
            args.source,
            project_root,
            args.conf
        )


if __name__ == "__main__":
    main()
