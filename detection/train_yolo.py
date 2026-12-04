
from pathlib import Path
from ultralytics import YOLO
import torch

def main():
    project_root = Path(__file__).resolve().parents[1]
    yaml_path = Path(__file__).with_name("data.yaml").resolve()

    torch.set_num_threads(4)

    print("Starting lightweight YOLOv8 training on CPU...")

    model = YOLO("yolov8n.pt")

    model.train(
        data=str(yaml_path),
        epochs=5,
        imgsz=320,
        batch=8,
        device="cpu",
        workers=0,
        patience=3,
        pretrained=True,
        optimizer="SGD",
        lr0=0.001,
        project=str(project_root / "runs" / "aerial_detection"),
        name="yolov8n_bird_drone_fast",
        exist_ok=True,
        save=True,
        plots=True,
        verbose=True,
        seed=42,
    )

    print("Training completed.")
    print(
        "Best weights:",
        project_root / "runs" / "aerial_detection" /
        "yolov8n_bird_drone_fast" / "weights" / "best.pt"
    )

if __name__ == "__main__":
    main()
