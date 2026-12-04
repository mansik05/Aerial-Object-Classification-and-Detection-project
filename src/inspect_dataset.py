import argparse
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/classification")
    args = parser.parse_args()
    root = Path(args.data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    total = 0
    for split in ("train", "valid", "test"):
        print(f"\n{split.upper()}")
        for cls in ("bird", "drone"):
            folder = root / split / cls
            count = sum(1 for p in folder.rglob("*") if p.suffix.lower() in extensions) if folder.exists() else 0
            total += count
            print(f"  {cls}: {count}")
    print(f"\nTotal images found: {total}")
    # Display a small sample grid from training data.
    samples = []

    for cls in ("bird", "drone"):
     folder = root / "train" / cls

    if folder.exists():
        class_samples = [
            (p, cls)
            for p in folder.rglob("*")
            if p.suffix.lower() in extensions
        ]

        samples.extend(class_samples[:4])

if __name__ == "__main__":
    main()
