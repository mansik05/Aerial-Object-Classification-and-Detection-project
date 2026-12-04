import json
from pathlib import Path
import matplotlib.pyplot as plt
from .config import REPORT_DIR

def main():
    REPORT_DIR.mkdir(exist_ok=True)
    for history_file in REPORT_DIR.glob("*_history.json"):
        history = json.loads(history_file.read_text(encoding="utf-8"))
        for metric in ("accuracy", "loss"):
            if metric not in history:
                continue
            plt.figure(figsize=(7, 4))
            plt.plot(history[metric], label=f"train_{metric}")
            val_key = f"val_{metric}"
            if val_key in history:
                plt.plot(history[val_key], label=val_key)
            plt.xlabel("Epoch")
            plt.ylabel(metric.title())
            plt.title(f"{history_file.stem}: {metric.title()}")
            plt.legend()
            plt.tight_layout()
            out = REPORT_DIR / f"{history_file.stem}_{metric}.png"
            plt.savefig(out, dpi=150)
            plt.close()
            print(f"Saved {out}")

if __name__ == "__main__":
    main()
