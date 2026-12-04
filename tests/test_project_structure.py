from pathlib import Path

def test_core_files_exist():
    root = Path(__file__).resolve().parents[1]
    for relative in ["app.py", "requirements.txt", "README.md", "src/train_cnn.py",
                     "src/train_mobilenet.py", "src/evaluate.py", "detection/data.yaml"]:
        assert (root / relative).exists(), relative
