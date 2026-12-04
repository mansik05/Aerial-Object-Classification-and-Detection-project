# Aerial Object Classification & Detection

An end-to-end computer vision project that classifies aerial images as **Bird** or **Drone** and detects their locations using deep learning.

The project combines custom Convolutional Neural Networks (CNNs), MobileNetV2 transfer learning, YOLOv8 object detection and an interactive Streamlit application.

---

## 1. Project Overview

### Problem Statement

Birds and drones can appear similar in aerial images. This project explores deep-learning techniques to distinguish between these two classes and identify their locations within images.

### Objectives

- Develop a binary image classification system for Bird vs Drone.
- Train and compare multiple deep-learning classification models.
- Implement transfer learning using MobileNetV2.
- Develop an object detection model using YOLOv8.
- Evaluate model performance using standard classification and object detection metrics.
- Build an interactive application for image classification and object detection.

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | Classification models |
| MobileNetV2 | Transfer learning |
| CNN | Image classification |
| YOLOv8 | Object detection |
| OpenCV | Image processing |
| NumPy / Pandas | Data processing |
| Scikit-learn | Model evaluation |
| Matplotlib / Seaborn | Visualization |
| Streamlit | Interactive web application |
| PyYAML | YOLO dataset configuration |
| Pytest | Project testing |

## 3. Dataset

The project uses two datasets: one for image classification and another for object detection.

### 3.1 Classification Dataset

Images are organized into Bird and Drone categories.

| Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Testing | 121 | 94 | 215 |
| **Total** | **1,752** | **1,567** | **3,319** |

Directory structure:

```text
data/classification/
├── train/
│   ├── bird/
│   └── drone/
├── valid/
│   ├── bird/
│   └── drone/
└── test/
    ├── bird/
    └── drone/
```

### 3.2 Object Detection Dataset

The YOLO dataset contains images and corresponding text annotation files.

| Split | Images | Labels |
|---|---:|---:|
| Training | 2,728 | 2,728 |
| Validation | 448 | 448 |
| Testing | 224 | 224 |
| **Total** | **3,400** | **3,400** |

YOLO annotation format:

```text
class_id x_center y_center width height
```

Class mapping:

- Class 0: Bird
- Class 1: Drone

Coordinates are normalized relative to image dimensions. Empty annotation files represent background images without labeled objects.

The detection dataset configuration is maintained in `detection/data.yaml`.

## 4. Model Development

### 4.1 Custom CNN

A convolutional neural network developed from scratch to classify images into Bird and Drone categories.

The initial model serves as a baseline for comparison.

### 4.2 Custom CNN V2

An improved CNN architecture incorporating:
- Lightweight convolutional layers.
- Regularization.
- Class weighting.
- Adam optimizer.
- Early stopping.

This model improves upon the initial CNN baseline.

### 4.3 MobileNetV2

A transfer-learning approach using MobileNetV2 pretrained on ImageNet.

The pretrained convolutional base is used for feature extraction, followed by fine-tuning and a custom classification head.

MobileNetV2 achieved the best classification performance among the three evaluated models.

### 4.4 YOLOv8 Nano

YOLOv8 Nano is trained to detect Bird and Drone objects in aerial images.

The model produces:
- Predicted object class.
- Bounding box coordinates.
- Detection confidence.
- Annotated output images.

The CPU-optimized training configuration used 320-pixel image size and 5 epochs.

## 5. Classification Results

All classification results below are based on the held-out test dataset containing 215 images.

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Custom CNN | 56.28% | 28.14% | 50.00% | 36.01% |
| Custom CNN V2 | 80.93% | 82.24% | 79.38% | 79.93% |
| **MobileNetV2** | **98.14%** | **98.11%** | **98.11%** | **98.11%** |

### Classification Conclusion

MobileNetV2 achieved the highest test accuracy of 98.14% and macro F1-score of 98.11%.

It is selected as the best-performing classification model for the Streamlit application.

The results are specific to the available test dataset and do not guarantee equivalent performance on unseen real-world images.

## 6. YOLOv8 Object Detection Results

The trained YOLOv8 Nano model was evaluated on the separate detection test dataset.

### Test Results

| Metric | Result |
|---|---:|
| Precision | 81.99% |
| Recall | 76.62% |
| mAP@50 | 80.87% |
| mAP@50-95 | 52.29% |
| Inference time | 31.7 ms/image |

### Class-wise Results

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| Bird | 79.50% | 65.74% | 73.32% | 50.09% |
| Drone | 84.47% | 87.50% | 88.42% | 54.48% |

### Detection Conclusion

The trained detector achieved an overall mAP@50 of 80.87%.

Drone detection recall was higher than bird detection recall. This indicates that bird detection remains an area for improvement.

## 7. Project Architecture

```text
Aerial Object Classification & Detection
│
├── app.py
│
├── data/
│   ├── classification/
│   │   ├── train/
│   │   ├── valid/
│   │   └── test/
│   │
│   └── detection/
│       ├── train/
│       ├── valid/
│       └── test/
│
├── src/
│   ├── config.py
│   ├── data_utils.py
│   ├── inspect_dataset.py
│   ├── train_cnn.py
│   ├── train_cnn_v2.py
│   ├── train_mobilenet.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── compare_models.py
│   └── plot_history.py
│
├── detection/
│   ├── data.yaml
│   ├── train_yolo.py
│   └── predict_yolo.py
│
├── models/
│   ├── custom_cnn_best.keras
│   ├── custom_cnn_baseline.keras
│   ├── custom_cnn_v2_best.keras
│   └── mobilenetv2_best.keras
│
├── runs/
│   ├── aerial_detection/
│   ├── evaluation/
│   └── predictions/
│
├── reports/
│   ├── model_comparison.csv
│   ├── model_comparison.json
│   └── confusion matrices and evaluation reports
│
├── tests/
│   └── test_project_structure.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 8. Installation and Setup

### Prerequisites

- Python 3.12 (tested environment)
- pip
- Windows, macOS or Linux
- CPU or compatible GPU

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd aerial-object-classification-detection
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

## 9. Running the Project

### Dataset Inspection

```bash
python -m src.inspect_dataset --data-dir data/classification
```

### Train Classification Models

Custom CNN:

```bash
python -m src.train_cnn
```

Improved CNN:

```bash
python -m src.train_cnn_v2
```

MobileNetV2:

```bash
python -m src.train_mobilenet
```

### Evaluate and Compare Models

```bash
python -m src.evaluate