
from pathlib import Path

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image
from src.predict import predict_image


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"

YOLO_WEIGHTS = (
    ROOT_DIR
    / "runs"
    / "aerial_detection"
    / "yolov8n_bird_drone_fast"
    / "weights"
    / "best.pt"
)

CLASSIFICATION_MODELS = {
    "MobileNetV2 (Best Model)": MODEL_DIR / "mobilenetv2_best.keras",
    "Custom CNN V2": MODEL_DIR / "custom_cnn_v2_best.keras",
    "Custom CNN (Baseline)": MODEL_DIR / "custom_cnn_best.keras",
}


# --------------------------------------------------
# STREAMLIT PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Aerial Object AI",
    page_icon="🛸",
    layout="wide",
)

st.title("🛸 Aerial Object Classification & Detection")

st.markdown(
    """
    An AI-powered computer vision application that identifies
    **Birds and Drones** using image classification and object detection.
    """
)

st.caption(
    "Machine Learning | Deep Learning | CNN | MobileNetV2 | YOLOv8"
)

st.divider()


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_classifier(model_path):
    return tf.keras.models.load_model(model_path)


@st.cache_resource
def load_detector(model_path):
    from ultralytics import YOLO
    return YOLO(model_path)


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

def get_model_metrics():
    comparison_path = ROOT_DIR / "reports" / "model_comparison.csv"

    if comparison_path.exists():
        return pd.read_csv(comparison_path)

    return None


# --------------------------------------------------
# APPLICATION TABS
# --------------------------------------------------

tab_classify, tab_detect, tab_compare, tab_about = st.tabs(
    [
        "🖼️ Image Classification",
        "🎯 Object Detection",
        "📊 Model Comparison",
        "ℹ️ About Project",
    ]
)


# ==================================================
# TAB 1: IMAGE CLASSIFICATION
# ==================================================

with tab_classify:

    st.header("Bird vs Drone Classification")

    st.write(
        "Upload an aerial image and select a trained deep learning "
        "model to predict whether the image contains a bird or drone."
    )

    available_models = {
        name: path
        for name, path in CLASSIFICATION_MODELS.items()
        if path.exists()
    }

    if not available_models:

        st.warning(
            "No trained classification models found. "
            "Please train the classification models first."
        )

    else:

        selected_model_name = st.selectbox(
            "Select Classification Model",
            list(available_models.keys()),
        )

        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
            key="classification_upload",
        )

        if uploaded_file:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Aerial Image",
                use_container_width=True,
            )

            if st.button(
                "Classify Image",
                type="primary",
                key="classify_button",
            ):

                with st.spinner("Analyzing image..."):

                    model_path = available_models[selected_model_name]

                    model = load_classifier(str(model_path))

                    label, confidence, p_drone = predict_image(
                        model,
                        image,
                    )

                st.divider()

                st.subheader("Classification Result")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Predicted Class",
                        label.title(),
                    )

                with col2:
                    st.metric(
                        "Prediction Confidence",
                        f"{confidence * 100:.2f}%",
                    )

                bird_probability = (1 - p_drone) * 100
                drone_probability = p_drone * 100

                st.write("Class Probabilities")

                prob_col1, prob_col2 = st.columns(2)

                with prob_col1:
                    st.write(f"🐦 Bird: {bird_probability:.2f}%")
                    st.progress(float(bird_probability / 100))

                with prob_col2:
                    st.write(f"🛸 Drone: {drone_probability:.2f}%")
                    st.progress(float(drone_probability / 100))

                st.caption(f"Model used: {selected_model_name}")


# ==================================================
# TAB 2: OBJECT DETECTION
# ==================================================

with tab_detect:

    st.header("Bird and Drone Object Detection")

    st.write(
        "YOLOv8 detects and localizes birds and drones in aerial images "
        "using bounding boxes."
    )

    if not YOLO_WEIGHTS.exists():

        st.warning(
            "YOLOv8 trained weights were not found. "
            "Please check the detection training output."
        )

    else:

        detection_upload = st.file_uploader(
            "Upload an image for object detection",
            type=["jpg", "jpeg", "png"],
            key="detection_upload",
        )

        confidence_threshold = st.slider(
            "Detection Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
        )

        if detection_upload:

            original_image = Image.open(
                detection_upload
            ).convert("RGB")

            st.image(
                original_image,
                caption="Original Image",
                use_container_width=True,
            )

            if st.button(
                "Detect Objects",
                type="primary",
                key="detect_button",
            ):

                with st.spinner("Detecting objects using YOLOv8..."):

                    detector = load_detector(str(YOLO_WEIGHTS))

                    results = detector.predict(
                        source=np.array(original_image),
                        conf=confidence_threshold,
                        imgsz=320,
                        device="cpu",
                        verbose=False,
                    )

                result = results[0]

                annotated_image = result.plot()

                st.divider()

                st.subheader("Detection Results")

                st.image(
                    annotated_image[:, :, ::-1],
                    caption="YOLOv8 Object Detection",
                    use_container_width=True,
                )

                if result.boxes is not None and len(result.boxes) > 0:

                    detection_rows = []

                    for box in result.boxes:

                        class_id = int(box.cls.item())

                        detection_rows.append(
                            {
                                "Detected Object": result.names[class_id],
                                "Confidence": round(
                                    float(box.conf.item()) * 100,
                                    2,
                                ),
                                "X Center": round(
                                    float(box.xywh[0][0].item()), 2
                                ),
                                "Y Center": round(
                                    float(box.xywh[0][1].item()), 2
                                ),
                                "Width": round(
                                    float(box.xywh[0][2].item()), 2
                                ),
                                "Height": round(
                                    float(box.xywh[0][3].item()), 2
                                ),
                            }
                        )

                    detection_df = pd.DataFrame(detection_rows)

                    st.subheader("Detected Objects Details")

                    st.dataframe(
                        detection_df,
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.metric(
                        "Total Objects Detected",
                        len(detection_rows),
                    )

                    counts = (
                        detection_df["Detected Object"]
                        .value_counts()
                        .rename_axis("Class")
                        .reset_index(name="Count")
                    )

                    st.subheader("Object Count")

                    st.dataframe(
                        counts,
                        use_container_width=True,
                        hide_index=True,
                    )

                else:

                    st.warning(
                        "No objects detected above the selected "
                        "confidence threshold."
                    )


# ==================================================
# TAB 3: MODEL COMPARISON
# ==================================================

with tab_compare:

    st.header("Classification Model Performance")

    st.write(
        "Compare the performance of the three trained classification "
        "models using the held-out test dataset."
    )

    metrics_df = get_model_metrics()

    if metrics_df is not None:

        st.dataframe(
            metrics_df,
            use_container_width=True,
            hide_index=True,
        )

        if "accuracy" in metrics_df.columns:

            st.subheader("Model Accuracy")

            chart_data = metrics_df[
                ["model", "accuracy"]
            ].set_index("model")

            st.bar_chart(chart_data)

        st.caption(
            "Metrics are from the classification test-set comparison."
        )

    else:

        st.info(
            "Model comparison report not found. "
            "Run: python -m src.compare_models"
        )


# ==================================================
# TAB 4: ABOUT PROJECT
# ==================================================

with tab_about:

    st.header("About the Project")

    st.markdown(
        """
        ### Project Objective

        Develop an aerial image analysis system capable of
        distinguishing birds from drones.

        ### Classification Models

        - Custom Convolutional Neural Network (CNN)
        - Improved Custom CNN V2
        - MobileNetV2 with Transfer Learning

        ### Object Detection Model

        - YOLOv8 Nano

        ### Technologies Used

        - Python
        - TensorFlow / Keras
        - PyTorch
        - Ultralytics YOLOv8
        - OpenCV
        - NumPy
        - Pandas
        - Streamlit

        ### Computer Vision Tasks

        **Image Classification:** Predicts whether an image contains
        a bird or drone.

        **Object Detection:** Identifies objects and locates them
        using bounding boxes.

        ### Dataset

        The project uses separate training, validation and test
        datasets for classification and object detection.
        """
    )

    st.info(
        "This project is an educational computer vision prototype. "
        "Predictions should not be used as the sole basis for "
        "operational, safety or security decisions."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Aerial Object Classification & Detection | "
    "Deep Learning and Computer Vision Project"
)
