from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sample_image():
    image_path = PROJECT_ROOT / "data" / "driving_dataset" / "0.jpg"
    image = cv2.imread(str(image_path))
    if image is None:
        pytest.skip("Sample driving image not found")
    return image


def test_dataset_labels_exist():
    labels_path = PROJECT_ROOT / "data" / "driving_dataset" / "data.txt"
    assert labels_path.exists()
    lines = labels_path.read_text().strip().splitlines()
    assert len(lines) > 0


def test_yolo_models_exist():
    lane_model = (
        PROJECT_ROOT
        / "saved_models"
        / "lane_segmentation_model"
        / "best_yolo11_lane_segmentation.pt"
    )
    object_model = (
        PROJECT_ROOT
        / "saved_models"
        / "object_detection_model"
        / "yolo11s-seg.pt"
    )
    assert lane_model.exists()
    assert object_model.exists()


def test_segmentation_process(sample_image):
    from inference.run_segmentation_obj_det import SegmentationAndDetection

    processor = SegmentationAndDetection(
        str(
            PROJECT_ROOT
            / "saved_models"
            / "lane_segmentation_model"
            / "best_yolo11_lane_segmentation.pt"
        ),
        str(
            PROJECT_ROOT
            / "saved_models"
            / "object_detection_model"
            / "yolo11s-seg.pt"
        ),
    )
    output = processor.process(sample_image)
    assert output.shape == sample_image.shape


def test_steering_preprocess_shape(sample_image):
    resized = cv2.resize(sample_image[-150:], (200, 66)) / 255.0
    assert resized.shape == (66, 200, 3)
    assert np.max(resized) <= 1.0


def test_steering_prediction(sample_image):
    checkpoint = PROJECT_ROOT / "saved_models" / "regression_model" / "model.ckpt.meta"
    if not checkpoint.exists():
        pytest.skip("Steering checkpoint not trained yet")

    from inference.run_steering_angle_prediction import SteeringAnglePredictor

    predictor = SteeringAnglePredictor(
        str(PROJECT_ROOT / "saved_models" / "regression_model" / "model.ckpt")
    )
    image = cv2.resize(sample_image[-150:], (200, 66)) / 255.0
    angle = predictor.predict_angle(image)
    assert isinstance(angle, float)
    assert -180.0 <= angle <= 180.0
