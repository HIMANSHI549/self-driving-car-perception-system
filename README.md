# Self-Driving Car Project

Computer vision pipeline for autonomous driving simulation using steering angle regression, lane segmentation, and object detection.

## Features

- **Steering prediction** — NVIDIA-style CNN trained on dashcam frames (`src/models/model.py`)
- **Lane segmentation** — YOLO11 lane model
- **Object detection** — YOLO11 segmentation model
- **Full simulator** — Runs all models together with a visual steering wheel overlay

## Project Structure

```
SDC_Project/
├── src/
│   ├── models/              # Steering CNN architecture
│   └── inference/           # Inference and simulator scripts
├── data/
│   ├── driving_dataset/     # Frames + data.txt labels
│   └── steering_wheel_image.png
├── saved_models/
│   ├── regression_model/
│   ├── lane_segmentation_model/
│   └── object_detection_model/
├── model_training/
│   ├── train_steering_regression/
│   └── train_lane_detection/
└── tests/
```

## Setup

Use **Python 3.13** (TensorFlow is installed there). From the project root:

```bash
py -3.13 -m venv .venv
.venv\Scripts\activate
py -3.13 -m pip install -e .
```

## Train Steering Model

Labels in `data/driving_dataset/data.txt` are in degrees. Training converts them to radians for the CNN.

Quick training run (subset of data):

```bash
py -3.13 model_training/train_steering_regression/train_steering_model.py --epochs 3 --max-samples 2000
```

Full training:

```bash
py -3.13 model_training/train_steering_regression/train_steering_model.py --epochs 10 --batch-size 64
```

Checkpoint is saved to `saved_models/regression_model/model.ckpt`.

## Run Inference

Steering only:

```bash
py -3.13 src/inference/run_steering_angle_prediction.py
```

Segmentation + object detection:

```bash
py -3.13 src/inference/run_segmentation_obj_det.py
```

Full simulator (press `q` to quit):

```bash
py -3.13 src/inference/run_fsd_inference.py
```

Or use installed console scripts after `pip install -e .`:

```bash
run_steering
run_segmentation
run_fsd_inference
```

## Tests

```bash
py -3.13 -m pytest tests/
```

## Requirements

- Python 3.8+
- TensorFlow
- OpenCV
- Ultralytics YOLO

## See `requirements.txt` for the full list.
