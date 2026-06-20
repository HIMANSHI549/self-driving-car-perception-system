# 🚗 RoadMind AI - Self-Driving Car Perception System

An end-to-end autonomous driving perception pipeline combining
Steering Angle Prediction, Lane Segmentation, and Object Detection
using Deep Learning and Computer Vision.

Built using TensorFlow, OpenCV, and YOLO11.

Computer vision pipeline for autonomous driving simulation using steering angle regression, lane segmentation, and object detection.

## Skills Demonstrated

- Deep Learning
- Computer Vision
- TensorFlow
- YOLO11
- OpenCV
- Object Detection
- Semantic Segmentation
- Regression Models
- Python
- Real-Time Inference
- Software Engineering

## Features

- **Steering prediction** — NVIDIA-style CNN trained on dashcam frames (`src/models/model.py`)
- **Lane segmentation** — YOLO11 lane model
- **Object detection** — YOLO11 segmentation model
- **Full simulator** — Runs all models together with a visual steering wheel overlay

## Dataset

### Steering Dataset

- Approximately 45,000 driving frames
- Labels stored in data.txt
- Steering values converted from degrees to radians

### Lane Segmentation Dataset

- Annotated lane masks
- Trained using YOLO11 segmentation

### Object Detection Dataset

- Road scene object annotations
- YOLO11 compatible format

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
## System Architecture

Input Dashcam Frame
        │
        ▼
 ┌───────────────────┐
 │ Steering CNN      │
 └───────────────────┘
        │
        ▼
 Steering Angle

        │

 ┌───────────────────┐
 │ YOLO11 Lane Seg   │
 └───────────────────┘
        │
        ▼
 Lane Masks

        │

 ┌───────────────────┐
 │ YOLO11 Object Seg │
 └───────────────────┘
        │
        ▼
 Detected Objects

        │
        ▼

Integrated Driving Visualization

## Models Used

### Steering Angle Regression

- NVIDIA End-to-End CNN Architecture
- Input Resolution: 200 × 66
- Output: Steering Angle (Radians)
- Framework: TensorFlow

### Lane Segmentation

- YOLO11 Segmentation Model
- Trained on custom lane dataset

### Object Detection

- YOLO11 Segmentation Model
- Detects road objects and obstacles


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
## Results

| Component | Result |
|------------|---------|
| Steering Prediction | Smooth steering estimation |
| Lane Segmentation | Accurate lane boundary extraction |
| Object Detection | Real-time obstacle identification |
| Simulator | Successful integrated pipeline |

## 🎥 Demo

The complete simulator performs:

- Real-time steering angle prediction
- Lane segmentation
- Object detection and segmentation
- Steering wheel visualization

Demo Video:

assets/SDC_video.mp4

## Tests

```bash
py -3.13 -m pytest tests/
```
## Challenges Addressed

- Real-time multi-model inference
- Steering angle smoothing
- Lane segmentation integration
- Object segmentation overlay
- Memory optimization for YOLO inference
- Synchronization of perception modules

## Future Work

- Traffic sign recognition
- Vehicle tracking
- Path planning
- Adaptive cruise control
- Autonomous braking
- Model quantization for edge deployment

## Requirements

- Python 3.8+
- TensorFlow
- OpenCV
- Ultralytics YOLO

## See `requirements.txt` for the full list.

## Author

Himanshi

B.Tech Communication & Computer Engineering
(Honors in AI & DS)


GitHub:
https://github.com/HIMANSHI549
