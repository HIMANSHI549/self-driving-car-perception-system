import concurrent.futures
import colorsys
import time
from typing import List, Tuple
import gc
import psutil
import torch

import cv2
import numpy as np
import tensorflow.compat.v1 as tf
from ultralytics import YOLO

from models import model

tf.disable_v2_behavior()


class SteeringAnglePredictor:
    def __init__(self, model_path: str):
        self.sess = tf.InteractiveSession()
        self.saver = tf.train.Saver()
        self.saver.restore(self.sess, model_path)

    def predict_angle(self, image) -> float:
        image = np.asarray(image, dtype=np.float32)

        print("Input shape:", image.shape)

        prediction = self.sess.run(
            model.y,
            feed_dict={
                model.x: [image],
                model.keep_prob: 1.0
            }
        )

        radians = prediction[0][0]
        return float(radians * 180.0 / np.pi)


class ImageSegmentation:
    def __init__(self, lane_model_path: str, object_model_path: str):
        self.lane_model = YOLO(lane_model_path)
        self.object_model = YOLO(object_model_path)
        self.colors = self._generate_colors(len(self.object_model.names))

    @staticmethod
    def _generate_colors(num_classes: int) -> List[Tuple[int, int, int]]:
        colors = []
        for i in range(num_classes):
            hue = i / num_classes
            rgb = colorsys.hsv_to_rgb(hue, 0.9, 0.9)
            colors.append(tuple(int(x * 255) for x in rgb))
        return colors

    def process(self, img: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        overlay = img.copy()

        lane_results = self.lane_model.predict(
            img,
            conf=0.5,
            verbose=False
        )

        object_results = self.object_model.predict(
            img,
            conf=0.5,
            verbose=False
        )

        self._draw_lane_overlay(overlay, lane_results)
        self._draw_object_overlay(overlay, object_results)

        output = cv2.addWeighted(
            overlay,
            alpha,
            img,
            1 - alpha,
            0
        )

        del lane_results
        del object_results

        return output
    def _draw_lane_overlay(self, overlay: np.ndarray, lane_results):
        for result in lane_results:
            if result.masks is None:
                continue
            for mask in result.masks.xy:
                points = np.int32([mask])
                cv2.fillPoly(overlay, points, (144, 238, 144))

    def _draw_object_overlay(self, overlay: np.ndarray, object_results):
        for result in object_results:
            if result.masks is None:
                continue
            for mask, box in zip(result.masks.xy, result.boxes):
                class_id = int(box.cls[0])
                color = self.colors[class_id]
                points = np.int32([mask])
                cv2.fillPoly(overlay, points, color)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                label = f"{self.object_model.names[class_id]}: {box.conf[0]:.2f}"
                (label_w, _), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
                )
                cv2.rectangle(overlay, (x1, y1 - 20), (x1 + label_w, y1), color, -1)
                cv2.putText(
                    overlay, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
                )


class SelfDrivingCarSimulator:
    def __init__(
        self,
        steering_model: SteeringAnglePredictor,
        segmentation_model: ImageSegmentation,
        data_path: str,
        img_path: str,
    ):
        self.steering_model = steering_model
        self.segmentation_model = segmentation_model
        self.data_path = data_path
        self.img = cv2.imread(img_path, 0)
        if self.img is None:
            raise FileNotFoundError(f"Steering wheel image not found: {img_path}")
        self.smoothed_angle = 0.0
        self.rows, self.cols = self.img.shape[:2]

    def start_simulation(self, frame_interval: float = 1 / 30):

        process = psutil.Process()

        i = 0

        while True:

            start_time = time.time()

            full_image = cv2.imread(
                f"{self.data_path}/{i}.jpg"
            )

            if full_image is None:
                print(
                    f"Image {self.data_path}/{i}.jpg not found, ending simulation"
                )
                break

            resized_image = (
                cv2.resize(full_image[-150:], (200, 66))
                .astype(np.float32)
                / 255.0
            )

            try:

                degrees = self.steering_model.predict_angle(
                    resized_image
                )

                segmented_image = self.segmentation_model.process(
                    full_image
                )

            except Exception as e:
                print(f"Error at frame {i}: {e}")
                break

            self._update_display(
                degrees,
                segmented_image,
                full_image
            )

            if i % 50 == 0:

                ram_mb = (
                    process.memory_info().rss
                    / 1024
                    / 1024
                )

                print(
                    f"Frame {i} | RAM Usage: {ram_mb:.2f} MB"
                )

            if i % 100 == 0:

                gc.collect()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            del resized_image
            del segmented_image
            del full_image

            i += 1

            elapsed = time.time() - start_time

            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cv2.destroyAllWindows()

    def _update_display(self, degrees, segmented_image, full_image):
        print(f"Predicted steering angle: {degrees:.2f} degrees")

        delta = degrees - self.smoothed_angle

        if abs(delta) > 1e-6:
            self.smoothed_angle += (
                0.2 * pow(abs(delta), 2.0 / 3.0) * delta / abs(delta)
            )

        display_angle = (self.smoothed_angle - 10) * 4

        M = cv2.getRotationMatrix2D(
            (self.cols / 2, self.rows / 2),
            display_angle,
            1
        )

        dst = cv2.warpAffine(
            self.img,
            M,
            (self.cols, self.rows)
        )
        cv2.imshow("Original Frame", full_image)
        cv2.imshow("segmented frame", segmented_image)
        cv2.imshow("steering wheel", dst)


def main():
    steering_predictor = SteeringAnglePredictor(
        "saved_models/regression_model/model.ckpt"
    )
    image_segmentation = ImageSegmentation(
        "saved_models/lane_segmentation_model/best_yolo11_lane_segmentation.pt",
        "saved_models/object_detection_model/yolo11s-seg.pt",
    )
    simulator = SelfDrivingCarSimulator(
        steering_predictor,
        image_segmentation,
        "data/driving_dataset",
        "data/steering_wheel_image.png",
    )
    simulator.start_simulation()


if __name__ == "__main__":
    main()
