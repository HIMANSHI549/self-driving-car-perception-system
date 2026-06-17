import cv2
import numpy as np
from ultralytics import YOLO
import colorsys


class SegmentationAndDetection:

    def __init__(
        self,
        lane_model_path,
        object_model_path
    ):

        self.lane_model = YOLO(
            lane_model_path
        )

        self.object_model = YOLO(
            object_model_path
        )

        self.colors = self.generate_colors(
            len(self.object_model.names)
        )

    @staticmethod
    def generate_colors(num_classes):

        colors = []

        for i in range(num_classes):

            rgb = colorsys.hsv_to_rgb(
                i / num_classes,
                0.9,
                0.9
            )

            colors.append(
                tuple(
                    int(x * 255)
                    for x in rgb
                )
            )

        return colors

    def process(self, image):

        overlay = image.copy()

        lane_results = self.lane_model.predict(
            image,
            conf=0.5
        )

        object_results = self.object_model.predict(
            image,
            conf=0.5
        )

        for result in lane_results:

            if result.masks is None:
                continue

            for mask in result.masks.xy:

                pts = np.int32([mask])

                cv2.fillPoly(
                    overlay,
                    pts,
                    (144, 238, 144)
                )

        for result in object_results:

            if result.masks is None:
                continue

            for mask, box in zip(
                result.masks.xy,
                result.boxes
            ):

                class_id = int(box.cls[0])

                color = self.colors[class_id]

                pts = np.int32([mask])

                cv2.fillPoly(
                    overlay,
                    pts,
                    color
                )

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                cv2.rectangle(
                    overlay,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

        return cv2.addWeighted(
            overlay,
            0.5,
            image,
            0.5,
            0
        )


def main():
    processor = SegmentationAndDetection(
        "saved_models/lane_segmentation_model/best_yolo11_lane_segmentation.pt",
        "saved_models/object_detection_model/yolo11s-seg.pt",
    )

    image = cv2.imread("data/driving_dataset/0.jpg")
    if image is None:
        raise FileNotFoundError("data/driving_dataset/0.jpg not found")

    output = processor.process(image)
    cv2.imshow("Segmentation + Detection", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()