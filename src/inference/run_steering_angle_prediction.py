import tensorflow.compat.v1 as tf
import cv2
import numpy as np
from models import model

tf.disable_v2_behavior()


class SteeringAnglePredictor:
    def __init__(self, model_path):
        self.sess = tf.InteractiveSession()

        saver = tf.train.Saver()
        saver.restore(self.sess, model_path)

    def predict_angle(self, image):
        return float(
            model.y.eval(
                feed_dict={
                    model.x: [image],
                    model.keep_prob: 1.0
                }
            )[0][0] * 180.0 / np.pi
        )


def main():
    predictor = SteeringAnglePredictor(
        "saved_models/regression_model/model.ckpt"
    )

    image = cv2.imread("data/driving_dataset/0.jpg")
    if image is None:
        raise FileNotFoundError("data/driving_dataset/0.jpg not found")

    image = cv2.resize(image[-150:], (200, 66)) / 255.0
    angle = predictor.predict_angle(image)
    print(f"Predicted Steering Angle: {angle:.2f}°")


if __name__ == "__main__":
    main()