"""Train the NVIDIA-style steering angle regression CNN."""

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import tensorflow.compat.v1 as tf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from models import model

tf.disable_v2_behavior()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "driving_dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "saved_models" / "regression_model"


def load_dataset(data_dir: Path, labels_file: str = "data.txt"):
    labels_path = data_dir / labels_file
    samples = []
    with labels_path.open() as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            filename, angle_degrees = parts
            image_path = data_dir / filename
            if image_path.exists():
                samples.append((str(image_path), float(angle_degrees)))
    return samples


def preprocess_image(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    cropped = image[-150:]
    resized = cv2.resize(cropped, (200, 66))
    return resized / 255.0


def build_batch(batch_samples):
    images = []
    angles = []
    for image_path, angle_degrees in batch_samples:
        images.append(preprocess_image(image_path))
        angles.append([angle_degrees * np.pi / 180.0])
    return np.array(images, dtype=np.float32), np.array(angles, dtype=np.float32)


def train(
    data_dir: Path,
    output_dir: Path,
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 1e-4,
    val_split: float = 0.2,
    max_samples: Optional[int] = None,
    seed: int = 42,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = load_dataset(data_dir)
    if max_samples is not None:
        random.seed(seed)
        random.shuffle(samples)
        samples = samples[:max_samples]

    if not samples:
        raise RuntimeError(f"No training samples found in {data_dir}")

    split_index = int(len(samples) * (1 - val_split))
    train_samples = samples[:split_index]
    val_samples = samples[split_index:]

    print(f"Training samples: {len(train_samples)}")
    print(f"Validation samples: {len(val_samples)}")

    train_step = tf.train.AdamOptimizer(learning_rate).minimize(
        tf.reduce_mean(tf.square(model.y - model.y_))
    )

    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        saver = tf.train.Saver()

        for epoch in range(1, epochs + 1):
            random.shuffle(train_samples)
            train_losses = []

            for start in range(0, len(train_samples), batch_size):
                batch = train_samples[start : start + batch_size]
                images, angles = build_batch(batch)
                _, loss = sess.run(
                    [train_step, tf.reduce_mean(tf.square(model.y - model.y_))],
                    feed_dict={
                        model.x: images,
                        model.y_: angles,
                        model.keep_prob: 0.5,
                    },
                )
                train_losses.append(loss)

            val_losses = []
            for start in range(0, len(val_samples), batch_size):
                batch = val_samples[start : start + batch_size]
                if not batch:
                    continue
                images, angles = build_batch(batch)
                loss = sess.run(
                    tf.reduce_mean(tf.square(model.y - model.y_)),
                    feed_dict={
                        model.x: images,
                        model.y_: angles,
                        model.keep_prob: 1.0,
                    },
                )
                val_losses.append(loss)

            print(
                f"Epoch {epoch}/{epochs} "
                f"- train loss: {np.mean(train_losses):.6f} "
                f"- val loss: {np.mean(val_losses):.6f}"
            )

        checkpoint_path = str(output_dir / "model.ckpt")
        saver.save(sess, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train steering angle regression model")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on training data for faster runs",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.chdir(PROJECT_ROOT)
    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        val_split=args.val_split,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
