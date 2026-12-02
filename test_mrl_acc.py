"""Spot-check a trained model on a few open and closed MRL eye images."""

import argparse
import glob
import os

import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_image(path):
    img = Image.open(path).convert("RGB").resize((64, 64))
    return np.array(img, dtype=np.float32) / 255.0


def evaluate(model, files, label, name):
    print(f"\n=== {len(files)} {name.upper()} EYES ===")
    if not files:
        print("  No images found.")
        return
    preds = model.predict(np.stack([load_image(p) for p in files]), verbose=0)
    correct = 0
    for path, pred in zip(files, preds):
        ok = int(np.argmax(pred)) == label
        correct += ok
        print(f"  {os.path.basename(path)} -> P(Closed)={pred[0]:.3f}, "
              f"P(Open)={pred[1]:.3f} | {'OK' if ok else 'WRONG'}")
    print(f"{name} accuracy: {correct}/{len(files)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.path.join(
        BASE_DIR, "models", "driver_drowsiness_custom_full85k.keras"))
    parser.add_argument("--data", default=os.path.join(BASE_DIR, "dataset_mrl"))
    parser.add_argument("--samples", type=int, default=10, help="Images per class")
    args = parser.parse_args()

    import tensorflow as tf
    model = tf.keras.models.load_model(args.model)

    # MRL format: s0001_00001_0_0_0_0_0_01.png -> parts[4] is eye state
    files = sorted(glob.glob(os.path.join(args.data, "**", "*.png"), recursive=True))
    for label, name in ((0, "Closed"), (1, "Open")):
        matching = [p for p in files if os.path.basename(p).split("_")[4:5] == [str(label)]]
        evaluate(model, matching[:args.samples], label, name)


if __name__ == "__main__":
    main()
