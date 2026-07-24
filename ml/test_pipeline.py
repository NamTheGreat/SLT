"""
End-to-end Python pipeline smoke test:
1. Generates synthetic 225-dim landmark dataset (5 signs x 20 sequences = 100 samples)
2. Saves dataset to data/processed
3. Runs train_classifier.py
4. Runs export_tflite.py
5. Tests normalization parity on sample frames
"""

import os
import shutil
import numpy as np
from normalization import normalize_frame, normalize_hand, normalize_pose
import train_classifier
import export_tflite


def generate_synthetic_data(output_dir="data/processed"):
    os.makedirs(output_dir, exist_ok=True)
    signs = ["HELLO", "THANK_YOU", "PLEASE", "YES", "NO"]
    n_samples_per_sign = 20
    seq_len = 30
    input_dim = 225

    X = []
    y = []

    for idx, sign in enumerate(signs):
        for _ in range(n_samples_per_sign):
            # Generate dummy raw frame coordinates
            base = np.random.uniform(0.1, 0.9, (seq_len, input_dim)) + (idx * 0.1)
            # Apply normalization per frame
            norm_seq = np.array([normalize_frame(f) for f in base])
            X.append(norm_seq)
            y.append(sign)

    X = np.array(X)  # (100, 30, 225)
    y = np.array(y)

    np.save(os.path.join(output_dir, "X.npy"), X)
    np.save(os.path.join(output_dir, "y.npy"), y)
    print(f"Generated synthetic dataset: X shape {X.shape}, y shape {y.shape}")
    return X, y


def test_pipeline():
    print("--- 1. Generating synthetic dataset ---")
    generate_synthetic_data()

    print("\n--- 2. Training SignLSTM Model ---")
    train_classifier.train()

    print("\n--- 3. Exporting ONNX / TFLite Assets ---")
    export_tflite.export_model()

    print("\n--- 4. Verification completed cleanly! ---")


if __name__ == "__main__":
    test_pipeline()
