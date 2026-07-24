"""
Extracts 225-dim landmarks per frame, normalizes, saves training tensors.
Uses shared normalization module.
"""
from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
import mediapipe as mp
from tqdm import tqdm

from normalization import normalize_frame

mp_holistic = mp.solutions.holistic


def extract_sequence(video_path: Path, seq_len: int = 30) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    raw_frames = []

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        while len(raw_frames) < seq_len:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            # Pose: 33 x 3
            pose = np.zeros(99)
            if results.pose_landmarks:
                pose = np.array([[lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark]).flatten()

            # Hands: 21 x 3 each
            left = np.zeros(63)
            right = np.zeros(63)
            if results.left_hand_landmarks:
                left = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]).flatten()
            if results.right_hand_landmarks:
                right = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]).flatten()

            raw_frames.append(np.concatenate([pose, left, right]))  # (225,)

    cap.release()

    if len(raw_frames) == 0:
        return None

    # Pad short videos by repeating last frame
    while len(raw_frames) < seq_len:
        raw_frames.append(raw_frames[-1].copy())

    raw_seq = np.array(raw_frames[:seq_len])  # (30, 225)

    # Normalize every frame using shared module
    normalized = np.array([normalize_frame(f) for f in raw_seq])
    return normalized


def build_dataset(raw_dir: Path, output_dir: Path, seq_len: int = 30):
    output_dir.mkdir(parents=True, exist_ok=True)
    X, y = [], []

    for sign_dir in sorted(raw_dir.iterdir()):
        if not sign_dir.is_dir():
            continue
        label = sign_dir.name
        print(f"Processing '{label}'...")

        for vid_path in tqdm(list(sign_dir.glob("*.mp4")) + list(sign_dir.glob("*.npy"))):
            if vid_path.suffix == ".npy":
                # Already extracted raw frames
                raw_seq = np.load(vid_path)
                if raw_seq.shape[0] < seq_len:
                    continue
                seq = np.array([normalize_frame(f) for f in raw_seq[:seq_len]])
            else:
                seq = extract_sequence(vid_path, seq_len)
                if seq is None:
                    continue

            X.append(seq)
            y.append(label)

    if len(X) == 0:
        print("No valid sequences found in raw_dir.")
        return None, None

    X = np.array(X)  # (N, 30, 225)
    y = np.array(y)

    np.save(output_dir / "X.npy", X)
    np.save(output_dir / "y.npy", y)
    print(f"Saved {len(X)} samples to {output_dir}")
    return X, y


if __name__ == "__main__":
    build_dataset(Path("data/raw"), Path("data/processed"))
