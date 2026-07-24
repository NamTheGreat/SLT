"""
Shared landmark normalization module.
Input frame dimension: 225
- Pose: indices 0..98 (33 points x 3) -> relative to hip center, scaled by shoulder width
- Left Hand: indices 99..161 (21 points x 3) -> relative to wrist, scale-invariant
- Right Hand: indices 162..224 (21 points x 3) -> relative to wrist, scale-invariant
"""

import numpy as np


def normalize_hand(hand_21x3: np.ndarray) -> np.ndarray:
    """Hand relative to wrist (idx 0), scale-invariant."""
    if hand_21x3.shape != (21, 3):
        hand_21x3 = hand_21x3.reshape(21, 3)
    wrist = hand_21x3[0].copy()
    centered = hand_21x3 - wrist
    scale = np.linalg.norm(centered, axis=1).max()
    if scale > 1e-6:
        centered = centered / scale
    return centered.flatten()


def normalize_pose(pose_33x3: np.ndarray) -> np.ndarray:
    """Pose relative to hip center, scaled by shoulder width."""
    if pose_33x3.shape != (33, 3):
        pose_33x3 = pose_33x3.reshape(33, 3)
    hip_center = (pose_33x3[23] + pose_33x3[24]) / 2.0
    centered = pose_33x3 - hip_center
    shoulder_width = np.linalg.norm(pose_33x3[11] - pose_33x3[12])
    if shoulder_width > 1e-6:
        centered = centered / shoulder_width
    return centered.flatten()


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    """frame: (225,) raw landmarks -> normalized (225,)."""
    pose = frame[:99].reshape(33, 3)
    left = frame[99:162].reshape(21, 3)
    right = frame[162:225].reshape(21, 3)
    return np.concatenate([
        normalize_pose(pose),
        normalize_hand(left),
        normalize_hand(right),
    ])
