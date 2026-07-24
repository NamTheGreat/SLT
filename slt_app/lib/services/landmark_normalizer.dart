import 'dart:math';

/// 1:1 Dart implementation of Python's `ml/normalization.py`.
/// Converts raw 225-dim frame landmarks into normalized scale/translation-invariant vector.
class LandmarkNormalizer {
  /// Normalizes hand landmarks (21 points x 3) relative to wrist, scaled by max radius.
  static List<double> normalizeHand(List<double> hand63) {
    if (hand63.length != 63) {
      return List<double>.filled(63, 0.0);
    }

    final double wristX = hand63[0];
    final double wristY = hand63[1];
    final double wristZ = hand63[2];

    final List<double> centered = List<double>.filled(63, 0.0);
    double maxRadius = 0.0;

    for (int i = 0; i < 21; i++) {
      final double cx = hand63[i * 3 + 0] - wristX;
      final double cy = hand63[i * 3 + 1] - wristY;
      final double cz = hand63[i * 3 + 2] - wristZ;

      centered[i * 3 + 0] = cx;
      centered[i * 3 + 1] = cy;
      centered[i * 3 + 2] = cz;

      final double r = sqrt(cx * cx + cy * cy + cz * cz);
      if (r > maxRadius) {
        maxRadius = r;
      }
    }

    if (maxRadius > 1e-6) {
      for (int i = 0; i < 63; i++) {
        centered[i] /= maxRadius;
      }
    }

    return centered;
  }

  /// Normalizes pose landmarks (33 points x 3) relative to hip center, scaled by shoulder width.
  static List<double> normalizePose(List<double> pose99) {
    if (pose99.length != 99) {
      return List<double>.filled(99, 0.0);
    }

    // Hip indices in MediaPipe: 23 (left hip) and 24 (right hip)
    final double hipCenterX = (pose99[23 * 3 + 0] + pose99[24 * 3 + 0]) / 2.0;
    final double hipCenterY = (pose99[23 * 3 + 1] + pose99[24 * 3 + 1]) / 2.0;
    final double hipCenterZ = (pose99[23 * 3 + 2] + pose99[24 * 3 + 2]) / 2.0;

    final List<double> centered = List<double>.filled(99, 0.0);
    for (int i = 0; i < 33; i++) {
      centered[i * 3 + 0] = pose99[i * 3 + 0] - hipCenterX;
      centered[i * 3 + 1] = pose99[i * 3 + 1] - hipCenterY;
      centered[i * 3 + 2] = pose99[i * 3 + 2] - hipCenterZ;
    }

    // Shoulder indices in MediaPipe: 11 (left shoulder) and 12 (right shoulder)
    final double dx = pose99[11 * 3 + 0] - pose99[12 * 3 + 0];
    final double dy = pose99[11 * 3 + 1] - pose99[12 * 3 + 1];
    final double dz = pose99[11 * 3 + 2] - pose99[12 * 3 + 2];
    final double shoulderWidth = sqrt(dx * dx + dy * dy + dz * dz);

    if (shoulderWidth > 1e-6) {
      for (int i = 0; i < 99; i++) {
        centered[i] /= shoulderWidth;
      }
    }

    return centered;
  }

  /// Takes raw 225-dim vector (99 pose + 63 left hand + 63 right hand) and returns normalized 225-dim vector.
  static List<double> normalizeFrame(List<double> rawFrame) {
    if (rawFrame.length != 225) {
      return List<double>.filled(225, 0.0);
    }

    final List<double> pose = rawFrame.sublist(0, 99);
    final List<double> leftHand = rawFrame.sublist(99, 162);
    final List<double> rightHand = rawFrame.sublist(162, 225);

    return [
      ...normalizePose(pose),
      ...normalizeHand(leftHand),
      ...normalizeHand(rightHand),
    ];
  }
}
