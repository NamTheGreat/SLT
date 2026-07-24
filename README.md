# 🤟 On-Device Sign Language Interpreter

A real-time, cross-platform **Sign Language Interpreter** built with **Flutter** (mobile & laptop/desktop) and a **PyTorch TFLite Machine Learning Pipeline**.

---

## 🚀 Key Architectural Highlights

- **225-dim Optimized Feature Vector**: Combines 33 Pose landmarks (99 dims) + 21 Left Hand landmarks (63 dims) + 21 Right Hand landmarks (63 dims), eliminating 1,404 face landmark zeros for a **~97% reduction** in frame payload size.
- **Scale & Translation Invariant Normalization**: 1:1 parity between Python (`ml/normalization.py`) and Dart (`slt_app/lib/services/landmark_normalizer.dart`):
  - **Hands**: Relative to wrist landmark (index 0) and scaled by maximum palm radius.
  - **Pose**: Relative to hip center (indices 23/24) and scaled by shoulder width (indices 11/12).
- **State Machine Gloss Assembler**: Dart `GlossAssembler` manages stability repeat counts (`minRepeatFrames = 4`), cooldown periods (`cooldownFrames = 12`), and pause timeouts (`pauseTimeoutMs = 2500`).
- **Claude 3.5 Haiku English Translator**: Asynchronous translation of gloss sequences to natural English sentences via Anthropic API (`claude-3-5-haiku-20241022`) with exponential backoff retries and offline text formatting fallback.

---

## 📁 Repository Structure

```
SLT-Codebase/
├── README.md                    # Project documentation & quickstart guide
├── .gitignore                   # Workspace git ignore rules
├── ml/                          # PyTorch ML Training & Export Pipeline
│   ├── normalization.py         # Shared 225-dim landmark normalization
│   ├── model.py                 # Pure SignLSTM PyTorch model definition
│   ├── extract_landmarks.py     # MediaPipe landmark extractor & dataset builder
│   ├── train_classifier.py      # Regularized PyTorch model trainer
│   ├── export_tflite.py         # PyTorch -> ONNX -> TFLite export pipeline
│   └── test_pipeline.py         # End-to-end synthetic pipeline test
└── slt_app/                     # Cross-Platform Flutter Client App
    ├── pubspec.yaml             # Flutter dependencies & assets manifest
    ├── assets/models/
    │   ├── labels.json          # Target sign class labels
    │   └── sign_classifier.tflite
    └── lib/
        ├── main.dart            # Flutter app entry point & dark theme setup
        ├── models/
        │   └── gloss_event.dart # Typed GlossEvent & EventType dataclasses
        ├── services/
        │   ├── landmark_normalizer.dart # 1:1 Dart landmark normalizer
        │   ├── gloss_assembler.dart     # State machine for gloss accumulation
        │   ├── tflite_predictor.dart    # On-device TFLite model runner
        │   └── llm_translator.dart      # Claude 3.5 Haiku translator
        └── ui/
            └── sign_interpreter_screen.dart # Responsive UI screen
```

---

## ⚡ Quickstart Guide

### 1. Python Machine Learning Pipeline

```bash
# Clone the repository
git clone https://github.com/NamTheGreat/SLT.git
cd SLT

# Install Python dependencies
pip install torch numpy opencv-python mediapipe scikit-learn tqdm onnx

# Run end-to-end synthetic training & export test
python3 ml/test_pipeline.py
```

### 2. Running the Flutter App

```bash
# Navigate to Flutter app directory
cd slt_app

# Fetch Flutter package dependencies
flutter pub get

# Run on macOS / iOS / Android / Windows / Linux
flutter run
```

---

## 📄 License

MIT License.
