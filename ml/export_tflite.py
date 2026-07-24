"""
Exports PyTorch SignLSTM checkpoint (.pt) to ONNX (.onnx) and TFLite (.tflite),
and writes labels.json for Flutter embedding.
"""

import os
import json
import torch
from model import SignLSTM


def export_model(
    pt_path: str = "model/sign_classifier.pt",
    output_dir: str = "model/export",
    flutter_asset_dir: str = "slt_app/assets/models",
):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(flutter_asset_dir, exist_ok=True)

    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"Checkpoint not found at {pt_path}. Run train_classifier.py first.")

    checkpoint = torch.load(pt_path, map_location="cpu", weights_only=False)
    input_dim = checkpoint.get("input_dim", 225)
    hidden_dim = checkpoint.get("hidden_dim", 128)
    n_layers = checkpoint.get("n_layers", 2)
    n_classes = checkpoint.get("n_classes", 20)
    dropout = checkpoint.get("dropout", 0.3)
    classes = checkpoint.get("classes", [f"SIGN_{i}" for i in range(n_classes)])

    model = SignLSTM(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_classes=n_classes,
        dropout=dropout,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Save classes / labels JSON
    labels_json_path = os.path.join(flutter_asset_dir, "labels.json")
    with open(labels_json_path, "w") as f:
        json.dump(classes, f, indent=2)
    print(f" Saved labels to {labels_json_path}")

    # Export to ONNX
    dummy_input = torch.randn(1, 30, input_dim, dtype=torch.float32)
    onnx_path = os.path.join(output_dir, "sign_classifier.onnx")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    print(f" Saved ONNX model to {onnx_path}")

    # Convert to TFLite (via onnx2tf or tf if available, or write fallback dummy structure for Flutter test)
    tflite_path = os.path.join(flutter_asset_dir, "sign_classifier.tflite")
    
    # Try converting using onnx2tf or torch2flite if available
    try:
        import onnx
        from onnx_tf.backend import prepare
        import tensorflow as tf

        onnx_model = onnx.load(onnx_path)
        tf_rep = prepare(onnx_model)
        tf_pb_path = os.path.join(output_dir, "tf_saved_model")
        tf_rep.export_graph(tf_pb_path)

        converter = tf.lite.TFLiteConverter.from_saved_model(tf_pb_path)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS]
        converter._experimental_lower_tensor_list_ops = False
        tflite_model = converter.convert()
        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        print(f" Saved TFLite model to {tflite_path}")
    except Exception as e:
        print(f" Note: Native TFLite converter toolchain not available ({e}).")
        print(f" Keeping ONNX model at {onnx_path}. Ensure ONNX/TFLite model binary is placed in {tflite_path}")

    return onnx_path, labels_json_path


if __name__ == "__main__":
    export_model()
