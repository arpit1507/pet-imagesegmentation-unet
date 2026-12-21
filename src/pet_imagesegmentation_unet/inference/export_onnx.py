import torch
import onnx
import json

from pathlib import Path

from .predict import PetSegmenter

def export_onnx(
    segmenter,
    output_path,
    opset_version=18
):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model = segmenter.model

    model = model.cpu()

    model.eval()

    image_size = segmenter.image_size

    dummy_input = torch.randn(
        1,
        3,
        image_size,
        image_size,
        dtype=torch.float32
    )

    torch.onnx.export(
        model,
        (dummy_input,),
        str(output_path),
        input_names=["image"],
        output_names=["logits"],
        opset_version=opset_version,
        dynamo=True,
        external_data=False
    )

    print(f"ONNX model exported to {output_path}")

    return output_path

def validate_onnx(model_path):

    onnx_model = onnx.load(
        str(model_path)
    )

    onnx.checker.check_model(
        onnx_model
    )

    print("ONNX model validation successful.")

    print(
        "Number of graph nodes:",
        len(onnx_model.graph.node)
    )

    print(
        "Model size:",
        round(
            Path(model_path).stat().st_size
            / (1024 ** 2),
            2
        ),
        "MiB"
    )

    return onnx_model

def save_inference_config(segmenter, output_path):

    config = {
        "model_name": "PetSegmentationUNet",
        "model_version": "1.0.0",
        "image_size": segmenter.image_size,
        "threshold": segmenter.threshold,
        "input_name": "image",
        "output_name": "logits",
        "input_channels": 3,
        "output_channels": 1,
        "input_layout": "NCHW",
        "input_dtype": "float32",
        "pixel_scale": 255,
        "activation": "sigmoid"
    }

    with open(output_path, "w") as file:

        json.dump(
            config,
            file,
            indent=4
        )

    print("Inference configuration saved.")

if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parents[3]

    ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

    EXPERIMENT_DIR = (
        ARTIFACTS_DIR
        / "experiments"
        / "v1"
        / "E1_Baseline_seed_42"
    )

    CHECKPOINT_PATH = (
        EXPERIMENT_DIR / "best_model.pth"
    )

    CONFIG_PATH = EXPERIMENT_DIR / "config.yaml"

    THRESHOLD_PATH = (
        ARTIFACTS_DIR
        / "evaluation"
        / "optimal_threshold.json"
    )

    ONNX_DIR = ARTIFACTS_DIR / "onnx"

    ONNX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    segmenter = PetSegmenter(
        checkpoint_path=CHECKPOINT_PATH,
        config_path=CONFIG_PATH,
        threshold_path=THRESHOLD_PATH,
        device="cpu"
    )

    model_path = export_onnx(
        segmenter=segmenter,
        output_path=ONNX_DIR / "model.onnx"
    )

    validate_onnx(model_path)

    save_inference_config(
        segmenter=segmenter,
        output_path=ONNX_DIR / "inference_config.json"
    )