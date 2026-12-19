from pathlib import Path
import os

files=[
    "requirements.txt",
    "config/config.yaml",
    "data/raw/",
    "data/processed/",
    "notebooks/01_data_exploration.ipynb",
    "notebooks/02_preprocessing.ipynb",
    "notebooks/03_model_experiments.ipynb",
    "notebooks/04_model_evaluation.ipynb",
    "src/data/__init__.py",
    "src/data/dataset.py",
    "src/data/transforms.py",
    "src/data/dataloader.py",
    "src/models/__init__.py",   
    "src/models/blocks.py",  
    "src/models/unet.py",  
    "src/training/__init__.py",
    "src/training/train.py",
    "src/training/losses.py",
    "src/training/validate.py",
    "src/training/metrics.py",
    "src/inference/__init__.py",
    "src/inference/predict.py",
    "src/inference/export_onnx.py",
    "src/utils/__init__.py",
    "src/utils/visualization.py",
    "src/utils/helpers.py",
    "artifacts/best_model.pth",
    "artifacts/model.onnx",
    "api/__init__.py",
    "api/main.py",
    "frontend/app.py",
    "tests/test_dataset.py",
    "tests/test_models.py",
    "tests/api.py",
    ".github/workflows/deploy.yml",
    "Dockerfile",
    ".dockerignore",
    ".gitignore",
    "pyproject.toml",
    "uv.lock",
    "README.md"
]

for file in files:
    file_path = Path(file)
    if not file_path.parent.exists():
        os.makedirs(file_path.parent, exist_ok=True)
    if not file_path.exists():
        file_path.touch()