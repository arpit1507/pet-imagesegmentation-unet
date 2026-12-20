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
    "src/pet-imagesegmentation-unet/data_pipeline/__init__.py",
    "src/pet-imagesegmentation-unet/data_pipeline/dataset.py",
    "src/pet-imagesegmentation-unet/data_pipeline/transforms.py",
    "src/pet-imagesegmentation-unet/data_pipeline/dataloader.py",
    "src/pet-imagesegmentation-unet/models/__init__.py",   
    "src/pet-imagesegmentation-unet/models/blocks.py",  
    "src/pet-imagesegmentation-unet/models/unet.py",  
    "src/pet-imagesegmentation-unet/training/__init__.py",
    "src/pet-imagesegmentation-unet/training/train.py",
    "src/pet-imagesegmentation-unet/training/losses.py",
    "src/pet-imagesegmentation-unet/training/validate.py",
    "src/pet-imagesegmentation-unet/training/metrics.py",
    "src/pet-imagesegmentation-unet/inference/__init__.py",
    "src/pet-imagesegmentation-unet/inference/predict.py",
    "src/pet-imagesegmentation-unet/inference/export_onnx.py",
    "src/pet-imagesegmentation-unet/utils/__init__.py",
    "src/pet-imagesegmentation-unet/utils/visualization.py",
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