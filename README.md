# PetCut — Pet Image Segmentation using U-Net

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black)
![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?logo=pytest&logoColor=white)
![Tests](https://img.shields.io/badge/API%20Tests-10%20Passed-success)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

An end-to-end computer vision project for binary semantic segmentation, foreground extraction and automatic background removal using a custom U-Net architecture trained on the Oxford-IIIT Pet Dataset.

PetCut integrates deep learning, experiment tracking, statistical evaluation, optimized model inference, REST API development and an interactive web application.

The project follows the machine learning lifecycle from data exploration and model experimentation through application development and containerization preparation.

---

## Inference Demo

![Inference Results](artifacts/inference/predictions/inference_results.png)

The inference pipeline generates five outputs for an input image.

- Original image
- Foreground probability map
- Predicted binary segmentation mask
- Segmentation overlay
- Background-removed image

---

## Key Results

### Model Performance

| Metric | Performance |
|---|---:|
| Test Dice Score | **85.79%** |
| Test IoU | **76.75%** |
| Precision | 84.91% |
| Recall | 88.66% |
| Pixel Accuracy | 92.58% |
| Optimal Decision Threshold | 0.45 |
| Trainable Parameters | 1,942,577 |
| Test Images | 3,669 |
| Bootstrap Resamples | 10,000 |

The selected model achieved a mean test Dice score of **85.79%** with a 95% bootstrap confidence interval of **[85.38%, 86.19%]**.

### Inference Performance

| Metric | Result |
|---|---:|
| ONNX Model Size | ~7.5 MiB |
| PyTorch Median CPU Latency | 17.54 ms |
| ONNX Median CPU Latency | **12.06 ms** |
| Median Inference Speedup | **1.45×** |
| Median Latency Reduction | **31.2%** |
| ONNX Sequential Throughput | 78.32 FPS |
| Sample Binary Mask Agreement | 100% |

### Application Engineering

| Component | Implementation |
|---|---|
| Backend Framework | FastAPI |
| Inference Engine | ONNX Runtime |
| API Architecture | REST |
| Request Validation | FastAPI and Pydantic |
| Automated API Tests | 10 Passed |
| Frontend | HTML, CSS, JavaScript |
| Container Configuration | Docker |
| Target Cloud Platform | Microsoft Azure |

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Dataset](#dataset)
- [Data Exploration](#data-exploration)
- [Data Preprocessing](#data-preprocessing)
- [Data Augmentation](#data-augmentation)
- [Model Architecture](#model-architecture)
- [Loss Functions](#loss-functions)
- [Evaluation Metrics](#evaluation-metrics)
- [Model Training](#model-training)
- [Experiment Tracking](#experiment-tracking)
- [Threshold Optimization](#threshold-optimization)
- [Statistical Evaluation](#statistical-evaluation)
- [Inference Pipeline](#inference-pipeline)
- [Background Removal](#background-removal)
- [ONNX Model Conversion](#onnx-model-conversion)
- [Numerical Equivalence Testing](#numerical-equivalence-testing)
- [Inference Benchmarking](#inference-benchmarking)
- [FastAPI Backend](#fastapi-backend)
- [API Documentation](#api-documentation)
- [Automated Testing](#automated-testing)
- [Frontend Application](#frontend-application)
- [Docker Containerization](#docker-containerization)
- [Project Structure](#project-structure)
- [Installation and Local Development](#installation-and-local-development)
- [Key Engineering Decisions](#key-engineering-decisions)
- [Limitations](#limitations)
- [Development Roadmap](#development-roadmap)
- [Planned Deployment Architecture](#planned-deployment-architecture)
- [References](#references)

---

## Problem Statement

Semantic segmentation assigns a semantic class to every pixel within an image.

The objective of this project is to develop a lightweight deep learning model capable of separating foreground pets from their surrounding backgrounds across different breeds, environments, orientations and lighting conditions.

The resulting segmentation masks can support applications such as:

- Automatic background removal
- Foreground extraction
- Image editing
- Digital content creation
- Image annotation assistance

### Input and Output

| Input | Output |
|---|---|
| RGB pet image | Binary segmentation mask |
| 3 × 128 × 128 | 1 × 128 × 128 |

### Class Representation

- **0** — Background
- **1** — Foreground (Pet)

---

## Project Objectives

### Machine Learning

- Implement U-Net from scratch using PyTorch.
- Develop a modular and reusable data processing pipeline.
- Preserve spatial alignment between images and segmentation masks.
- Investigate different optimizers and loss functions.
- Track machine learning experiments using MLflow.
- Optimize the segmentation decision threshold.
- Quantify performance uncertainty using bootstrap confidence intervals.

### Machine Learning Engineering

- Develop a reusable inference pipeline.
- Implement automatic background removal.
- Convert the trained model into ONNX format.
- Validate numerical equivalence across inference runtimes.
- Benchmark inference latency and throughput.
- Separate training and inference dependencies.

### Application Development

- Develop a modular REST API using FastAPI.
- Implement model lifecycle management and dependency injection.
- Validate uploaded images and prediction parameters.
- Implement automated API tests.
- Develop an interactive web application.
- Prepare the backend for containerized deployment.

### Cloud and MLOps

- Automate Docker image builds using GitHub Actions.
- Publish container images to GitHub Container Registry.
- Deploy the inference backend using Azure Container Apps.
- Host the frontend using Azure Static Web Apps.
- Implement automated continuous integration and deployment.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Languages | Python, JavaScript |
| Deep Learning | PyTorch, Torchvision |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow, Torchvision v2 |
| Visualization | Matplotlib, Seaborn |
| Experiment Tracking | MLflow |
| Configuration Management | YAML, JSON |
| Statistical Evaluation | Bootstrap Resampling |
| Model Serialization | PyTorch, ONNX |
| Inference Engine | ONNX Runtime |
| Backend Framework | FastAPI |
| ASGI Server | Uvicorn |
| Data Validation | Pydantic |
| API Documentation | Swagger UI, ReDoc |
| Frontend | HTML5, CSS3, JavaScript |
| API Communication | Fetch API, FormData |
| Testing | Pytest, HTTPX |
| Containerization | Docker |
| Dependency Management | uv, pip |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |
| Training Hardware | Apple Silicon MPS |
| Inference Benchmarking | CPU |
| Planned CI/CD | GitHub Actions |
| Planned Cloud Platform | Microsoft Azure |

---

## System Architecture

The application follows a client-server architecture with separate frontend, API and inference components.

```mermaid
flowchart TD
    A["User"] --> B["Web Application"]
    B --> C["Image Upload and Output Selection"]
    C --> D["HTTP POST Request"]

    subgraph Backend["FastAPI Backend"]
        D --> E["Request Validation"]
        E --> F["Image Preprocessing"]
        F --> G["ONNX Inference Service"]
        H["U-Net ONNX Model"] --> G
        I["Inference Configuration"] --> G
        G --> J["Sigmoid and Thresholding"]
        J --> K["Mask Reconstruction"]
        K --> L["Postprocessing"]
    end

    L --> M["PNG Response"]
    M --> N["Frontend Visualization"]
    N --> O["Download Result"]
```

### Architectural Components

| Component | Responsibility |
|---|---|
| Frontend | User interaction and result visualization |
| API Routes | HTTP request and response handling |
| Validation Layer | Validate uploaded images and parameters |
| Inference Service | Model loading, preprocessing and prediction |
| Postprocessing | Mask generation, overlays and background removal |
| Configuration | Model metadata and application settings |
| Testing | Validate API behavior and integration |

---

## Machine Learning Workflow

```mermaid
flowchart TD
    A["Oxford-IIIT Pet Dataset"] --> B["Exploratory Data Analysis"]
    B --> C["Data Preprocessing"]
    C --> D["Data Augmentation"]
    D --> E["PyTorch Dataset and DataLoader"]
    E --> F["U-Net Architecture"]
    F --> G["Model Training"]
    G --> H["MLflow Experiment Tracking"]
    H --> I["Model Selection"]
    I --> J["Threshold Optimization"]
    J --> K["Statistical Evaluation"]
    K --> L["Inference Pipeline"]
    L --> M["ONNX Conversion"]
    M --> N["Numerical Equivalence Testing"]
    N --> O["Inference Benchmarking"]
    O --> P["FastAPI Backend"]
    P --> Q["Automated API Testing"]
    Q --> R["Frontend Integration"]
    R --> S["Docker Configuration"]
    S -. Planned .-> T["CI/CD and Azure Deployment"]
```

---

## Dataset

The project uses the **Oxford-IIIT Pet Dataset**.

[Official Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)

The dataset provides pet images across 37 different breeds with pixel-level segmentation annotations.

### Dataset Distribution

| Partition | Images |
|---|---:|
| Training | 2,944 |
| Validation | 736 |
| Testing | 3,669 |
| **Total** | **7,349** |

The official training and validation partition was divided using an 80:20 split with a fixed random seed of 42.

The official test partition was reserved for final evaluation.

### Original Trimap Representation

| Pixel Value | Description |
|---|---|
| 1 | Foreground |
| 2 | Background |
| 3 | Boundary / Unclassified |

The original segmentation trimaps were converted into binary masks.

```python
binary_mask = (mask == 1).astype(np.uint8)
```

Boundary pixels were assigned to the background to simplify the problem into binary semantic segmentation.

---

## Data Exploration

Exploratory analysis was conducted to understand the dataset structure and identify preprocessing requirements.

### Investigations

- Image and annotation availability
- Training and testing distribution
- Image dimensions and aspect ratios
- Unique segmentation mask values
- Foreground and background representation
- Image-mask alignment
- File integrity and hidden metadata files
- Impact of image resolution on segmentation masks
- Interpolation techniques for mask resizing

### Image Resolution Analysis

Different image resolutions were compared to understand the trade-off between computational requirements and spatial detail.

![Resolution Comparison](artifacts/images/resized_images_masks_overlay.png)

| Resolution | Characteristics |
|---|---|
| 64 × 64 | Reduced computational requirements and spatial detail |
| 128 × 128 | Selected baseline resolution |
| 256 × 256 | Greater spatial detail |
| 512 × 512 | Higher computational and memory requirements |

The baseline resolution of 128 × 128 was selected to support efficient experimentation on local hardware.

### Data Integrity

During dataset exploration, hidden metadata files and additional annotation files were identified.

To ensure reliable image-mask pairing, the dataset pipeline uses the official dataset split files.

- `trainval.txt`
- `test.txt`

Each image is associated with its corresponding segmentation mask using a shared image identifier.

---

## Data Preprocessing

A custom PyTorch Dataset and DataLoader pipeline was developed to handle image loading, mask conversion and transformations.

### Preprocessing Pipeline

1. Load RGB images and corresponding segmentation trimaps.
2. Convert trimaps into binary segmentation masks.
3. Resize images and masks.
4. Apply synchronized geometric transformations.
5. Apply image-specific photometric transformations.
6. Convert images and masks into tensors.
7. Construct training, validation and testing batches.

### Interpolation Strategy

Different interpolation methods were selected according to the type of input.

| Data | Interpolation |
|---|---|
| RGB Image | Bilinear |
| Segmentation Mask | Nearest Neighbor |

![Interpolation Comparison](artifacts/images/interpolation_comparison.png)

Bilinear interpolation provides smooth transitions between image pixels.

Nearest-neighbor interpolation preserves discrete segmentation labels during geometric transformations.

### Pixel Scaling

RGB images were converted into floating-point tensors with pixel values scaled to the range `[0, 1]`.

```python
v2.ToDtype(
    torch.float32,
    scale=True
)
```

The baseline model uses pixel scaling without additional channel-wise standardization.

### Tensor Representation

| Tensor | Shape | Value Range |
|---|---|---|
| Image | (3, 128, 128) | [0, 1] |
| Mask | (1, 128, 128) | {0, 1} |

### Batch Representation

```text
Images: torch.Size([16, 3, 128, 128])
Masks:  torch.Size([16, 1, 128, 128])
```

---

## Data Augmentation

Data augmentation was introduced to improve model generalization and expose the network to variations in image appearance.

Geometric transformations were synchronized between images and segmentation masks to preserve pixel-level correspondence.

### Horizontal Flip

![Horizontal Flip](artifacts/images/horizontal_flip_transformation.png)

Horizontal flipping introduces variation in pet orientation.

### Random Rotation

![Random Rotation](artifacts/images/random_rotation_transformation.png)

Random rotation exposes the model to different object orientations.

### Photometric Distortion

![Photometric Distortion](artifacts/images/photometric_distortion_transformation.png)

Photometric transformations introduce variations in:

- Brightness
- Contrast
- Saturation
- Hue

These transformations are applied exclusively to RGB images.

### Transformation Summary

| Transformation | Training Image | Training Mask | Validation |
|---|:---:|:---:|:---:|
| Resize | ✓ | ✓ | ✓ |
| Horizontal Flip | ✓ | ✓ | — |
| Random Rotation | ✓ | ✓ | — |
| Photometric Distortion | ✓ | — | — |
| Tensor Conversion | ✓ | ✓ | ✓ |

---

## Model Architecture

The project implements a custom U-Net architecture consisting of an encoder, bottleneck, decoder and skip connections.

The architecture contains **1,942,577 trainable parameters**.

### Architecture Overview

```mermaid
flowchart TD
    A["RGB Image — 3 Channels"] --> B["Encoder 1 — 16 Channels"]
    B --> C["Encoder 2 — 32 Channels"]
    C --> D["Encoder 3 — 64 Channels"]
    D --> E["Encoder 4 — 128 Channels"]
    E --> F["Bottleneck — 256 Channels"]
    F --> G["Decoder 4 — 128 Channels"]
    G --> H["Decoder 3 — 64 Channels"]
    H --> I["Decoder 2 — 32 Channels"]
    I --> J["Decoder 1 — 16 Channels"]
    J --> K["1x1 Convolution"]
    K --> L["Segmentation Logits"]

    E -. Skip Connection .-> G
    D -. Skip Connection .-> H
    C -. Skip Connection .-> I
    B -. Skip Connection .-> J
```

### Feature Map Dimensions

| Layer | Channels | Spatial Dimensions |
|---|---:|---|
| Input | 3 | 128 × 128 |
| Encoder 1 | 16 | 128 × 128 |
| Encoder 2 | 32 | 64 × 64 |
| Encoder 3 | 64 | 32 × 32 |
| Encoder 4 | 128 | 16 × 16 |
| Bottleneck | 256 | 8 × 8 |
| Decoder 4 | 128 | 16 × 16 |
| Decoder 3 | 64 | 32 × 32 |
| Decoder 2 | 32 | 64 × 64 |
| Decoder 1 | 16 | 128 × 128 |
| Output | 1 | 128 × 128 |

### Convolution Block

Each convolution block contains two consecutive convolution operations with batch normalization and ReLU activation.

```python
nn.Sequential(
    nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        padding=1,
        bias=False
    ),
    nn.BatchNorm2d(out_channels),
    nn.ReLU(),

    nn.Conv2d(
        out_channels,
        out_channels,
        kernel_size=3,
        padding=1,
        bias=False
    ),
    nn.BatchNorm2d(out_channels),
    nn.ReLU()
)
```

### Encoder

The encoder extracts hierarchical features while progressively reducing spatial resolution.

Each encoder block contains:

- Double convolution block
- Batch normalization
- ReLU activation
- Max pooling
- Skip connection output

### Bottleneck

The bottleneck processes the deepest feature representation and captures high-level contextual information.

### Decoder

The decoder progressively restores spatial resolution using transposed convolutions.

Features from the corresponding encoder stages are concatenated with upsampled decoder features.

### Skip Connections

Skip connections preserve spatial information that may be lost during downsampling.

They help reconstruct object boundaries and fine-grained structures.

### Output Layer

A 1 × 1 convolution maps the final feature representation into a single-channel segmentation logit map.

Sigmoid activation converts logits into foreground probabilities during inference and metric calculation.

---

## Loss Functions

Multiple loss functions were investigated to understand their influence on segmentation performance.

### Binary Cross Entropy

Binary Cross Entropy evaluates pixel-level classification errors.

$$
L_{BCE} =
-\frac{1}{N}\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
$$

The implementation uses `BCEWithLogitsLoss` for numerical stability.

### Dice Loss

Dice Loss directly optimizes foreground overlap.

$$
L_{Dice} =
1-\frac{2\sum_i p_i y_i+\epsilon}
{\sum_i p_i+\sum_i y_i+\epsilon}
$$

### Combined BCE and Dice Loss

The baseline combines pixel-level classification supervision with region-level overlap optimization.

$$
L_{Total} =
\lambda_1 L_{BCE}+\lambda_2 L_{Dice}
$$

---

## Evaluation Metrics

Multiple evaluation metrics were used to assess segmentation quality.

| Metric | Purpose |
|---|---|
| Dice Score | Foreground overlap |
| Intersection over Union | Intersection relative to union |
| Precision | Correctness of foreground predictions |
| Recall | Coverage of actual foreground pixels |
| Pixel Accuracy | Overall pixel classification accuracy |

### Dice Score

$$
Dice = \frac{2TP}{2TP+FP+FN}
$$

### Intersection over Union

$$
IoU = \frac{TP}{TP+FP+FN}
$$

### Precision

$$
Precision = \frac{TP}{TP+FP}
$$

### Recall

$$
Recall = \frac{TP}{TP+FN}
$$

### Pixel Accuracy

$$
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
$$

Dice was selected as the primary model selection metric because the objective focuses on foreground segmentation quality.

Final evaluation metrics were calculated independently for each image and averaged across the dataset.

---

## Model Training

### Baseline Configuration

| Hyperparameter | Value |
|---|---|
| Architecture | U-Net |
| Input Resolution | 128 × 128 |
| Input Channels | 3 |
| Output Channels | 1 |
| Batch Size | 16 |
| Optimizer | Adam |
| Initial Learning Rate | 0.001 |
| Loss Function | BCE + Dice |
| Random Seed | 42 |
| Trainable Parameters | 1,942,577 |
| Device | MPS |

### Training Pipeline

- Forward propagation
- Loss computation
- Backpropagation
- Gradient-based optimization
- Validation after each epoch
- Metric calculation
- Best checkpoint selection
- Training history preservation

### Single-Batch Overfitting Test

Before full training, the model was trained repeatedly on a small batch to verify the architecture and optimization pipeline.

| Step | Loss | Dice | IoU |
|---:|---:|---:|---:|
| 10 | 0.4883 | 0.8381 | 0.7356 |
| 20 | 0.4098 | 0.9229 | 0.8615 |
| 30 | 0.3731 | 0.9512 | 0.9092 |
| 40 | 0.3448 | 0.9606 | 0.9258 |
| 50 | 0.3205 | 0.9620 | 0.9286 |
| 60 | 0.2981 | 0.9686 | 0.9405 |
| 70 | 0.2773 | 0.9725 | 0.9477 |
| 80 | 0.2578 | 0.9774 | 0.9565 |
| 90 | 0.2396 | 0.9792 | 0.9600 |
| 100 | 0.2224 | 0.9790 | 0.9598 |

The diagnostic demonstrated that the model could learn the supplied training examples.

These scores represent a memorization test and are excluded from generalization performance reporting.

---

## Experiment Tracking

MLflow was incorporated into the experimentation workflow to organize training runs and compare configurations.

### Tracked Information

- Experiment configuration
- Optimizer and learning rate
- Loss function
- Training and validation loss
- Dice score
- Intersection over Union
- Model checkpoints
- Training duration

### Experiment Results

| Experiment | Optimizer | Loss | Resolution | Best Validation Dice |
|---|---|---|---|---:|
| E1 — Baseline | Adam | BCE + Dice | 128 × 128 | **0.8626** |
| E2 | AdamW | BCE + Dice | 128 × 128 | 0.8608 |
| E2b | Adam with Weight Decay | BCE + Dice | 128 × 128 | 0.8540 |
| E3 | Adam | Dice | 128 × 128 | 0.8309 |
| E4 | Adam | BCE | 128 × 128 | 0.8571 |

### Experiment Comparison

![Experiment Comparison](artifacts/images/experiment_comparison.png)

### Dice Score Comparison

![Dice Comparison](artifacts/images/experiment_dice_comparison.png)

### Learning Curves

![Learning Curves](artifacts/images/experiment_learning_curves.png)

### Generalization Gap

![Generalization Gap](artifacts/images/generalization_gap.png)

### Observations

- The baseline achieved the highest observed validation Dice.
- AdamW produced comparable validation performance.
- Dice Loss alone achieved the lowest observed score.
- Combined BCE and Dice achieved better observed validation performance than either individual loss.

The experiments represent individual training runs. Additional random seeds would be required to establish the consistency of these differences.

### Selected Model

The E1 baseline was selected for subsequent threshold optimization, statistical evaluation, inference and ONNX conversion.

---

## Threshold Optimization

The segmentation model produces foreground probabilities through sigmoid activation.

$$
P(y=1|x)=\frac{1}{1+e^{-z}}
$$

A decision threshold converts these probabilities into binary masks.

$$
\hat{y}_i =
\begin{cases}
1 & p_i \geq t \\
0 & p_i < t
\end{cases}
$$

A grid search was conducted on the validation dataset to determine the threshold maximizing mean per-image Dice.

$$
t^* = \underset{t}{\arg\max}\;Dice(t)
$$

### Search Configuration

| Parameter | Value |
|---|---|
| Minimum Threshold | 0.10 |
| Maximum Threshold | 0.90 |
| Step Size | 0.05 |
| Thresholds Evaluated | 17 |
| Optimization Metric | Dice |
| Validation Images | 736 |

### Results

| Configuration | Threshold | Validation Dice |
|---|---:|---:|
| Default | 0.50 | 0.862572 |
| Optimized | **0.45** | **0.862865** |

The optimized threshold improved validation Dice by approximately 0.029 percentage points.

The small improvement indicates that the default threshold was already close to the observed optimum.

### Threshold Analysis

![Threshold Optimization](artifacts/evaluation/threshold_optimization.png)

### Predictions at Different Thresholds

![Threshold Predictions](artifacts/evaluation/threshold_predictions.png)

The selected threshold was saved independently of the trained model to support reproducible inference.

[View Threshold Results](artifacts/evaluation/threshold_results.csv)

---

## Statistical Evaluation

The selected model and decision threshold were evaluated on 3,669 held-out test images.

### Bootstrap Confidence Intervals

Non-parametric bootstrap resampling was used to quantify uncertainty in the estimated model performance.

### Methodology

1. Calculate individual segmentation metrics for every test image.
2. Sample 3,669 image-level observations with replacement.
3. Calculate the mean metric for each bootstrap sample.
4. Repeat the procedure 10,000 times.
5. Estimate confidence intervals using the percentile method.

Images were treated as the sampling unit to account for spatial dependence between pixels within the same image.

### Bootstrap Configuration

| Parameter | Value |
|---|---|
| Bootstrap Iterations | 10,000 |
| Confidence Level | 95% |
| Sampling Unit | Image |
| Sampling Method | With Replacement |
| Confidence Interval Method | Percentile |
| Random Seed | 42 |

### Final Test Results

| Metric | Mean | Lower 95% CI | Upper 95% CI |
|---|---:|---:|---:|
| **Dice** | **0.8579** | **0.8538** | **0.8619** |
| IoU | 0.7675 | 0.7625 | 0.7726 |
| Precision | 0.8491 | 0.8443 | 0.8538 |
| Recall | 0.8866 | 0.8825 | 0.8906 |
| Pixel Accuracy | 0.9258 | 0.9235 | 0.9280 |

### Bootstrap Distribution

![Bootstrap Distribution](artifacts/evaluation/bootstrap_dice_distribution.png)

### Confidence Intervals

![Confidence Intervals](artifacts/evaluation/metrics_confidence_intervals.png)

### Interpretation

The selected model achieved a mean test Dice score of 85.79%, with a 95% bootstrap confidence interval of approximately 85.38% to 86.19%.

Recall exceeded precision, indicating that the model captured a relatively high proportion of foreground pixels while also including some background regions in its predictions.

The confidence intervals quantify image sampling uncertainty conditional on the selected checkpoint.

They exclude uncertainty associated with training initialization, hyperparameter selection and distribution shifts.

[View Statistical Evaluation Results](artifacts/evaluation/bootstrap_summary.csv)

---

## Inference Pipeline

A reusable inference pipeline was developed to generate segmentation predictions for individual RGB images.

The `PetSegmenter` class encapsulates model initialization, configuration loading, image preprocessing, prediction generation and mask reconstruction.

### Inference Workflow

```mermaid
flowchart TD
    A["Input Image"] --> B["RGB Conversion"]
    B --> C["Resize and Pixel Scaling"]
    C --> D["Trained U-Net"]
    D --> E["Logits"]
    E --> F["Sigmoid Activation"]
    F --> G["Probability Map"]
    G --> H["Threshold 0.45"]
    H --> I["Binary Mask"]
    I --> J["Restore Original Dimensions"]
    J --> K["Segmentation Overlay"]
    J --> L["Background Removal"]
    J --> M["Binary Mask Output"]
```

### Inference Features

- Automatic CUDA, MPS and CPU device selection for PyTorch
- Reusable model initialization
- Configuration-driven preprocessing
- Optimized threshold loading
- Image orientation correction
- Gradient-free inference
- Probability map generation
- Original resolution mask reconstruction
- Background removal with transparency

### Training and Inference Consistency

| Operation | Training | Inference |
|---|:---:|:---:|
| RGB Conversion | ✓ | ✓ |
| Resize | ✓ | ✓ |
| Pixel Scaling | ✓ | ✓ |
| Random Augmentation | ✓ | — |
| Gradient Computation | ✓ | — |
| Backpropagation | ✓ | — |
| Ground Truth Required | ✓ | — |

Consistent deterministic preprocessing helps reduce training-serving skew.

### Example Usage

```python
from pathlib import Path

from src.pet_imagesegmentation_unet.inference.predict import (
    PetSegmenter
)

experiment = Path(
    "artifacts/experiments/v1/E1_Baseline_seed_42"
)

segmenter = PetSegmenter(
    checkpoint_path=experiment / "best_model.pth",
    config_path=experiment / "config.yaml",
    threshold_path="artifacts/evaluation/optimal_threshold.json"
)

result = segmenter.predict("artifacts/inference/input/dog.jpg")

print(result["mask"].shape)
print(result["threshold"])
```

### Prediction Outputs

| Output | Description |
|---|---|
| `image` | Original RGB image |
| `probabilities` | Foreground probability map |
| `mask` | Binary mask at original image dimensions |
| `threshold` | Applied decision threshold |
| `original_size` | Original image width and height |

---

## Background Removal

The predicted segmentation mask is used to separate foreground pets from surrounding backgrounds.

### Segmentation Mask

![Predicted Mask](artifacts/inference/predictions/predicted_mask.png)

### Segmentation Overlay

![Segmentation Overlay](artifacts/inference/predictions/segmentation_overlay.png)

The predicted foreground is highlighted using alpha blending.

$$
I_{overlay}=(1-\alpha)I_{original}+\alpha C
$$

### Background-Removed Image

![Background Removal](artifacts/inference/predictions/background_removed.png)

The binary segmentation mask is converted into an alpha channel.

| Mask Value | Alpha Value | Appearance |
|---|---:|---|
| 0 | 0 | Transparent |
| 1 | 255 | Opaque |

The resulting RGBA image is exported in PNG format to preserve transparency.

### Example Usage

```python
from src.pet_imagesegmentation_unet.inference.postprocess import (
    create_overlay,
    remove_background,
    mask_to_image
)

overlay = create_overlay(
    result["image"],
    result["mask"]
)

extracted_pet = remove_background(
    result["image"],
    result["mask"]
)

mask = mask_to_image(result["mask"])

overlay.save("overlay.png")
extracted_pet.save("extracted_pet.png")
mask.save("mask.png")
```

---

## ONNX Model Conversion

The trained PyTorch U-Net model was exported to the Open Neural Network Exchange (ONNX) format to support portable inference across different runtime environments.

### Objectives

- Reduce production inference dependencies.
- Enable execution outside the original PyTorch environment.
- Separate model training from model serving.
- Evaluate CPU inference performance.
- Prepare the model for lightweight cloud deployment.

### Export Pipeline

```mermaid
flowchart TD
    A["PyTorch Checkpoint"] --> B["Initialize U-Net"]
    B --> C["Load Trained Parameters"]
    C --> D["Evaluation Mode"]
    D --> E["ONNX Export"]
    E --> F["Graph Validation"]
    F --> G["Numerical Equivalence Testing"]
    G --> H["Inference Benchmarking"]
    H --> I["Deployment Artifacts"]
```

### Model Specification

| Property | Value |
|---|---|
| Model Architecture | U-Net |
| Model Format | ONNX |
| Model Version | 1.0.0 |
| Input Name | image |
| Output Name | logits |
| Input Shape | [1, 3, 128, 128] |
| Output Shape | [1, 1, 128, 128] |
| Input Layout | NCHW |
| Data Type | Float32 |
| Decision Threshold | 0.45 |
| Model Size | ~7.5 MiB |

### Export Command

```bash
python -m src.pet_imagesegmentation_unet.inference.export_onnx
```

### Exported Artifacts

```text
artifacts/onnx/
├── model.onnx
└── inference_config.json
```

The exported computational graph produces raw segmentation logits.

Sigmoid activation and decision thresholding are performed separately, allowing the classification threshold to be adjusted independently of model conversion.

### Inference Configuration

The accompanying configuration file defines the expected model inputs and postprocessing requirements.

```json
{
    "model_name": "PetSegmentationUNet",
    "model_version": "1.0.0",
    "image_size": 128,
    "threshold": 0.45,
    "input_name": "image",
    "output_name": "logits",
    "input_channels": 3,
    "output_channels": 1,
    "input_layout": "NCHW",
    "input_dtype": "float32",
    "pixel_scale": 255,
    "activation": "sigmoid"
}
```

### ONNX Runtime Inference

```python
import onnxruntime as ort

session = ort.InferenceSession(
    "artifacts/onnx/model.onnx",
    providers=["CPUExecutionProvider"]
)

logits = session.run(
    ["logits"],
    {"image": input_array}
)[0]
```

The input array must be a preprocessed Float32 tensor in NCHW format.

[ONNX Model](artifacts/onnx/model.onnx) · [Inference Configuration](artifacts/onnx/inference_config.json)

---

## Numerical Equivalence Testing

The exported model was compared against the original PyTorch implementation using identical preprocessed inputs.

The validation process included:

- ONNX computational graph validation
- Input and output shape verification
- Maximum absolute numerical difference
- Numerical tolerance testing
- Binary segmentation mask comparison

### Numerical Validation

```python
np.testing.assert_allclose(
    pytorch_logits,
    onnx_logits,
    rtol=1e-4,
    atol=1e-4
)
```

### Results

| Validation Check | Result |
|---|---|
| Input dimensions | Matched |
| Output dimensions | Matched |
| Numerical tolerance check | Passed |
| Sample images evaluated | 3 |
| Maximum absolute logit difference | < 0.000007 |
| Differing binary mask pixels | 0 |
| Observed pixel agreement | **100%** |

The exported model reproduced the PyTorch binary masks for all three sample images in this additional verification.

This represents a sample-level equivalence check. Full dataset equivalence remains a separate validation task.

### Visual Comparison

![ONNX Equivalence](artifacts/onnx/onnx_equivalence.png)

Minor floating-point differences can occur because of differences in computational kernels and graph optimizations.

---

## Inference Benchmarking

PyTorch and ONNX Runtime were benchmarked on the same local CPU using identical preprocessed input tensors.

The objective was to compare steady-state inference latency and sequential throughput.

### Benchmark Configuration

| Parameter | Value |
|---|---|
| Execution Device | CPU |
| Batch Size | 1 |
| Input Resolution | 128 × 128 |
| Data Type | Float32 |
| Warm-up Iterations | 10 |
| Benchmark Iterations | 100 |
| Timing Method | `time.perf_counter()` |

### Performance Results

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| Mean Latency | 24.62 ms | **12.77 ms** |
| Median Latency | 17.54 ms | **12.06 ms** |
| Standard Deviation | 34.45 ms | **1.71 ms** |
| P95 Latency | 43.16 ms | **16.00 ms** |
| P99 Latency | 116.29 ms | **18.14 ms** |
| Minimum Latency | 13.75 ms | **10.81 ms** |
| Maximum Latency | 336.71 ms | **20.55 ms** |
| Sequential Throughput | 40.62 FPS | **78.32 FPS** |

### Median Inference Speedup

$$
Speedup =
\frac{Latency_{PyTorch}}{Latency_{ONNX}}
$$

$$
Speedup =
\frac{17.54}{12.06}
\approx 1.45
$$

### Median Latency Reduction

$$
Reduction =
\frac{Latency_{PyTorch}-Latency_{ONNX}}
{Latency_{PyTorch}}\times100
$$

$$
Reduction =
\frac{17.54-12.06}{17.54}\times100
\approx 31.2\%
$$

### Latency Distribution

![Latency Comparison](artifacts/onnx/latency_comparison.png)

### Key Observations

- ONNX Runtime achieved approximately 1.45× median inference speedup.
- Median CPU inference latency decreased by approximately 31.2%.
- ONNX Runtime achieved approximately 78 sequential predictions per second.
- ONNX Runtime exhibited lower observed latency variability.

### Benchmark Limitations

The benchmark measures model execution with preprocessed tensors.

It excludes image loading, preprocessing, postprocessing, model initialization and network communication.

The PyTorch measurements contained a significant latency outlier, which affected the mean and standard deviation. Median latency was selected as the primary comparison metric.

Results are specific to the measured hardware and runtime configuration. Cloud performance requires independent benchmarking.

[View Benchmark Results](artifacts/onnx/benchmark_results.csv)

---

## FastAPI Backend

A modular REST API was implemented using FastAPI to expose the trained segmentation model through HTTP endpoints.

The backend uses ONNX Runtime for CPU inference, allowing the application to execute predictions without requiring PyTorch or Torchvision.

### Backend Features

- RESTful API endpoints
- Versioned API routes
- ONNX Runtime inference
- Model lifecycle management
- Dependency injection
- Pydantic response validation
- Multipart image uploads
- Configurable segmentation thresholds
- Image format and dimension validation
- In-memory PNG generation
- Inference latency reporting
- Cross-Origin Resource Sharing (CORS)
- Interactive Swagger documentation

### Backend Architecture

```mermaid
flowchart TD
    A["main.py"] --> B["Application Lifecycle"]
    A --> C["API Routers"]

    B --> D["Inference Service"]
    D --> E["ONNX Runtime Session"]
    D --> F["Model Configuration"]

    C --> G["Health and Metadata Routes"]
    C --> H["Prediction Route"]

    H --> I["Image Validation"]
    H --> J["Dependency Injection"]
    J --> D

    D --> K["Postprocessing"]
    K --> L["PNG Response"]

    G --> M["Pydantic Response Schemas"]
```

### Separation of Concerns

| Module | Responsibility |
|---|---|
| `main.py` | Application initialization and router registration |
| `config.py` | Application configuration and constants |
| `dependencies.py` | Shared inference service dependency |
| `routes/health.py` | Health and model metadata endpoints |
| `routes/prediction.py` | Prediction request handling |
| `services/inference.py` | ONNX model execution |
| `schemas/response.py` | Pydantic response schemas |
| `utils/image.py` | Image validation and loading |

### Model Lifecycle Management

The ONNX inference session is initialized during application startup using FastAPI's lifespan mechanism.

```python
@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.inference_service = InferenceService(
        model_path=MODEL_PATH,
        config_path=CONFIG_PATH
    )

    try:
        yield

    finally:
        del app.state.inference_service
```

This allows prediction requests to reuse the existing model session within each application worker.

### Dependency Injection

FastAPI's dependency injection system provides the initialized inference service to API routes.

```python
def get_inference_service(
    request: Request
) -> InferenceService:

    return request.app.state.inference_service
```

The implementation reduces coupling between HTTP request handling and machine learning inference logic.

### Input Validation

| Validation | Constraint |
|---|---|
| Supported Image Formats | JPEG, PNG, WebP |
| Maximum File Size | 10 MiB |
| Maximum Image Resolution | 16 megapixels |
| Minimum Threshold | 0.0 |
| Maximum Threshold | 1.0 |
| Default Threshold | 0.45 |

Uploaded images are decoded and validated before inference.

### Preprocessing for ONNX Runtime

The backend converts incoming images from HWC layout to NCHW layout.

```python
image_array = np.asarray(
    image,
    dtype=np.float32
)

image_array = image_array / 255.0

image_array = image_array.transpose(2, 0, 1)

image_array = np.ascontiguousarray(
    image_array[None]
)
```

### In-Memory Response Generation

Processed images are encoded into PNG format using `BytesIO`.

```python
buffer = BytesIO()

result.save(
    buffer,
    format="PNG"
)
```

This avoids writing generated prediction outputs to permanent server-side files.

---

## API Documentation

The API provides interactive documentation through Swagger UI and ReDoc.

### Local Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Application readiness |
| GET | `/api/v1/model/info` | Model configuration |
| POST | `/api/v1/predict` | Image segmentation |
| GET | `/docs` | Swagger UI |
| GET | `/redoc` | ReDoc documentation |

### Health Check

```http
GET /health
```

Example response:

```json
{
    "status": "ready",
    "model": "PetSegmentationUNet"
}
```

### Model Information

```http
GET /api/v1/model/info
```

Returns the model configuration, including the input resolution, tensor layout, decision threshold and output specification.

### Prediction Endpoint

```http
POST /api/v1/predict
Content-Type: multipart/form-data
```

#### Request Parameters

| Parameter | Type | Required | Default |
|---|---|---|---|
| `file` | Image | Yes | — |
| `threshold` | Float | No | 0.45 |
| `output_type` | String | No | `remove_background` |

#### Supported Output Types

| Output Type | Description | Image Mode |
|---|---|---|
| `mask` | Binary segmentation mask | L |
| `overlay` | Highlighted foreground | RGB |
| `remove_background` | Transparent background | RGBA |

### Example Request Using curl

```bash
curl -X POST \
    "http://127.0.0.1:8000/api/v1/predict" \
    -F "file=@artifacts/inference/input/dog.jpg" \
    -F "threshold=0.45" \
    -F "output_type=remove_background" \
    --output extracted_pet.png
```

### Example Request Using Python

```python
import httpx

url = "http://127.0.0.1:8000/api/v1/predict"

with open("artifacts/inference/input/dog.jpg", "rb") as image:

    response = httpx.post(
        url,
        files={
            "file": ("dog.jpg", image, "image/jpeg")
        },
        data={
            "threshold": 0.45,
            "output_type": "remove_background"
        },
        timeout=60
    )

response.raise_for_status()

with open("extracted_pet.png", "wb") as file:
    file.write(response.content)

print(response.headers["X-Inference-Ms"])
```

### Response Headers

| Header | Description |
|---|---|
| `Content-Type` | `image/png` |
| `X-Inference-Ms` | Model execution time in milliseconds |
| `X-Threshold` | Applied segmentation threshold |
| `Cache-Control` | `no-store` |

### HTTP Response Codes

| Status Code | Description |
|---|---|
| 200 | Successful request |
| 413 | Image exceeds size or dimension limits |
| 415 | Unsupported or invalid image |
| 422 | Invalid request parameters or missing input |
| 500 | Unexpected internal server error |

---

## Automated Testing

Automated API integration tests were implemented using Pytest and FastAPI's TestClient.

The tests exercise the application lifecycle, request validation, inference service, postprocessing functions and HTTP responses.

### Test Results

| Test Case | Expected Status | Result |
|---|---:|---|
| Health endpoint | 200 | Passed |
| Model information endpoint | 200 | Passed |
| Binary segmentation mask | 200 | Passed |
| Segmentation overlay | 200 | Passed |
| Background removal | 200 | Passed |
| Invalid image content | 415 | Passed |
| Negative threshold | 422 | Passed |
| Threshold greater than one | 422 | Passed |
| Missing image | 422 | Passed |
| Invalid output type | 422 | Passed |

### Test Execution

```bash
uv run python -m pytest tests/test_api.py -v
```

### Latest Verified Result

```text
10 passed
```

### Testing Strategies

- Reusable Pytest fixtures
- Parameterized test cases
- HTTP response validation
- Image format verification
- Output dimension verification
- Invalid input handling
- Integration testing with the ONNX model
- Regression testing after application refactoring

### Parameterized Testing Example

```python
@pytest.mark.parametrize(
    "output_type, expected_mode",
    [
        ("mask", "L"),
        ("overlay", "RGB"),
        ("remove_background", "RGBA")
    ]
)
```

The integration tests verify functional correctness and API behavior. Segmentation accuracy is evaluated independently using the held-out test dataset.

---

## Frontend Application

An interactive frontend was implemented using HTML, CSS and vanilla JavaScript.

The application communicates with the FastAPI backend through HTTP requests using the Fetch API.

### Application Features

- Drag-and-drop image uploads
- Local image preview
- Backend availability indicator
- Image format validation
- Adjustable decision threshold
- Multiple segmentation output formats
- Original and processed image comparison
- Inference latency display
- Transparent PNG downloads
- Loading indicators
- API error handling
- Responsive desktop and mobile layouts

### Frontend Architecture

| File | Responsibility |
|---|---|
| `index.html` | Application structure |
| `style.css` | Visual design and responsive layouts |
| `config.js` | API configuration |
| `api.js` | HTTP communication |
| `app.js` | User interactions and application state |

### Frontend-Backend Communication

```mermaid
sequenceDiagram
    participant U as User
    participant F as Frontend
    participant A as FastAPI
    participant M as ONNX Runtime

    F->>A: GET /health
    A-->>F: Application status
    F->>A: GET /api/v1/model/info
    A-->>F: Model configuration
    U->>F: Select image
    U->>F: Choose threshold and output type
    F->>A: POST /api/v1/predict
    A->>A: Validate and preprocess image
    A->>M: Execute inference
    M-->>A: Segmentation logits
    A->>A: Generate PNG
    A-->>F: PNG and inference metadata
    F-->>U: Display and download result
```

### Image Upload

The frontend uses `FormData` to construct multipart HTTP requests.

```javascript
const formData = new FormData();

formData.append("file", file);

formData.append("threshold", threshold);

formData.append("output_type", outputType);
```

### API Communication

```javascript
const response = await fetch(
    `${CONFIG.API_BASE_URL}/api/v1/predict`,
    {
        method: "POST",
        body: formData
    }
);

const imageBlob = await response.blob();

const imageURL = URL.createObjectURL(imageBlob);
```

Object URLs are released when results are replaced or the application is reset.

### Cross-Origin Resource Sharing

The FastAPI backend includes CORS middleware to support communication between the frontend and backend during local development.

Allowed development origins include:

```text
http://127.0.0.1:5500
http://localhost:5500
```

Additional response headers are exposed to the frontend.

- `X-Inference-Ms`
- `X-Threshold`

The deployed frontend origin will be added during Azure deployment.

### Performance Monitoring

The application distinguishes between model execution time and total request duration.

| Operation | Model Latency | Request Latency |
|---|:---:|:---:|
| Image upload | — | ✓ |
| Input validation | — | ✓ |
| Image preprocessing | — | ✓ |
| ONNX inference | ✓ | ✓ |
| Mask reconstruction | — | ✓ |
| PNG encoding | — | ✓ |
| Network communication | — | ✓ |

### Image Privacy

Images are transmitted to the FastAPI backend for processing.

Generated segmentation results are returned directly through HTTP responses. The application does not intentionally persist uploaded images or generated predictions as permanent server-side files.

---

## Docker Containerization

A Docker configuration has been prepared to package the FastAPI inference backend into a portable container.

Container build and runtime verification are pending.

### Containerization Objectives

- Reproduce the inference environment.
- Isolate application dependencies.
- Reduce deployment dependencies.
- Separate training and production environments.
- Support automated cloud deployment.
- Enable consistent execution across development and cloud environments.

### Docker Architecture

```mermaid
flowchart TD
    A["Python 3.13 Slim"] --> B["System Dependencies"]
    B --> C["Production Python Dependencies"]
    C --> D["FastAPI Application"]
    D --> E["Postprocessing Module"]
    E --> F["ONNX Model and Configuration"]
    F --> G["Non-root Application User"]
    G --> H["Uvicorn Server"]
```

### Container Configuration

| Property | Configuration |
|---|---|
| Base Image | `python:3.13-slim` |
| Application Server | Uvicorn |
| Application Port | 8000 |
| Inference Engine | ONNX Runtime |
| Execution Provider | CPU |
| Application Workers | 1 |
| Container User | Non-root |
| Health Endpoint | `/health` |
| Health Check Interval | 30 seconds |

### Production Dependencies

A separate API dependency file minimizes the libraries required for inference.

```text
fastapi
uvicorn
python-multipart
numpy
pillow
onnxruntime
pydantic
```

### Training and Inference Dependency Separation

| Dependency | Training | Production API |
|---|:---:|:---:|
| PyTorch | ✓ | — |
| Torchvision | ✓ | — |
| MLflow | ✓ | — |
| Pandas | ✓ | — |
| Matplotlib | ✓ | — |
| Scikit-learn | ✓ | — |
| Jupyter | ✓ | — |
| ONNX Runtime | Optional | ✓ |
| NumPy | ✓ | ✓ |
| Pillow | ✓ | ✓ |
| FastAPI | — | ✓ |
| Uvicorn | — | ✓ |
| Pydantic | — | ✓ |

The exported ONNX model allows the production inference service to operate independently of the PyTorch training environment.

### Docker Build Context

The `.dockerignore` configuration restricts the Docker build context to application files and required inference artifacts.

Excluded resources include:

- Raw datasets
- Training checkpoints
- Jupyter notebooks
- MLflow tracking databases
- Virtual environments
- Local environment files
- Training experiment artifacts
- Python cache files

### Build Docker Image

The Dockerfile and `.dockerignore` must reference the same API dependency filename, `requirements_api.txt`.

```bash
docker build -t petcut-api:1.0.0 .
```

### Run Docker Container

```bash
docker run \
    --name petcut-api-container \
    -p 127.0.0.1:8000:8000 \
    -d \
    petcut-api:1.0.0
```

### Verify Container Health

```bash
curl http://127.0.0.1:8000/health
```

### Monitor Resource Consumption

```bash
docker stats petcut-api-container
```

### Inspect Container Health

```bash
docker inspect \
    --format='{{.State.Health.Status}}' \
    petcut-api-container
```

### Azure-Compatible Container Build

The planned deployment targets Linux AMD64 architecture.

```bash
docker buildx build \
    --platform linux/amd64 \
    -t petcut-api:1.0.0-amd64 \
    --load \
    .
```

Remote container builds will be implemented using GitHub Actions to support automated testing and deployment.

---

## Project Structure

```text
pet-imagesegmentation-unet/
│
├── .github/
│   └── workflows/
│       └── deploy.yml
│
├── api/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── dependencies.py
│   │
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── health.py
│   │   └── prediction.py
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   └── inference.py
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── response.py
│   │
│   └── utils/
│       ├── __init__.py
│       └── image.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   ├── api.js
│   ├── config.js
│   └── assets/
│
├── artifacts/
│   ├── images/
│   ├── experiments/
│   ├── evaluation/
│   ├── inference/
│   │   ├── input/
│   │   └── predictions/
│   │       ├── inference_results.png
│   │       ├── predicted_mask.png
│   │       ├── segmentation_overlay.png
│   │       └── background_removed.png
│   │
│   └── onnx/
│       ├── model.onnx
│       ├── inference_config.json
│       ├── benchmark_results.csv
│       ├── latency_comparison.png
│       └── onnx_equivalence.png
│
├── config/
│   ├── config.yaml
│   └── experiments/
│
├── data/
│   └── raw/
│       └── oxford-iiit-pet/
│           ├── images/
│           └── annotations/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_Experiments.ipynb
│   ├── 04_ModelEvolution.ipynb
│   ├── 05_Threshold_optimization.ipynb
│   ├── 06_EvaluationStatistics.ipynb
│   ├── 07_inference.ipynb
│   └── 08_onnx_benchmarking.ipynb
│
├── src/
│   └── pet_imagesegmentation_unet/
│       ├── data_pipeline/
│       │   ├── dataset.py
│       │   ├── dataloader.py
│       │   └── transforms.py
│       │
│       ├── models/
│       │   └── unet.py
│       │
│       ├── training/
│       │   └── train.py
│       │
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── predict.py
│       │   ├── postprocess.py
│       │   └── export_onnx.py
│       │
│       └── utils/
│           ├── __init__.py
│           ├── experiment_tracker.py
│           └── visualization.py
│
├── tests/
│   ├── test_api.py
│   ├── test_dataset.py
│   └── test_models.py
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── requirements_api.txt
├── uv.lock
└── README.md
```

The directory tree includes locally generated resources and planned workflow configuration.

Raw datasets, training checkpoints and local MLflow tracking databases are excluded from version control.

---

## Installation and Local Development

### Prerequisites

- Python 3.13
- Git
- uv or pip
- Modern web browser
- Docker Engine for optional container execution

### 1. Clone the Repository

```bash
git clone https://github.com/arpit1507/pet-imagesegmentation-unet.git

cd pet-imagesegmentation-unet
```

### 2. Install Dependencies

#### Using uv

```bash
uv sync
```

Activate the environment.

```bash
source .venv/bin/activate
```

#### Using pip

```bash
python -m venv .venv

source .venv/bin/activate

python -m pip install -r requirements.txt
```

### 3. Run the Inference Application

The exported ONNX model is available under `artifacts/onnx/`.

The application can run without downloading the training dataset or retraining the U-Net model.

For an inference-only environment, install:

```bash
python -m pip install -r requirements_api.txt
```

#### Terminal 1 — Start FastAPI

```bash
python -m uvicorn api.main:app \
    --host 127.0.0.1 \
    --port 8000 \
    --reload
```

#### Terminal 2 — Start Frontend

```bash
python -m http.server 5500 \
    --directory frontend \
    --bind 127.0.0.1
```

### Local Application URLs

| Service | URL |
|---|---|
| Frontend | [http://127.0.0.1:5500](http://127.0.0.1:5500) |
| Backend | [http://127.0.0.1:8000](http://127.0.0.1:8000) |
| Health Check | [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) |
| Swagger UI | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) |
| ReDoc | [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc) |

### 4. Run Automated API Tests

```bash
uv run python -m pytest tests/test_api.py -v
```

### 5. Prepare the Training Dataset

To reproduce the training experiments, install the full project dependencies and download the Oxford-IIIT Pet Dataset.

```python
from torchvision.datasets import OxfordIIITPet

dataset = OxfordIIITPet(
    root="data/raw",
    split="trainval",
    target_types="segmentation",
    download=True
)
```

### 6. Run Model Training

```bash
python -m src.pet_imagesegmentation_unet.training.train
```

### 7. Launch MLflow

```bash
mlflow ui
```

Open the experiment dashboard at:

[http://127.0.0.1:5000](http://127.0.0.1:5000)

### 8. Run Experiments and Evaluation

```bash
jupyter lab
```

The notebooks cover the following stages.

| Notebook | Purpose |
|---|---|
| [01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) | Dataset exploration |
| [02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb) | Preprocessing and augmentation |
| [03_Experiments.ipynb](notebooks/03_Experiments.ipynb) | Model experimentation |
| [04_ModelEvolution.ipynb](notebooks/04_ModelEvolution.ipynb) | Model evaluation and analysis |
| [05_Threshold_optimization.ipynb](notebooks/05_Threshold_optimization.ipynb) | Decision threshold optimization |
| [06_EvaluationStatistics.ipynb](notebooks/06_EvaluationStatistics.ipynb) | Bootstrap confidence intervals |
| [07_inference.ipynb](notebooks/07_inference.ipynb) | Image segmentation and background removal |
| [08_onnx_benchmarking.ipynb](notebooks/08_onnx_benchmarking.ipynb) | ONNX validation and performance benchmarking |

The PyTorch evaluation and inference notebooks require a trained checkpoint and its corresponding experiment configuration.

### 9. Export the Model to ONNX

```bash
python -m src.pet_imagesegmentation_unet.inference.export_onnx
```

The exported model and inference configuration are stored in:

```text
artifacts/onnx/
```

---

## Key Engineering Decisions

| Decision | Motivation |
|---|---|
| Custom U-Net | Understand encoder-decoder architecture |
| Nearest-neighbor mask resizing | Preserve segmentation labels |
| Synchronized augmentation | Maintain image-mask alignment |
| BCE + Dice Loss | Combine pixel and region-level supervision |
| Configuration-driven training | Improve experiment reproducibility |
| MLflow | Maintain experiment history |
| Validation threshold optimization | Optimize decision boundaries |
| Bootstrap evaluation | Quantify sampling uncertainty |
| Separate test dataset | Reduce model selection bias |
| Reusable inference class | Avoid repeated model initialization |
| Gradient-free inference | Reduce inference overhead |
| RGBA image generation | Preserve background transparency |
| ONNX serialization | Support portable inference |
| Numerical equivalence testing | Validate model conversion |
| Latency benchmarking | Quantify inference performance |
| FastAPI | Provide REST-based model serving |
| Dependency injection | Reduce coupling between components |
| Application lifespan | Reuse initialized inference resources |
| Pydantic | Validate structured API responses |
| In-memory image processing | Avoid permanent output files |
| Automated testing | Detect functional regressions |
| CORS middleware | Support frontend-backend communication |
| Separate production dependencies | Reduce container dependencies |
| Docker configuration | Prepare reproducible deployment environments |

---

## Limitations

### Model Limitations

- The 128 × 128 input resolution limits fine boundary reconstruction.
- Boundary pixels are assigned to the background during preprocessing.
- Binary masks cannot accurately represent partially transparent fur.
- Resizing images to a square resolution may distort their original aspect ratios.
- The model does not distinguish individual pet instances.
- Performance on out-of-distribution images requires further evaluation.
- The model has no explicit mechanism for rejecting images without pets.

### Evaluation Limitations

- Additional training seeds are required to establish the consistency of experimental differences.
- Bootstrap confidence intervals exclude training-related uncertainty.
- ONNX numerical equivalence has been verified on a limited sample.
- Inference benchmarks are hardware-specific and exclude end-to-end application overhead.

### Application Limitations

- The current backend performs CPU-based inference.
- High-concurrency performance requires load testing.
- Application-level upload validation occurs after multipart request parsing.
- API authentication and rate limiting remain future improvements.
- Docker build and cloud deployment verification are pending.

---

## Development Roadmap

### Data and Modeling

- [x] Data collection
- [x] Exploratory data analysis
- [x] Data preprocessing
- [x] Data augmentation
- [x] Custom PyTorch Dataset and DataLoader
- [x] U-Net implementation
- [x] Model training
- [x] Model checkpointing
- [x] Experiment tracking with MLflow

### Evaluation

- [x] Dice and IoU evaluation
- [x] Precision and recall evaluation
- [x] Threshold optimization
- [x] Bootstrap confidence intervals
- [x] Held-out test evaluation
- [ ] Paired model comparison
- [ ] Breed-wise error analysis
- [ ] Multi-seed experimentation

### Inference and Optimization

- [x] Modular PyTorch inference pipeline
- [x] Probability map generation
- [x] Segmentation visualization
- [x] Background removal
- [x] ONNX model conversion
- [x] Computational graph validation
- [x] Sample-level numerical equivalence testing
- [x] CPU inference latency benchmarking
- [x] Inference configuration generation

### Backend Development

- [x] FastAPI application
- [x] Versioned REST API endpoints
- [x] Model lifecycle management
- [x] Dependency injection
- [x] Pydantic response validation
- [x] Image upload validation
- [x] Health endpoint
- [x] Interactive Swagger documentation
- [x] In-memory PNG response generation
- [x] Automated API testing
- [x] CORS configuration

### Frontend Development

- [x] Responsive application interface
- [x] Drag-and-drop image upload
- [x] Image preview
- [x] API integration
- [x] Adjustable decision threshold
- [x] Multiple segmentation output formats
- [x] Transparent PNG download functionality
- [x] Inference latency display
- [x] Error handling
- [ ] Automated browser testing

### Containerization and CI/CD

- [x] Separate production dependencies
- [x] Dockerfile configuration
- [x] Docker build context configuration
- [x] Container health check configuration
- [ ] Docker image build verification
- [ ] Containerized API testing
- [ ] GitHub Actions continuous integration
- [ ] Automated Docker image builds
- [ ] GitHub Container Registry integration

### Cloud Deployment

- [ ] Azure Container Apps deployment
- [ ] Azure Static Web Apps deployment
- [ ] Production CORS configuration
- [ ] Automated continuous deployment
- [ ] Cloud resource monitoring
- [ ] API load testing
- [ ] End-to-end performance evaluation

---

## Planned Deployment Architecture

The application is designed for deployment using Microsoft Azure and GitHub Actions.

The frontend and inference backend will be deployed independently to support separate release cycles and resource management.

```mermaid
flowchart TD
    A["GitHub Repository"] --> B["GitHub Actions"]

    B --> C["Automated API Tests"]
    C --> D["Docker Image Build"]
    D --> E["Container Validation"]
    E --> F["GitHub Container Registry"]

    F --> G["Azure Container Apps"]

    B --> H["Azure Static Web Apps"]

    I["User"] --> H
    H --> J["Frontend Application"]
    J --> K["HTTPS API Request"]
    K --> G

    G --> L["FastAPI and ONNX Runtime"]
    L --> M["Segmentation Response"]
    M --> J
```

### Planned Infrastructure

| Service | Purpose |
|---|---|
| GitHub | Source code management |
| GitHub Actions | Continuous integration and deployment |
| GitHub Container Registry | Docker image storage |
| Azure Container Apps | Containerized FastAPI inference |
| Azure Static Web Apps | Frontend hosting |
| Azure Monitor | Application and resource monitoring |

### Cost Optimization Strategy

- Lightweight ONNX-based CPU inference
- Independent static frontend hosting
- Minimal production dependencies
- Remote Docker image builds
- Consumption-based backend infrastructure
- Scale-to-zero configuration during inactivity
- Container resource limits
- Cloud budget monitoring

The deployment strategy aims to minimize infrastructure costs while maintaining a publicly accessible machine learning application.

---

## References

### Research and Dataset

- [U-Net — Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)

### Machine Learning

- [PyTorch Documentation](https://pytorch.org/)
- [Torchvision Documentation](https://pytorch.org/vision/stable/index.html)
- [MLflow](https://mlflow.org/)
- [ONNX](https://onnx.ai/)
- [ONNX Runtime](https://onnxruntime.ai/)

### Application Development

- [FastAPI](https://fastapi.tiangolo.com/)
- [Pydantic](https://docs.pydantic.dev/)
- [Uvicorn](https://www.uvicorn.org/)
- [Pytest](https://docs.pytest.org/)
- [Docker](https://docs.docker.com/)

### Cloud and MLOps

- [GitHub Actions](https://docs.github.com/en/actions)
- [GitHub Container Registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)
- [Azure Container Apps](https://learn.microsoft.com/en-us/azure/container-apps/)
- [Azure Static Web Apps](https://learn.microsoft.com/en-us/azure/static-web-apps/)

---

## Author

**Arpit Anil Agrawal**

M.Sc. Data Science  
TU Dortmund University, Germany

[GitHub](https://github.com/arpit1507)
