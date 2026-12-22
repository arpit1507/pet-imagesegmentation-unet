# PetCut — Pet Image Segmentation using U-Net

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?logo=mlflow)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![Azure](https://img.shields.io/badge/Microsoft-Azure-0078D4)
![CI](https://github.com/arpit1507/pet-imagesegmentation-unet/actions/workflows/ci.yml/badge.svg)

An end-to-end computer vision application that automatically removes backgrounds
from cat and dog photographs using a custom U-Net architecture trained on the
Oxford-IIIT Pet Dataset.

The project covers the complete machine learning lifecycle, including data
preparation, model development, experiment tracking, statistical evaluation,
inference optimization, API development, containerization and cloud deployment.

## Live Application

| Resource | Link |
|---|---|
| Live Application | [Launch PetCut](https://petcutfrontend1507.z36.web.core.windows.net/) |
| API Documentation | [Swagger UI](https://container-app-0d28.ashywave-69bef371.polandcentral.azurecontainerapps.io/docs) |
| API Health | [Health Check](https://container-app-0d28.ashywave-69bef371.polandcentral.azurecontainerapps.io/health) |
| Model Metadata | [Model Information](https://container-app-0d28.ashywave-69bef371.polandcentral.azurecontainerapps.io/api/v1/model/info) |
| CI Pipeline | [GitHub Actions](https://github.com/arpit1507/pet-imagesegmentation-unet/actions) |

> The application runs on Azure Container Apps using a consumption-based
> deployment. The first request after a period of inactivity may take longer
> while the backend initializes.

---

## 1. Application Preview

![PetCut Inference Results](artifacts/inference/predictions/inference_results.png)

The application supports three output formats.

| Binary Mask | Segmentation Overlay | Background Removal |
|:---:|:---:|:---:|
| ![Mask](artifacts/inference/predictions/predicted_mask.png) | ![Overlay](artifacts/inference/predictions/segmentation_overlay.png) | ![Background Removed](artifacts/inference/predictions/background_removed.png) |

### Features

- Automatic pet background removal
- Binary semantic segmentation
- Transparent PNG generation
- Interactive segmentation threshold adjustment
- Segmentation overlay visualization
- Drag-and-drop image uploads
- Downloadable predictions
- Backend availability indicator
- Model inference time reporting
- REST API with interactive documentation

---

## 2. Key Results

### Model Performance

The selected model was evaluated on 3,669 held-out test images.

| Metric | Performance |
|---|---:|
| **Dice Score** | **85.79%** |
| **Intersection over Union** | **76.75%** |
| Pixel Accuracy | 92.58% |
| Precision | 84.91% |
| Recall | 88.66% |
| Optimal Decision Threshold | 0.45 |
| Trainable Parameters | 1,942,577 |
| Test Images | 3,669 |
| Bootstrap Resamples | 10,000 |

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

These latency measurements represent local CPU model execution.
They exclude network transfer, image decoding, preprocessing,
postprocessing and cloud initialization.

---

## 3. Table of Contents

- [Project Overview](#4-project-overview)
- [Technology Stack](#5-technology-stack)
- [System Architecture](#6-system-architecture)
- [Dataset](#7-dataset)
- [Exploratory Data Analysis](#8-exploratory-data-analysis)
- [Data Preprocessing](#9-data-preprocessing)
- [Data Augmentation](#10-data-augmentation)
- [U-Net Architecture](#11-u-net-architecture)
- [Training Pipeline](#12-training-pipeline)
- [Loss Functions](#13-loss-functions)
- [Evaluation Metrics](#14-evaluation-metrics)
- [Experiment Tracking](#15-experiment-tracking-with-mlflow)
- [Threshold Optimization](#16-threshold-optimization)
- [Statistical Evaluation](#17-statistical-evaluation)
- [Inference Pipeline](#18-inference-pipeline)
- [ONNX Optimization](#19-onnx-conversion-and-optimization)
- [FastAPI Backend](#20-fastapi-backend)
- [Frontend Application](#21-frontend-application)
- [Automated Testing](#22-automated-testing)
- [Docker](#23-docker-containerization)
- [Continuous Integration](#24-continuous-integration)
- [Azure Deployment](#25-azure-cloud-deployment)
- [Deployment Challenges](#26-deployment-challenges-and-solutions)
- [Project Structure](#27-project-structure)
- [Local Installation](#28-local-installation-and-usage)
- [Limitations](#29-limitations)
- [Future Improvements](#30-future-improvements)
- [References](#31-references)

---

## 4. Project Overview

### Problem Statement

Removing backgrounds from photographs requires identifying the precise
spatial boundaries of an object.

Traditional image classification predicts which object is present in an
image. Semantic segmentation assigns a class to every pixel, making it
suitable for extracting foreground objects.

PetCut formulates background removal as a binary semantic segmentation
problem.

| Class | Pixel Value |
|---|---:|
| Background | 0 |
| Pet | 1 |

### Input and Output

| Input | Output |
|---|---|
| RGB photograph | Binary segmentation mask |
| 3 × 128 × 128 | 1 × 128 × 128 |

The predicted mask is subsequently resized to the original image
dimensions and applied to generate a transparent background.

### Project Objectives

- Implement U-Net from scratch using PyTorch.
- Develop a reproducible data processing pipeline.
- Conduct controlled deep learning experiments.
- Evaluate segmentation performance statistically.
- Optimize inference for CPU-based deployment.
- Develop a reusable prediction API.
- Build an interactive web application.
- Automate testing and container publishing.
- Deploy the complete application on Microsoft Azure.
- Minimize infrastructure requirements and operational costs.

---

## 5. Technology Stack

| Category | Technologies |
|---|---|
| Programming Languages | Python, JavaScript |
| Deep Learning | PyTorch, Torchvision |
| Architecture | U-Net |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow, Torchvision v2 |
| Visualization | Matplotlib, Seaborn |
| Experimental Analysis | Jupyter Notebook |
| Experiment Tracking | MLflow |
| Statistical Evaluation | Bootstrap Resampling |
| Configuration Management | YAML, JSON |
| Model Serialization | ONNX |
| Inference Engine | ONNX Runtime |
| Backend Framework | FastAPI |
| ASGI Server | Uvicorn |
| Data Validation | Pydantic |
| API Documentation | Swagger UI, ReDoc |
| Frontend | HTML5, CSS3, JavaScript |
| API Communication | Fetch API, FormData |
| Testing | Pytest, HTTPX |
| Containerization | Docker |
| Continuous Integration | GitHub Actions |
| Container Registry | GitHub Container Registry |
| Cloud Platform | Microsoft Azure |
| Backend Hosting | Azure Container Apps |
| Frontend Hosting | Azure Blob Storage |
| Dependency Management | uv, pip |
| Training Hardware | Apple Silicon MPS |
| Inference Hardware | CPU |
| Version Control | Git, GitHub |

---

## 6. System Architecture

### End-to-End Architecture

```mermaid
flowchart TD

    A[Oxford-IIIT Pet Dataset] --> B[Data Exploration]
    B --> C[Preprocessing and Augmentation]
    C --> D[PyTorch DataLoader]
    D --> E[Custom U-Net]
    E --> F[Training and Validation]

    F --> G[MLflow Experiment Tracking]
    G --> H[Best Model Selection]

    H --> I[Threshold Optimization]
    I --> J[Bootstrap Evaluation]
    J --> K[ONNX Export]

    K --> L[ONNX Runtime]
    L --> M[FastAPI Service]
    M --> N[Docker Container]

    N --> O[GitHub Container Registry]
    O --> P[Azure Container Apps]

    Q[Azure Blob Storage Frontend] -->|HTTPS Request| P
    P -->|PNG Response| Q

    R[User] --> Q
```

### Production Architecture

```mermaid
flowchart LR

    A[User Browser] --> B[Azure Blob Storage]

    B -->|JavaScript Fetch API| C[Azure Container Apps]

    subgraph Backend
        C --> D[FastAPI]
        D --> E[Image Validation]
        E --> F[Preprocessing]
        F --> G[ONNX Runtime]
        G --> H[Postprocessing]
    end

    H -->|PNG Response| A
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| Frontend | User interaction and result visualization |
| API Routes | HTTP request and response handling |
| Validation Layer | Validate uploaded images and parameters |
| Inference Service | Model loading, preprocessing and prediction |
| Postprocessing | Mask generation and background removal |
| Configuration | Model metadata and application settings |
| Docker | Package reproducible inference environments |
| GitHub Actions | Automated testing and container publishing |
| Azure Container Apps | Host the inference service |
| Azure Blob Storage | Host static frontend assets |

---

## 7. Dataset

The model is trained using the
[Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).

The dataset contains photographs of cats and dogs belonging to 37 breeds,
along with pixel-level segmentation annotations.

### Dataset Distribution

| Partition | Images |
|---|---:|
| Training | 2,944 |
| Validation | 736 |
| Testing | 3,669 |
| **Total** | **7,349** |

The official training and validation partition was divided using an
80/20 split with a fixed random seed of 42.

The official test partition was reserved for final evaluation.

### Original Segmentation Masks

The dataset provides three-class trimap annotations.

| Pixel Value | Description |
|---|---|
| 1 | Pet foreground |
| 2 | Background |
| 3 | Boundary or ambiguous region |

### Binary Mask Conversion

The trimaps are converted into binary segmentation masks.

```python
def convert_binary_mask(mask):
    return (mask == 1).astype(np.uint8)
```

Boundary pixels are assigned to the background class.

This creates a conservative foreground definition and influences how
predictions around fur and object boundaries are evaluated.

---

## 8. Exploratory Data Analysis

The exploratory analysis examined:

- Image and mask counts
- Image dimensions
- File formats
- Unique segmentation labels
- Foreground and background distributions
- Image-mask alignment
- Resolution-dependent information loss
- Hidden files and invalid image-mask pairs

### Dataset Integrity

The annotation directory contained additional hidden metadata files.

Image-mask pairs were constructed using the official dataset split files
instead of relying on directory ordering.

```python
image_path = IMAGE_DIR / f"{image_id}.jpg"
mask_path = MASK_DIR / f"{image_id}.png"
```

This prevents incorrect pairing of images and segmentation masks.

### Class Distribution

The original training masks contain approximately:

| Class | Pixel Distribution |
|---|---:|
| Foreground | 29.15% |
| Background | 59.94% |
| Boundary | 10.91% |

After binary conversion, approximately 70.85% of the original training
pixels belong to the background class.

This motivates the use of overlap-based evaluation metrics and a combined
segmentation loss.

[Explore the EDA Notebook](notebooks/01_data_exploration.ipynb)

---

## 9. Data Preprocessing

### Resolution Selection

Multiple input resolutions were visually compared to understand the
trade-off between computational requirements and segmentation detail.

![Resolution Comparison](artifacts/images/resized_images_masks_overlay.png)

| Resolution | Characteristics |
|---|---|
| 64 × 64 | Low computational cost with substantial detail loss |
| 128 × 128 | Selected training resolution |
| 256 × 256 | Greater spatial detail |
| 512 × 512 | Higher computational and memory requirements |

A resolution of 128 × 128 was selected for the initial experiments
to accommodate available hardware resources.

### Interpolation Strategy

Different interpolation methods are used for images and masks.

| Data | Interpolation |
|---|---|
| RGB Image | Bilinear |
| Segmentation Mask | Nearest Neighbor |

![Interpolation Comparison](artifacts/images/interpolation_comparison.png)

Nearest-neighbor interpolation preserves categorical segmentation labels
during geometric transformations.

### Pixel Scaling

RGB images are converted to floating-point tensors and scaled to [0, 1].

```python
v2.ToDtype(torch.float32, scale=True)
```

The baseline model uses pixel scaling without additional channel-wise
standardization.

### Final Tensor Structure

| Tensor | Shape | Value Range |
|---|---|---|
| Image | (3, 128, 128) | [0, 1] |
| Mask | (1, 128, 128) | {0, 1} |

[Explore the Preprocessing Notebook](notebooks/02_preprocessing.ipynb)

---

## 10. Data Augmentation

Training data augmentation improves exposure to variations in orientation,
lighting and color.

Torchvision v2 and typed segmentation masks are used to synchronize
geometric transformations.

```python
image = v2.ToImage()(image)
mask = tv_tensors.Mask(mask)

image, mask = transforms(image, mask)
```

### Transformation Strategy

| Transformation | Training Image | Training Mask | Validation |
|---|:---:|:---:|:---:|
| Resize | ✓ | ✓ | ✓ |
| Horizontal Flip | ✓ | ✓ | — |
| Random Rotation | ✓ | ✓ | — |
| Brightness Adjustment | ✓ | — | — |
| Contrast Adjustment | ✓ | — | — |
| Saturation Adjustment | ✓ | — | — |
| Hue Adjustment | ✓ | — | — |

### Horizontal Flip

Probability of 0.5.

![Horizontal Flip](artifacts/images/horizontal_flip_transformation.png)

### Random Rotation

Rotation between −15° and +15°.

![Random Rotation](artifacts/images/random_rotation_transformation.png)

### Photometric Distortion

Random modifications to brightness, contrast, saturation and hue.

![Photometric Distortion](artifacts/images/photometric_distortion_transformation.png)

### Augmentation Parameters

| Parameter | Value |
|---|---|
| Horizontal Flip Probability | 0.5 |
| Rotation | ±15° |
| Brightness | 0.8–1.2 |
| Contrast | 0.8–1.2 |
| Saturation | 0.8–1.2 |
| Hue | −0.05–0.05 |

---

## 11. U-Net Architecture

The segmentation model is a custom implementation of U-Net developed
using PyTorch.

The architecture consists of:

- Four encoder blocks
- One bottleneck block
- Four decoder blocks
- Four skip connections
- A final 1 × 1 convolution

### Architecture Diagram

```mermaid
flowchart TD

    A[RGB Input 3 x 128 x 128] --> E1[Encoder 1]
    E1 --> E2[Encoder 2]
    E2 --> E3[Encoder 3]
    E3 --> E4[Encoder 4]

    E4 --> B[Bottleneck]

    B --> D4[Decoder 4]
    D4 --> D3[Decoder 3]
    D3 --> D2[Decoder 2]
    D2 --> D1[Decoder 1]

    E4 -. Skip Connection .-> D4
    E3 -. Skip Connection .-> D3
    E2 -. Skip Connection .-> D2
    E1 -. Skip Connection .-> D1

    D1 --> O[1x1 Convolution]
    O --> P[Output Logits 1 x 128 x 128]
```

### Layer Dimensions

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

**Total trainable parameters: 1,942,577**

### Convolution Block

Each convolution block contains two consecutive sequences of:

1. 3 × 3 convolution
2. Batch normalization
3. ReLU activation

### Encoder

The encoder extracts increasingly abstract features while reducing spatial
dimensions through 2 × 2 max pooling.

### Bottleneck

The bottleneck processes the deepest feature representation using 256
channels at a spatial resolution of 8 × 8.

### Decoder

Transposed convolutions increase spatial resolution.

Encoder features are concatenated with decoder features through skip
connections to recover spatial information.

### Output Layer

A 1 × 1 convolution produces one foreground logit per pixel.

Sigmoid activation is applied during loss computation and inference.

### Source Code

- [Convolution, Encoder and Decoder Blocks](src/pet_imagesegmentation_unet/models/blocks.py)
- [U-Net Implementation](src/pet_imagesegmentation_unet/models/unet.py)

---

## 12. Training Pipeline

Training was performed using Apple Silicon's Metal Performance Shaders
backend through PyTorch.

### Baseline Hyperparameters

| Parameter | Value |
|---|---|
| Model | Custom U-Net |
| Input Resolution | 128 × 128 |
| Batch Size | 16 |
| Maximum Epochs | 20 |
| Optimizer | Adam |
| Initial Learning Rate | 0.001 |
| Weight Decay | 0 |
| Loss Function | BCE + Dice |
| Loss Weight | 0.5 |
| Random Seed | 42 |
| Training Batches | 184 |
| Validation Batches | 46 |

### Training Features

- Configuration-driven training
- Reproducible dataset splitting
- Mini-batch optimization
- Validation after each epoch
- Learning rate scheduling
- Early stopping
- Best-model checkpointing
- Per-epoch metric tracking
- Experiment history serialization

### Learning Rate Scheduler

`ReduceLROnPlateau` monitors validation loss.

| Parameter | Value |
|---|---|
| Mode | Minimize |
| Reduction Factor | 0.5 |
| Patience | 2 |
| Minimum Learning Rate | 0.000001 |

### Early Stopping

| Parameter | Value |
|---|---|
| Monitored Metric | Validation Dice |
| Patience | 5 |
| Minimum Improvement | 0.0001 |

The checkpoint with the highest validation Dice score is preserved.

### Single-Batch Overfitting Test

Before full training, the model was trained repeatedly on a small batch
to validate gradient propagation, loss computation and model capacity.

| Training Step | Loss | Dice | IoU |
|---:|---:|---:|---:|
| 10 | 0.4883 | 0.8381 | 0.7356 |
| 30 | 0.3731 | 0.9512 | 0.9092 |
| 50 | 0.3205 | 0.9620 | 0.9286 |
| 100 | 0.2224 | 0.9790 | 0.9598 |

These results demonstrate the model's ability to memorize a small batch.
Generalization was assessed separately using validation and test data.

[Training Implementation](src/pet_imagesegmentation_unet/training/train.py)

---

## 13. Loss Functions

Three loss configurations were evaluated.

### Binary Cross-Entropy

Binary cross-entropy provides pixel-level supervision.

$$
\mathcal{L}_{BCE} =
-\frac{1}{N}\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
$$

The implementation uses `BCEWithLogitsLoss` for numerical stability.

### Dice Loss

Dice loss directly optimizes foreground overlap.

$$
\mathcal{L}_{Dice} =
1-\frac{2\sum_i p_i y_i+\epsilon}
{\sum_i p_i+\sum_i y_i+\epsilon}
$$

The implementation calculates soft Dice independently for each image
and averages the resulting scores.

### Combined Loss

The baseline combines pixel-level and region-level supervision.

$$
\mathcal{L}_{Combined} =
\alpha\mathcal{L}_{BCE}
+(1-\alpha)\mathcal{L}_{Dice}
$$

Where:

$$
\alpha = 0.5
$$

[Loss Function Implementation](src/pet_imagesegmentation_unet/training/losses.py)

---

## 14. Evaluation Metrics

Evaluation uses the pixel-level confusion matrix.

| Term | Description |
|---|---|
| TP | Correctly identified pet pixels |
| TN | Correctly identified background pixels |
| FP | Background incorrectly classified as pet |
| FN | Pet incorrectly classified as background |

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

The implementation includes numerical smoothing to handle zero
denominators.

Metrics are computed independently for each image and averaged across
the dataset.

Dice and IoU are prioritized because pixel accuracy can be inflated
by the larger background class.

[Metrics Implementation](src/pet_imagesegmentation_unet/training/metrics.py)

---

## 15. Experiment Tracking with MLflow

Five controlled experiments were conducted to investigate the effects
of optimizer choice, weight decay and loss functions.

### Experimental Design

| Experiment | Optimizer | Weight Decay | Loss | Resolution |
|---|---|---:|---|---|
| E1 — Baseline | Adam | 0 | BCE + Dice | 128 × 128 |
| E2 — AdamW | AdamW | 0.0001 | BCE + Dice | 128 × 128 |
| E2b — Adam WD | Adam | 0.0001 | BCE + Dice | 128 × 128 |
| E3 — Dice | Adam | 0 | Dice | 128 × 128 |
| E4 — BCE | Adam | 0 | BCE | 128 × 128 |

E2b was introduced to distinguish the effect of weight decay from the
choice of optimizer.

### Experiment Results

Results represent the best validation Dice checkpoint from each run
using the original threshold of 0.50.

| Experiment | Best Epoch | Validation Dice | Validation IoU |
|---|---:|---:|---:|
| **E1 — Baseline** | **20** | **86.26%** | **77.24%** |
| E2 — AdamW | 20 | 86.08% | 77.03% |
| E2b — Adam WD | 19 | 85.40% | 76.01% |
| E3 — Dice | 19 | 83.09% | 72.71% |
| E4 — BCE | 20 | 85.71% | 76.51% |

### Experiment Comparison

![Experiment Comparison](artifacts/images/experiment_comparison.png)

### Validation Dice Comparison

![Dice Comparison](artifacts/images/experiment_dice_comparison.png)

### Learning Curves

![Learning Curves](artifacts/images/experiment_learning_curves.png)

### Generalization Gap

![Generalization Gap](artifacts/images/generalization_gap.png)

### Key Findings

- Adam with combined BCE and Dice loss achieved the highest validation Dice.
- AdamW produced comparable performance.
- BCE alone achieved better validation overlap than Dice alone in these runs.
- The observed advantage of the baseline over AdamW was approximately
  0.18 percentage points.
- Multiple random seeds are needed to determine whether small performance
  differences are consistent.

### MLflow Tracking

The experiment workflow records:

- Hyperparameters
- Training and validation losses
- Segmentation metrics
- Learning rates
- Training duration
- Model checkpoints
- Experiment histories

### Selected Model

```text
E1_Baseline_seed_42
```

The selected baseline was subsequently used for threshold optimization,
statistical evaluation and ONNX conversion.

[Experiment Notebook](notebooks/03_Experiments.ipynb)

[Model Evaluation Notebook](notebooks/04_ModelEvolution.ipynb)

[Experiment Artifacts](artifacts/experiments/v1)

---

## 16. Threshold Optimization

The model produces a continuous foreground probability for each pixel.

$$
p_i = \frac{1}{1+e^{-z_i}}
$$

A decision threshold converts probabilities into binary predictions.

$$
\hat{y}_i =
\begin{cases}
1 & p_i \geq t \\
0 & p_i < t
\end{cases}
$$

### Optimization Strategy

- Minimum threshold of 0.10
- Maximum threshold of 0.90
- Step size of 0.05
- Optimization objective of maximum mean validation Dice
- Threshold selection performed exclusively on validation data

### Optimal Threshold

**Selected threshold: 0.45**

| Validation Metric | Threshold 0.50 | Threshold 0.45 |
|---|---:|---:|
| Dice | 86.26% | **86.29%** |
| IoU | 77.24% | **77.27%** |
| Precision | 86.00% | 85.38% |
| Recall | 88.42% | **89.11%** |

The selected threshold produced a small improvement in Dice while
increasing foreground recall.

### Threshold Analysis

![Threshold Optimization](artifacts/evaluation/threshold_optimization.png)

### Visual Comparison

![Threshold Predictions](artifacts/evaluation/threshold_predictions.png)

The optimized threshold is stored alongside the inference configuration
and reused during deployment.

[Threshold Optimization Notebook](notebooks/05_Threshold_optimization.ipynb)

[Threshold Results](artifacts/evaluation/threshold_results.csv)

[Optimal Threshold Configuration](artifacts/evaluation/optimal_threshold.json)

---

## 17. Statistical Evaluation

### Bootstrap Confidence Intervals

Bootstrap resampling was used to quantify uncertainty in test-set
performance estimates.

### Methodology

1. Evaluate the selected model on all 3,669 test images.
2. Calculate and store per-image segmentation metrics.
3. Sample 3,669 image-level observations with replacement.
4. Calculate the mean of each metric.
5. Repeat the procedure 10,000 times.
6. Estimate percentile-based 95% confidence intervals.

Images were used as the resampling unit to preserve spatial dependencies
between pixels within each photograph.

### Final Test Results

| Metric | Mean | 95% Confidence Interval |
|---|---:|---:|
| Dice | **85.79%** | 85.38%–86.19% |
| IoU | **76.75%** | 76.25%–77.26% |
| Precision | 84.91% | 84.43%–85.38% |
| Recall | 88.66% | 88.25%–89.06% |
| Pixel Accuracy | 92.58% | 92.35%–92.80% |

### Bootstrap Distribution

![Bootstrap Distribution](artifacts/evaluation/bootstrap_dice_distribution.png)

### Metric Confidence Intervals

![Confidence Intervals](artifacts/evaluation/metrics_confidence_intervals.png)

The intervals quantify image-sampling uncertainty for a fixed trained
model and threshold. They exclude uncertainty introduced by retraining
with different random seeds.

### Exploratory Failure Analysis

Additional analysis of the saved per-image results revealed:

| Statistic | Result |
|---|---:|
| Mean Dice | 85.79% |
| Median Dice | 89.40% |
| Images with Dice ≥ 0.90 | 1,706 |
| Images with Dice < 0.50 | 75 |

An exploratory breakdown across the 37 breeds also showed variation
in segmentation quality.

| Breed | Mean Dice |
|---|---:|
| Samoyed | 92.04% |
| British Shorthair | 90.61% |
| Newfoundland | 90.57% |
| Bengal | 80.21% |
| Miniature Pinscher | 75.15% |
| German Shorthaired | 74.46% |

These descriptive differences motivate further analysis of coat texture,
object size, background similarity and image composition.

They do not establish causal relationships between breed and segmentation
performance.

[Statistical Evaluation Notebook](notebooks/06_EvaluationStatistics.ipynb)

[Bootstrap Summary](artifacts/evaluation/bootstrap_summary.csv)

[Per-Image Evaluation Results](artifacts/evaluation/test_per_image_metrics.csv)

---

## 18. Inference Pipeline

The inference pipeline converts an uploaded photograph into a
segmentation result.

```mermaid
flowchart TD

    A[Input Image] --> B[Validate Image]
    B --> C[Convert to RGB]
    C --> D[Resize to 128 x 128]
    D --> E[Scale Pixel Values]
    E --> F[Convert to NCHW Float32]
    F --> G[ONNX Runtime]
    G --> H[Output Logits]
    H --> I[Sigmoid Activation]
    I --> J[Apply Threshold 0.45]
    J --> K[Restore Original Dimensions]

    K --> L[Binary Mask]
    K --> M[Segmentation Overlay]
    K --> N[Transparent PNG]
```

### Preprocessing

```python
image = image.resize(
    (128, 128),
    Image.Resampling.BILINEAR
)

image_array = np.asarray(image, dtype=np.float32)

image_array = image_array / 255.0

image_array = image_array.transpose(2, 0, 1)

image_array = image_array[None]

image_array = np.ascontiguousarray(image_array)
```

### Probability Conversion

```python
probabilities = 1 / (
    1 + np.exp(-np.clip(logits, -80, 80))
)
```

### Binary Mask Generation

```python
binary_mask = (
    probabilities >= 0.45
).astype(np.uint8)
```

### Background Removal

The predicted mask is converted into an alpha channel.

```python
alpha = binary_mask * 255
```

| Alpha Value | Interpretation |
|---|---|
| 0 | Fully transparent |
| 255 | Fully opaque |

The original RGB image is combined with the alpha channel to create
an RGBA image with a transparent background.

[Inference Notebook](notebooks/07_inference.ipynb)

[Postprocessing Implementation](src/pet_imagesegmentation_unet/inference/postprocess.py)

---

## 19. ONNX Conversion and Optimization

The selected PyTorch model was exported to ONNX to enable portable,
CPU-based inference with a smaller serving dependency set.

### Export Configuration

| Parameter | Value |
|---|---|
| Model Format | ONNX |
| Opset Version | 18 |
| Input Name | image |
| Output Name | logits |
| Input Layout | NCHW |
| Input Data Type | Float32 |
| Input Shape | 1 × 3 × 128 × 128 |
| Output Shape | 1 × 1 × 128 × 128 |
| Execution Provider | CPUExecutionProvider |
| Model Version | 1.0.0 |

### Numerical Equivalence

Outputs from PyTorch and ONNX Runtime were compared using the same
sample input.

| Metric | Result |
|---|---:|
| Maximum Absolute Difference | 6.03 × 10⁻⁶ |
| Mean Absolute Difference | 8.49 × 10⁻⁷ |
| Different Mask Pixels | 0 |
| Binary Mask Agreement | 100% |

![ONNX Equivalence](artifacts/onnx/onnx_equivalence.png)

The sampled comparison demonstrated numerical agreement between
the two inference implementations.

### CPU Latency Benchmark

Benchmark configuration:

- 10 warm-up iterations
- 100 measured iterations
- Batch size of 1
- Four CPU computation threads
- Identical model input

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| Mean Latency | 24.62 ms | **12.77 ms** |
| Median Latency | 17.54 ms | **12.06 ms** |
| Standard Deviation | 34.45 ms | **1.71 ms** |
| P95 Latency | 43.16 ms | **16.00 ms** |
| P99 Latency | 116.29 ms | **18.14 ms** |
| Sequential Throughput | 40.62 FPS | **78.32 FPS** |

![Latency Comparison](artifacts/onnx/latency_comparison.png)

### Performance Improvement

$$
Speedup = \frac{17.54}{12.06} \approx 1.45
$$

$$
Latency\ Reduction =
\frac{17.54-12.06}{17.54}\times100
\approx 31.2\%
$$

ONNX Runtime was selected for the deployed inference service.

### Model Artifacts

- [ONNX Model](artifacts/onnx/model.onnx)
- [Inference Configuration](artifacts/onnx/inference_config.json)
- [Benchmark Results](artifacts/onnx/benchmark_results.csv)
- [ONNX Benchmarking Notebook](notebooks/08_onnx_benchmarking.ipynb)
- [Export Implementation](src/pet_imagesegmentation_unet/inference/export_onnx.py)

---

## 20. FastAPI Backend

A modular REST API was developed using FastAPI to expose the segmentation
model through HTTP endpoints.

### Backend Structure

```text
api/
├── main.py
├── config.py
├── dependencies.py
├── routes/
│   ├── health.py
│   └── prediction.py
├── services/
│   └── inference.py
├── schemas/
│   └── response.py
└── utils/
    └── image.py
```

### API Design

- Modular routing
- Dependency injection
- Application lifespan management
- Reusable ONNX Runtime session
- Request and response validation
- In-memory image processing
- Configurable prediction threshold
- Automatic OpenAPI documentation
- Cross-origin resource sharing configuration

### Production Base URL

```text
https://container-app-0d28.ashywave-69bef371.polandcentral.azurecontainerapps.io
```

### Available Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Backend readiness |
| GET | `/api/v1/model/info` | Model metadata |
| POST | `/api/v1/predict` | Image segmentation |
| GET | `/docs` | Swagger documentation |
| GET | `/redoc` | ReDoc documentation |

### Health Check

```bash
curl https://container-app-0d28.ashywave-69bef371.polandcentral.azurecontainerapps.io/health
```

Example response:

```json
{
    "status": "ready",
    "model": "PetSegmentationUNet"
}
```

### Model Information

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

### Prediction Endpoint

**POST** `/api/v1/predict`

The endpoint accepts multipart form data.

| Parameter | Type | Required | Default |
|---|---|---|---|
| file | Image file | Yes | — |
| threshold | Float | No | 0.45 |
| output_type | String | No | remove_background |

### Supported Output Types

| Value | Output |
|---|---|
| `mask` | Binary segmentation mask |
| `overlay` | Segmentation visualization |
| `remove_background` | Transparent PNG |

### Example Prediction Request

Run from the repository root using the included sample photograph.

```bash
curl -X POST \
  "https://container-app-0d28.ashywave-69bef371.polandcentral.azurecontainerapps.io/api/v1/predict" \
  -F "file=@artifacts/inference/input/dog.jpg" \
  -F "threshold=0.45" \
  -F "output_type=remove_background" \
  --output prediction.png
```

### Python API Example

```python
import requests

from io import BytesIO
from PIL import Image

API_URL = (
    "https://container-app-0d28."
    "ashywave-69bef371.polandcentral.azurecontainerapps.io"
    "/api/v1/predict"
)

with open("artifacts/inference/input/dog.jpg", "rb") as file:

    response = requests.post(
        API_URL,
        files={"file": file},
        data={
            "threshold": 0.45,
            "output_type": "remove_background"
        },
        timeout=120
    )

response.raise_for_status()

result = Image.open(BytesIO(response.content))

result.save("prediction.png")

print(
    "Inference time:",
    response.headers.get("X-Inference-Ms"),
    "ms"
)
```

### Response Headers

| Header | Description |
|---|---|
| `Content-Type` | image/png |
| `X-Inference-Ms` | Model execution time |
| `X-Threshold` | Applied segmentation threshold |
| `Cache-Control` | no-store |

### Input Validation

| Constraint | Value |
|---|---|
| Supported File Formats | JPEG, PNG, WebP |
| Maximum File Size | 10 MiB |
| Maximum Image Resolution | 16 megapixels |
| Threshold Range | 0.0–1.0 |

### Error Handling

| HTTP Status | Description |
|---|---|
| 200 | Successful prediction |
| 413 | Image exceeds size limits |
| 415 | Unsupported or invalid image |
| 422 | Invalid request parameters |

[Backend Source Code](api)

---

## 21. Frontend Application

The frontend is implemented using HTML, CSS and vanilla JavaScript.

### Frontend Structure

```text
frontend/
├── index.html
├── style.css
├── app.js
├── api.js
└── config.js
```

### Features

- Image upload and preview
- Drag-and-drop interaction
- Adjustable segmentation threshold
- Output format selection
- Image rendering using browser Blob URLs
- Prediction download
- API health verification
- Inference time display
- Request timeout handling
- Error messages

### API Communication

The frontend communicates with the inference backend using the Fetch API
and multipart form data.

```javascript
const formData = new FormData();

formData.append("file", file);
formData.append("threshold", threshold);
formData.append("output_type", outputType);

const response = await fetch(
    `${CONFIG.API_BASE_URL}/api/v1/predict`,
    {
        method: "POST",
        body: formData
    }
);

const result = await response.blob();
```

### Production Configuration

```javascript
export const CONFIG = {

    API_BASE_URL:
        "https://container-app-0d28.ashywave-69bef371.polandcentral.azurecontainerapps.io",

    MAX_FILE_SIZE: 10 * 1024 * 1024,

    ALLOWED_FILE_TYPES: [
        "image/jpeg",
        "image/png",
        "image/webp"
    ],

    REQUEST_TIMEOUT: 60000
};
```

[Frontend Source Code](frontend)

---

## 22. Automated Testing

API integration tests were implemented using Pytest, HTTPX and FastAPI's
testing utilities.

### Test Coverage

- Health endpoint
- Model metadata retrieval
- Binary mask generation
- Segmentation overlay generation
- Background removal
- Invalid image handling
- Invalid threshold validation
- Missing image handling
- Unsupported output format handling

### Run Tests

```bash
uv run python -m pytest tests/test_api.py -v
```

### Test Results

```text
10 passed
```

The tests verify API behavior, response formats and request validation.

[API Test Suite](tests/test_api.py)

---

## 23. Docker Containerization

The backend is packaged into a Docker image to provide a reproducible
inference environment.

### Container Design

- Python 3.13 slim base image
- Separate inference dependencies
- ONNX Runtime CPU inference
- Non-root application user
- Docker health check
- Single Uvicorn worker
- Selective build context
- Model and inference configuration packaged together

### Training and Serving Dependencies

| Dependency | Training | Serving |
|---|:---:|:---:|
| PyTorch | ✓ | — |
| Torchvision | ✓ | — |
| MLflow | ✓ | — |
| Scikit-learn | ✓ | — |
| Jupyter | ✓ | — |
| ONNX Runtime | ✓ | ✓ |
| NumPy | ✓ | ✓ |
| Pillow | ✓ | ✓ |
| FastAPI | — | ✓ |
| Uvicorn | — | ✓ |
| Pydantic | — | ✓ |

### Build Docker Image

```bash
docker build -t petcut-api:1.0.0 .
```

### Run Docker Container

```bash
docker run -d \
    --name petcut-api-container \
    -p 8000:8000 \
    petcut-api:1.0.0
```

### Verify Container Health

```bash
curl http://localhost:8000/health
```

### Inspect Resource Consumption

```bash
docker stats petcut-api-container
```

### Pull Published Container Image

```bash
docker pull ghcr.io/arpit1507/pet-imagesegmentation-unet:latest
```

### Build for Linux AMD64

```bash
docker buildx build \
    --platform linux/amd64 \
    -t petcut-api:1.0.0 \
    --load .
```

[Dockerfile](Dockerfile)

[Production Dependencies](requirements_api.txt)

[Docker Ignore Configuration](.dockerignore)

---

## 24. Continuous Integration

GitHub Actions automates application testing, container validation and
image publishing.

### CI Workflow

```mermaid
flowchart TD

    A[Push or Pull Request] --> B[Checkout Repository]
    B --> C[Install Dependencies]
    C --> D[Run API Tests]
    D --> E[Build Docker Image]
    E --> F[Start Test Container]

    F --> G[Health Check]
    G --> H[Prediction Smoke Test]
    H --> I[Validate PNG Output]

    I --> J{Push to Main?}

    J -->|Yes| K[Publish to GHCR]
    J -->|No| L[Complete Validation]

    K --> M[Deploy Selected Image to Azure]
```

### Automated Validation

The main CI pipeline performs:

1. Repository checkout
2. Dependency installation
3. Automated API testing
4. Docker image creation
5. Container startup validation
6. Health endpoint testing
7. Prediction endpoint testing
8. PNG output verification
9. Container image publishing on successful pushes to `main`

### Container Image Versioning

Images are tagged using:

- `latest`
- Git commit SHA

Commit-specific tags provide traceability between application source
code and deployed container versions.

### Container Registries

| Registry | Purpose |
|---|---|
| GitHub Container Registry | Active backend deployment |
| Azure Container Registry | Additional image publishing workflow |

### Deployment Status

Continuous integration and container image publishing are automated.

Azure Container Apps revision updates and frontend uploads are currently
performed manually through Azure CLI.

### Workflow Files

- [CI and Container Publishing](.github/workflows/ci.yml)
- [Azure Container Registry Publishing](.github/workflows/build-acr.yml)

---

## 25. Azure Cloud Deployment

PetCut is deployed on Microsoft Azure using a separate frontend and
backend architecture.

### Infrastructure Overview

| Component | Azure Service |
|---|---|
| Frontend Hosting | Azure Blob Storage Static Website |
| Backend Hosting | Azure Container Apps |
| Inference Engine | ONNX Runtime CPU |
| Active Container Registry | GitHub Container Registry |
| Communication | HTTPS |
| Deployment Region | Poland Central |

### Backend Deployment

The FastAPI inference service runs inside an Azure Container App.

| Configuration | Value |
|---|---|
| Container App | container-app-0d28 |
| Resource Group | rg-petcut |
| Region | Poland Central |
| Container Port | 8000 |
| Ingress | External HTTP ingress with HTTPS |
| Application Server | Uvicorn |
| Inference Provider | CPUExecutionProvider |

Production backend:

[PetCut API](https://container-app-0d28.ashywave-69bef371.polandcentral.azurecontainerapps.io/)

### Frontend Deployment

The frontend is hosted using Azure Blob Storage's static website
hosting capability.

| Configuration | Value |
|---|---|
| Storage Account | petcutfrontend1507 |
| Resource Group | new_resource |
| Region | Poland Central |
| Storage Type | StorageV2 |
| Redundancy | Standard LRS |
| Index Document | index.html |
| Website Container | `$web` |
| HTTPS | Enabled |

Production frontend:

[PetCut Web Application](https://petcutfrontend1507.z36.web.core.windows.net/)

### Deploying a New Backend Revision

After a successful GitHub Actions build and container publication:

```bash
IMAGE_TAG=$(git rev-parse HEAD)

az containerapp update \
    --name container-app-0d28 \
    --resource-group rg-petcut \
    --image "ghcr.io/arpit1507/pet-imagesegmentation-unet:$IMAGE_TAG"
```

The selected commit must have a successfully published image.

### Deploying Frontend Updates

Prepare the public frontend files.

```bash
SITE_DIR=$(mktemp -d)

cp frontend/*.html frontend/*.css frontend/*.js "$SITE_DIR/"

if [ -d frontend/assets ]; then
    cp -R frontend/assets "$SITE_DIR/"
fi
```

Upload the website using Azure CLI.

```bash
az storage blob upload-batch \
    --account-name petcutfrontend1507 \
    --destination '$web' \
    --source "$SITE_DIR" \
    --overwrite true \
    --auth-mode login
```

These deployment commands require an authenticated Azure account with
the appropriate resource permissions.

### Cross-Origin Resource Sharing

The frontend and backend use separate Azure domains.

FastAPI CORS middleware explicitly permits requests from the deployed
frontend and local development origins.

```python
ALLOWED_ORIGINS = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "https://petcutfrontend1507.z36.web.core.windows.net"
]
```

### Deployment Verification

```bash
curl -i \
    -H "Origin: https://petcutfrontend1507.z36.web.core.windows.net" \
    https://container-app-0d28.ashywave-69bef371.polandcentral.azurecontainerapps.io/health
```

Expected response header:

```text
access-control-allow-origin: https://petcutfrontend1507.z36.web.core.windows.net
```

### Cloud Cost Optimization

The infrastructure was designed for low-traffic demonstration workloads.

Cost-conscious design decisions include:

- CPU-based inference
- Lightweight U-Net architecture
- ONNX Runtime
- Consumption-based container hosting
- Static frontend hosting
- Separate inference dependencies
- Single-worker application configuration
- In-memory prediction processing

Actual Azure charges depend on resource configuration, storage,
requests, active compute time and network usage.

---

## 26. Deployment Challenges and Solutions

Several engineering challenges were encountered throughout development
and deployment.

| Challenge | Root Cause | Solution |
|---|---|---|
| Missing segmentation masks | Hidden metadata files and incorrect extensions | Generate paths from official image IDs |
| Image-mask misalignment | Independent random transformations | Apply synchronized torchvision v2 transforms |
| Invalid segmentation labels | Inappropriate mask interpolation | Use typed masks and nearest-neighbor interpolation |
| Foreground imbalance | Dominant background pixels | Evaluate Dice and IoU alongside accuracy |
| Limited local hardware | Training and container resource requirements | Compact U-Net and cloud-based CI builds |
| Large inference dependencies | Including the training stack during serving | Export model to ONNX |
| Azure regional restrictions | Student subscription deployment policy | Select permitted regions and alternative Azure services |
| Static Web Apps unavailable | No overlap with permitted deployment regions | Use Azure Blob Storage static website hosting |
| Storage upload failure | Missing data-plane permissions | Configure Azure RBAC permissions |
| Frontend API unavailable | Incorrect production API URL | Update frontend configuration |
| Browser requests blocked | Missing production CORS origin | Configure FastAPI CORS middleware |
| Incorrect backend deployment | Identical application names across resource groups | Verify resource group, hostname and deployed revision |

### Key Engineering Lessons

- Dataset integrity should be validated before training.
- Model evaluation should reflect the intended application.
- Inference preprocessing must remain consistent with training.
- Model execution latency differs from end-to-end application latency.
- Successful container publishing does not automatically update a running application.
- Cloud resource names must be interpreted within their deployment scope.
- Browser-based testing is necessary when frontend and backend services
  use separate domains.

---

## 27. Project Structure

The following structure highlights the main project components and
selected generated artifacts.

```text
pet-imagesegmentation-unet/
│
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── build-acr.yml
│
├── api/
│   ├── main.py
│   ├── config.py
│   ├── dependencies.py
│   ├── routes/
│   │   ├── health.py
│   │   └── prediction.py
│   ├── services/
│   │   └── inference.py
│   ├── schemas/
│   │   └── response.py
│   └── utils/
│       └── image.py
│
├── artifacts/
│   ├── images/
│   ├── experiments/
│   │   └── v1/
│   │       ├── E1_Baseline_seed_42/
│   │       ├── E2_AdamW_seed_42/
│   │       ├── E2b_Adam_WeightDecay_seed_42/
│   │       ├── E3_Dice_seed_42/
│   │       └── E4_BCE_seed_42/
│   ├── evaluation/
│   │   ├── bootstrap_summary.csv
│   │   ├── bootstrap_distributions.npz
│   │   ├── optimal_threshold.json
│   │   ├── threshold_results.csv
│   │   └── test_per_image_metrics.csv
│   ├── inference/
│   │   ├── input/
│   │   └── predictions/
│   └── onnx/
│       ├── model.onnx
│       ├── inference_config.json
│       └── benchmark_results.csv
│
├── config/
│   └── config.yaml
│
├── data/
│   └── raw/
│       └── oxford-iiit-pet/
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   ├── api.js
│   └── config.js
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
│       │   ├── download.py
│       │   ├── dataset.py
│       │   ├── dataloader.py
│       │   └── transforms.py
│       ├── models/
│       │   ├── blocks.py
│       │   └── unet.py
│       ├── training/
│       │   ├── train.py
│       │   ├── losses.py
│       │   └── metrics.py
│       └── inference/
│           ├── predict.py
│           ├── postprocess.py
│           └── export_onnx.py
│
├── tests/
│   └── test_api.py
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

The raw dataset, local MLflow database and PyTorch training checkpoints
are generated locally and are excluded from the primary repository
distribution.

The exported ONNX model is included for inference.

---

## 28. Local Installation and Usage

### Prerequisites

- Python 3.13
- Git
- uv or pip
- Docker (optional)
- Azure CLI (optional, for deployment)

### Step 1 — Clone the Repository

```bash
git clone https://github.com/arpit1507/pet-imagesegmentation-unet.git

cd pet-imagesegmentation-unet
```

### Step 2 — Install Dependencies

#### Option A — Full Development Environment

```bash
uv sync
```

Activate the virtual environment.

macOS or Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

#### Option B — Inference-Only Environment

```bash
python -m venv .venv
```

Activate the environment and install the API dependencies.

```bash
python -m pip install -r requirements_api.txt
```

The inference-only installation uses the included ONNX model and
does not require downloading the training dataset.

### Step 3 — Start the Backend

```bash
python -m uvicorn api.main:app \
    --host 127.0.0.1 \
    --port 8000 \
    --reload
```

### Step 4 — Configure Local Frontend

Update the API base URL in `frontend/config.js`.

```javascript
API_BASE_URL: "http://127.0.0.1:8000",
```

### Step 5 — Start the Frontend

Open a second terminal in the repository root.

```bash
python -m http.server 5500 \
    --directory frontend
```

### Local Application URLs

| Service | URL |
|---|---|
| Frontend | [http://127.0.0.1:5500](http://127.0.0.1:5500) |
| Backend | [http://127.0.0.1:8000](http://127.0.0.1:8000) |
| Health Check | [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) |
| Swagger UI | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) |
| ReDoc | [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc) |

### Step 6 — Run Automated Tests

Using the full development environment:

```bash
uv run python -m pytest tests/test_api.py -v
```

### Step 7 — Download the Training Dataset

Training and experimentation require the Oxford-IIIT Pet Dataset.

From the project root:

```bash
python -c "from torchvision.datasets import OxfordIIITPet; OxfordIIITPet(root='data/raw', split='trainval', target_types='segmentation', download=True)"
```

### Step 8 — Train the Model

```bash
python -m src.pet_imagesegmentation_unet.training.train
```

Training parameters can be modified in [config.yaml](config/config.yaml).

### Step 9 — Launch Jupyter

```bash
uv run jupyter notebook
```

### Step 10 — Run Experiments and Evaluation

| Notebook | Purpose |
|---|---|
| [01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) | Dataset exploration |
| [02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb) | Preprocessing and augmentation |
| [03_Experiments.ipynb](notebooks/03_Experiments.ipynb) | Controlled training experiments |
| [04_ModelEvolution.ipynb](notebooks/04_ModelEvolution.ipynb) | Comparative model evaluation |
| [05_Threshold_optimization.ipynb](notebooks/05_Threshold_optimization.ipynb) | Decision threshold selection |
| [06_EvaluationStatistics.ipynb](notebooks/06_EvaluationStatistics.ipynb) | Statistical evaluation |
| [07_inference.ipynb](notebooks/07_inference.ipynb) | Background removal and visualization |
| [08_onnx_benchmarking.ipynb](notebooks/08_onnx_benchmarking.ipynb) | ONNX numerical validation and benchmarking |

The repository includes saved experiment histories and completion markers.
Reproducing training runs requires generating fresh PyTorch checkpoints.

### Step 11 — Launch MLflow

Start the MLflow interface using the tracking database configured
in the experiment notebook.

```bash
mlflow ui --backend-store-uri sqlite:///notebooks/mlflow.db
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

### Step 12 — Export the Model

After generating the selected E1 checkpoint and threshold configuration:

```bash
python -m src.pet_imagesegmentation_unet.inference.export_onnx
```

The export script expects the following files:

```text
artifacts/experiments/v1/E1_Baseline_seed_42/best_model.pth
artifacts/experiments/v1/E1_Baseline_seed_42/config.yaml
artifacts/evaluation/optimal_threshold.json
```

Generated inference artifacts:

```text
artifacts/onnx/model.onnx
artifacts/onnx/inference_config.json
```

---

## 29. Limitations

### Model Limitations

- Training is limited to cat and dog photographs.
- Input resolution of 128 × 128 limits fine-detail recovery.
- Thin legs, fur, ears and tails can be partially removed.
- Similar foreground and background colors can reduce segmentation quality.
- The binary model cannot distinguish individual animals in a group.
- Binary masks cannot represent fine-grained transparency.
- Resizing to a square can distort the original aspect ratio.

### Statistical Limitations

- Experiments were conducted using a single random seed.
- Bootstrap intervals capture test-image sampling uncertainty.
- Training variability across random initializations remains unquantified.
- Breed-level performance differences require additional investigation.
- Generalization to external datasets has yet to be established.

### Application Limitations

- Cold starts may increase initial response time.
- CPU resources limit concurrent inference capacity.
- The application currently processes individual images.
- Public API access does not require user authentication.
- Rate limiting and production monitoring remain future improvements.
- Local benchmark results may differ from deployed API performance.

---

## 30. Future Improvements

### Model Development

- [ ] Evaluate 256 × 256 input resolution
- [ ] Compare pretrained encoder architectures
- [ ] Evaluate U-Net++ and Attention U-Net
- [ ] Explore boundary-aware loss functions
- [ ] Investigate image matting for finer transparency
- [ ] Evaluate additional segmentation datasets

### Statistical Evaluation

- [ ] Repeat experiments across multiple random seeds
- [ ] Perform paired bootstrap model comparisons
- [ ] Conduct detailed breed-wise error analysis
- [ ] Evaluate boundary F1 score
- [ ] Investigate probability calibration
- [ ] Evaluate robustness under distribution shifts

### Inference Optimization

- [ ] Evaluate ONNX quantization
- [ ] Benchmark deployed end-to-end latency
- [ ] Measure cold-start performance
- [ ] Evaluate concurrent request handling
- [ ] Profile peak memory consumption

### MLOps and Cloud Engineering

- [ ] Automate Azure Container Apps revision deployment
- [ ] Automate Azure Blob Storage frontend deployment
- [ ] Implement GitHub Actions authentication using Azure OIDC
- [ ] Introduce automated deployment smoke tests
- [ ] Implement model version management
- [ ] Add production monitoring
- [ ] Configure infrastructure as code
- [ ] Review and consolidate redundant Azure resources

### Application Development

- [ ] Batch image processing
- [ ] Before-and-after comparison slider
- [ ] Custom background replacement
- [ ] API rate limiting
- [ ] User authentication
- [ ] Mobile interface enhancements

---

## 31. References

### Research Papers

- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)

### Dataset

- [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)

### Machine Learning

- [PyTorch](https://pytorch.org/)
- [Torchvision](https://pytorch.org/vision/stable/)
- [MLflow](https://mlflow.org/)
- [ONNX](https://onnx.ai/)
- [ONNX Runtime](https://onnxruntime.ai/)

### Application Development

- [FastAPI](https://fastapi.tiangolo.com/)
- [Uvicorn](https://www.uvicorn.org/)
- [Pillow](https://pillow.readthedocs.io/)
- [Pytest](https://docs.pytest.org/)

### Cloud and MLOps

- [Docker](https://www.docker.com/)
- [GitHub Actions](https://docs.github.com/en/actions)
- [GitHub Container Registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)
- [Azure Container Apps](https://learn.microsoft.com/en-us/azure/container-apps/)
- [Azure Blob Storage Static Website Hosting](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blob-static-website)

---

## 32. Author

**Arpit Agrawal**

M.Sc. Data Science  
TU Dortmund University, Germany

Areas of interest:

- Machine Learning
- Deep Learning
- Computer Vision
- Statistical Learning
- MLOps
- Applied Artificial Intelligence

[GitHub](https://github.com/arpit1507) ·
[Live Application](https://petcutfrontend1507.z36.web.core.windows.net/) ·
[Project Repository](https://github.com/arpit1507/pet-imagesegmentation-unet)

---

If you found this project useful, consider giving the repository a star.
