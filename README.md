# Pet Image Segmentation using U-Net

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Inference-blue)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

A binary semantic segmentation project developed using a custom U-Net architecture in PyTorch to identify pets, generate segmentation masks and remove image backgrounds.

The project covers data exploration, preprocessing, deep learning model development, experiment tracking, statistical evaluation, reusable inference pipelines, ONNX conversion and performance benchmarking.

The trained model is prepared for browser-based inference and cloud deployment.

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

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Technology Stack](#technology-stack)
- [Project Workflow](#project-workflow)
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
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Key Engineering Decisions](#key-engineering-decisions)
- [Limitations](#limitations)
- [Development Roadmap](#development-roadmap)
- [References](#references)

---

## Problem Statement

Semantic segmentation assigns a semantic class to every pixel within an image.

The objective of this project is to develop a lightweight deep learning model capable of separating foreground pets from their surrounding backgrounds across different breeds, environments, orientations and lighting conditions.

The resulting segmentation masks can be used for applications such as background removal, image editing and foreground extraction.

| Input | Output |
|---|---|
| RGB pet image | Binary segmentation mask |
| 3 × 128 × 128 | 1 × 128 × 128 |

### Class Representation

- **0** — Background
- **1** — Foreground (Pet)

---

## Project Objectives

- Implement U-Net from scratch using PyTorch.
- Develop a modular and reusable data processing pipeline.
- Preserve spatial alignment between images and segmentation masks.
- Investigate different optimizers and loss functions.
- Track machine learning experiments using MLflow.
- Optimize the segmentation decision threshold.
- Quantify performance uncertainty using bootstrap confidence intervals.
- Develop a reusable inference pipeline.
- Implement automatic background removal.
- Convert the trained model into ONNX format.
- Validate numerical equivalence across inference runtimes.
- Benchmark inference latency and throughput.
- Prepare the model for lightweight cloud deployment.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow, Torchvision v2 |
| Visualization | Matplotlib |
| Experiment Tracking | MLflow |
| Configuration Management | YAML, JSON |
| Statistical Evaluation | Bootstrap Resampling |
| Model Serialization | PyTorch, ONNX |
| Inference Engine | ONNX Runtime |
| Dependency Management | uv, pip |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |
| Training Hardware | Apple Silicon MPS |
| Inference Benchmarking | CPU |

---

## Project Workflow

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
    O -. Planned .-> P["Web Application"]
    P -. Planned .-> Q["Azure Deployment"]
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

![Resolution Comparison](artifacts/images/resized_images_masks_overlay.webp)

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

![Interpolation Comparison](artifacts/images/interpolation_comparison.webp)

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

```python
Images: torch.Size([16, 3, 128, 128])
Masks:  torch.Size([16, 1, 128, 128])
```

---

## Data Augmentation

Data augmentation was introduced to improve model generalization and expose the network to variations in image appearance.

Geometric transformations were synchronized between images and segmentation masks to preserve pixel-level correspondence.

### Horizontal Flip

![Horizontal Flip](artifacts/images/horizontal_flip_transformation.webp)

Horizontal flipping introduces variation in pet orientation.

### Random Rotation

![Random Rotation](artifacts/images/random_rotation_transformation.webp)

Random rotation exposes the model to different object orientations.

### Photometric Distortion

![Photometric Distortion](artifacts/images/photometric_distortion_transformation.webp)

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
| E3 | Adam | Dice | 128 × 128 | 0.8309 |
| E4 | Adam | BCE | 128 × 128 | 0.8571 |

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

- Automatic CUDA, MPS and CPU device selection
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

- Reduce inference runtime dependencies.
- Enable execution outside the original PyTorch environment.
- Support browser-based inference.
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

Results are specific to the measured hardware and runtime configuration. Browser-based performance requires independent benchmarking.

[View Benchmark Results](artifacts/onnx/benchmark_results.csv)

---

## Project Structure

```text
pet-imagesegmentation-unet/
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
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

Raw datasets, training checkpoints and local MLflow tracking databases are excluded from version control.

---

## Installation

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

### 3. Prepare the Dataset

The Oxford-IIIT Pet dataset can be downloaded using Torchvision.

```python
from torchvision.datasets import OxfordIIITPet

dataset = OxfordIIITPet(
    root="data/raw",
    split="trainval",
    target_types="segmentation",
    download=True
)
```

### 4. Run Training

```bash
python -m src.pet_imagesegmentation_unet.training.train
```

### 5. Launch MLflow

```bash
mlflow ui
```

Open the experiment dashboard at:

[http://127.0.0.1:5000](http://127.0.0.1:5000)

### 6. Run Experiments and Evaluation

```bash
jupyter lab
```

The notebooks cover the following stages.

| Notebook | Purpose |
|---|---|
| `01_data_exploration.ipynb` | Dataset exploration |
| `02_preprocessing.ipynb` | Preprocessing and augmentation |
| `03_Experiments.ipynb` | Model experimentation |
| `04_ModelEvolution.ipynb` | Model evaluation and analysis |
| `05_Threshold_optimization.ipynb` | Decision threshold optimization |
| `06_EvaluationStatistics.ipynb` | Bootstrap confidence intervals |
| `07_inference.ipynb` | Image segmentation and background removal |
| `08_onnx_benchmarking.ipynb` | ONNX validation and performance benchmarking |

The PyTorch evaluation and inference notebooks require a trained checkpoint and its corresponding experiment configuration.

### 7. Export the Model to ONNX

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
| Separate postprocessing module | Improve modularity |
| Gradient-free inference | Reduce inference overhead |
| RGBA image generation | Preserve background transparency |
| ONNX serialization | Support portable inference |
| Numerical equivalence testing | Validate model conversion |
| Latency benchmarking | Quantify inference performance |
| External inference configuration | Maintain consistent deployment parameters |

---

## Limitations

- The 128 × 128 input resolution limits fine boundary reconstruction.
- Boundary pixels are assigned to the background during preprocessing.
- Binary masks cannot accurately represent partially transparent fur.
- Resizing images to a square resolution may distort their original aspect ratios.
- The model does not distinguish individual pet instances.
- Performance on out-of-distribution images requires further evaluation.
- Additional training seeds are required to establish the consistency of experimental differences.
- The model has no explicit mechanism for rejecting images without pets.
- ONNX numerical equivalence has been verified on a limited sample.
- Inference benchmarks are hardware-specific and exclude end-to-end application overhead.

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

### Deployment

- [ ] Interactive image segmentation application
- [ ] Drag-and-drop image uploads
- [ ] ONNX Runtime Web integration
- [ ] Browser-based inference
- [ ] Adjustable decision threshold
- [ ] Transparent PNG downloads
- [ ] Browser inference benchmarking
- [ ] Azure Static Web Apps deployment
- [ ] Automated deployment using GitHub Actions

---

## Planned Deployment Architecture

The project aims to support browser-based inference using ONNX Runtime Web and Azure Static Web Apps.

```mermaid
flowchart TD
    A["GitHub Repository"] --> B["GitHub Actions"]
    B --> C["Azure Static Web Apps"]
    C --> D["Web Application"]
    D --> E["User Image Selection"]
    E --> F["JavaScript Preprocessing"]
    F --> G["ONNX Runtime Web"]
    G --> H["U-Net Inference"]
    H --> I["Sigmoid and Thresholding"]
    I --> J["Segmentation Mask"]
    J --> K["Background Removal"]
    J --> L["Segmentation Overlay"]
    J --> M["PNG Download"]
```

The planned architecture performs inference on the user's device, reducing server-side computational requirements and allowing image processing directly within the browser.

---

## References

- [U-Net — Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- [PyTorch Documentation](https://pytorch.org/)
- [Torchvision Documentation](https://pytorch.org/vision/stable/index.html)
- [MLflow](https://mlflow.org/)
- [ONNX](https://onnx.ai/)
- [ONNX Runtime](https://onnxruntime.ai/)

---

## Author

**Arpit Anil Agrawal**

M.Sc. Data Science  
TU Dortmund University, Germany

[GitHub](https://github.com/arpit1507)