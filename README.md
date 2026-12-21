# Pet Image Segmentation using U-Net

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

A binary semantic segmentation project built using PyTorch and a custom
U-Net architecture to separate pets from their surrounding backgrounds.

The project covers data exploration, preprocessing, synchronized
augmentation, model development, experiment tracking, threshold
optimization and statistical evaluation.

## Key Results

| Metric | Test Performance |
|---|---:|
| Dice Score | 85.79% |
| Intersection over Union | 76.75% |
| Precision | 84.91% |
| Recall | 88.66% |
| Pixel Accuracy | 92.58% |
| Optimal Decision Threshold | 0.45 |
| Trainable Parameters | 1,942,577 |

The final model was evaluated on 3,669 held-out test images.
Statistical uncertainty was estimated using 10,000 bootstrap resamples.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Technology Stack](#technology-stack)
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
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Future Improvements](#future-improvements)

---

## Problem Statement

Semantic segmentation assigns a class label to every pixel in an image.

The objective of this project is to develop a deep learning model capable
of distinguishing foreground pets from background regions across
different breeds, lighting conditions, orientations and environments.

The model receives an RGB image and generates a binary segmentation mask.

| Input | Output |
|---|---|
| RGB pet image | Binary segmentation mask |
| 3 × 128 × 128 | 1 × 128 × 128 |

### Class Representation

- 0 — Background
- 1 — Foreground (Pet)

---

## Project Objectives

- Implement U-Net from scratch using PyTorch.
- Develop a modular data processing pipeline.
- Preserve spatial alignment between images and segmentation masks.
- Investigate different optimization strategies and loss functions.
- Track machine learning experiments using MLflow.
- Optimize the segmentation decision threshold.
- Estimate model performance uncertainty using bootstrapping.
- Prepare the model for efficient inference and cloud deployment.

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
| Configuration Management | YAML |
| Statistical Evaluation | NumPy, Bootstrap Resampling |
| Version Control | Git, GitHub |
| Training Hardware | Apple Silicon MPS |

---

## Dataset

The project uses the Oxford-IIIT Pet Dataset.

[Official Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)

The dataset contains pet images across 37 different breeds with
pixel-level segmentation annotations.

### Dataset Distribution

| Dataset | Images |
|---|---:|
| Training | 2,944 |
| Validation | 736 |
| Testing | 3,669 |
| Total | 7,349 |

The official training and validation partition was divided using
an 80:20 split with a fixed random seed of 42.

The official test partition was reserved for final evaluation.

### Original Trimap Representation

| Pixel Value | Description |
|---|---|
| 1 | Foreground |
| 2 | Background |
| 3 | Boundary / Unclassified |

The original trimaps were converted into binary segmentation masks
by retaining foreground pixels and assigning all remaining pixels
to the background.

```python
binary_mask = (mask == 1).astype(np.uint8)
```

This simplifies the task into binary semantic segmentation.

---

## Data Exploration

Exploratory analysis was conducted to understand the dataset structure
and identify preprocessing requirements.

### Investigations

- Image and annotation availability
- Training and testing distribution
- Image dimensions and aspect ratios
- Unique segmentation mask values
- Foreground and background representation
- Image-mask alignment
- File integrity and hidden metadata files
- Impact of image resolution on segmentation masks

### Image Resolution Analysis

Different image resolutions were compared to understand the trade-off
between computational requirements and segmentation detail.

![Resolution Comparison](artifacts/images/resized_images_masks_overlay.webp)

| Resolution | Characteristics |
|---|---|
| 64 × 64 | Low computational cost with reduced spatial detail |
| 128 × 128 | Selected baseline resolution |
| 256 × 256 | Greater spatial detail and memory requirements |
| 512 × 512 | Higher computational requirements |

A resolution of 128 × 128 was selected for the baseline architecture
to support efficient experimentation on local hardware.

---

## Data Preprocessing

A custom PyTorch Dataset and DataLoader pipeline was developed to
handle image loading, mask conversion and transformations.

### Preprocessing Pipeline

1. Load the RGB image.
2. Load the corresponding segmentation trimap.
3. Convert the trimap into a binary mask.
4. Resize the image and mask.
5. Apply synchronized geometric transformations.
6. Apply image-specific photometric transformations.
7. Convert images and masks into tensors.
8. Construct training, validation and testing batches.

### Interpolation Strategy

Different interpolation methods were selected according to the
type of input.

| Data | Interpolation |
|---|---|
| RGB Image | Bilinear |
| Segmentation Mask | Nearest Neighbor |

![Interpolation Comparison](artifacts/images/interpolation_comparison.webp)

Bilinear interpolation provides smooth transitions between image pixels.

Nearest-neighbor interpolation preserves discrete segmentation labels
and avoids introducing intermediate class values.

### Tensor Representation

| Tensor | Shape | Value Range |
|---|---|---|
| Image | (3, 128, 128) | [0, 1] |
| Mask | (1, 128, 128) | {0, 1} |

---

## Data Augmentation

Data augmentation was introduced to improve model generalization
and expose the network to variations in image appearance.

Geometric transformations were synchronized between images and masks
to preserve pixel-level correspondence.

### Horizontal Flip

![Horizontal Flip](artifacts/images/horizontal_flip_transformation.webp)

Horizontal flipping introduces variation in pet orientation.

### Random Rotation

![Random Rotation](artifacts/images/random_rotation_transformation.webp)

Random rotation improves exposure to different object orientations.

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

The project implements a custom U-Net architecture consisting of
an encoder, bottleneck, decoder and skip connections.

The architecture contains approximately 1.94 million trainable parameters.

### Architecture Overview

```mermaid
flowchart TD
    A["RGB Image"] --> B["Encoder 1"]
    B --> C["Encoder 2"]
    C --> D["Encoder 3"]
    D --> E["Encoder 4"]
    E --> F["Bottleneck"]
    F --> G["Decoder 4"]
    G --> H["Decoder 3"]
    H --> I["Decoder 2"]
    I --> J["Decoder 1"]
    J --> K["1x1 Convolution"]
    K --> L["Segmentation Logits"]

    E -. Skip Connection .-> G
    D -. Skip Connection .-> H
    C -. Skip Connection .-> I
    B -. Skip Connection .-> J
```

### Convolution Block

Each convolution block consists of two consecutive convolution
operations with batch normalization and ReLU activation.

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

The encoder extracts hierarchical features while progressively
reducing spatial resolution.

Each encoder block contains:

- Double convolution block
- Batch normalization
- ReLU activation
- Max pooling
- Skip connection output

### Bottleneck

The bottleneck processes the deepest feature representation and
captures high-level contextual information.

### Decoder

The decoder progressively restores spatial resolution using
transposed convolutions.

Features from the corresponding encoder stages are concatenated
with upsampled decoder features.

### Skip Connections

Skip connections preserve spatial information that may be lost
during downsampling.

They help reconstruct object boundaries and fine-grained structures.

### Output Layer

A 1 × 1 convolution maps the final feature representation into
a single-channel logit map.

Sigmoid activation converts logits into foreground probabilities
during inference and metric calculation.

---

## Loss Functions

Multiple loss functions were investigated to understand their
influence on segmentation performance.

### Binary Cross Entropy

Binary Cross Entropy evaluates pixel-level classification errors.

$$
L_{BCE} =
-\frac{1}{N}\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
$$

The implementation uses BCEWithLogitsLoss for numerical stability.

### Dice Loss

Dice Loss directly optimizes foreground overlap.

$$
L_{Dice} =
1-\frac{2\sum_i p_i y_i+\epsilon}
{\sum_i p_i+\sum_i y_i+\epsilon}
$$

### Combined BCE and Dice Loss

The baseline combines pixel-level classification supervision
with region-level overlap optimization.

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

Dice was selected as the primary model selection metric because
the objective focuses on foreground segmentation quality.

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

Before full training, the model was trained repeatedly on a small
batch to verify that the architecture and optimization pipeline
could learn the supplied examples.

| Step | Loss | Dice | IoU |
|---:|---:|---:|---:|
| 10 | 0.4883 | 0.8381 | 0.7356 |
| 30 | 0.3731 | 0.9512 | 0.9092 |
| 50 | 0.3205 | 0.9620 | 0.9286 |
| 70 | 0.2773 | 0.9725 | 0.9477 |
| 100 | 0.2224 | 0.9790 | 0.9598 |

This diagnostic provided evidence that the network could learn
the training examples and that gradients were propagating correctly.

These scores represent a memorization test and are excluded from
generalization performance reporting.

---

## Experiment Tracking

MLflow was incorporated into the experimentation workflow to
organize training runs and compare model configurations.

### Tracked Information

- Experiment configuration
- Optimizer
- Learning rate
- Loss function
- Training loss
- Validation loss
- Dice score
- Intersection over Union
- Model checkpoints
- Training duration

### Experiment Results

| Experiment | Optimizer | Loss | Best Validation Dice |
|---|---|---|---:|
| E1 — Baseline | Adam | BCE + Dice | **0.8626** |
| E2 | AdamW | BCE + Dice | 0.8608 |
| E3 | Adam | Dice | 0.8309 |
| E4 | Adam | BCE | 0.8571 |

### Observations

- The baseline achieved the highest observed validation Dice.
- AdamW produced comparable validation performance.
- Dice Loss alone achieved the lowest score among these configurations.
- Combining BCE and Dice achieved better observed validation
  performance than either individual loss.

The experiments represent individual training runs. Additional
random seeds would be required to establish the consistency of
these differences.

### Selected Model

The E1 baseline was selected for subsequent threshold optimization
and final evaluation.

---

## Threshold Optimization

The segmentation model produces foreground probabilities through
sigmoid activation.

A decision threshold converts these probabilities into binary masks.

$$
\hat{y}_i =
\begin{cases}
1 & p_i \geq t \\
0 & p_i < t
\end{cases}
$$

A grid search was conducted on the validation dataset to determine
the threshold maximizing mean per-image Dice.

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
| Optimized | 0.45 | 0.862865 |

The optimized threshold improved validation Dice by approximately
0.029 percentage points.

The small improvement indicates that the default threshold was
already close to the observed optimum.

### Threshold Analysis

![Threshold Optimization](artifacts/evaluation/threshold_optimization.png)

### Segmentation Predictions at Different Thresholds

![Threshold Predictions](artifacts/evaluation/threshold_predictions.png)

The selected threshold was saved independently of the trained model
to support reproducible inference.

---

## Statistical Evaluation

The selected model and decision threshold were evaluated on the
held-out test dataset containing 3,669 images.

### Bootstrap Confidence Intervals

Non-parametric bootstrap resampling was used to quantify uncertainty
in the estimated test performance.

### Methodology

1. Calculate individual segmentation metrics for every test image.
2. Sample 3,669 image-level observations with replacement.
3. Calculate the mean metric for each bootstrap sample.
4. Repeat the procedure 10,000 times.
5. Estimate confidence intervals using the percentile method.

Images were treated as the sampling unit to account for spatial
dependence between pixels within the same image.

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

The selected model achieved a mean test Dice score of 85.79%,
with a 95% bootstrap confidence interval of approximately
85.38% to 86.19%.

Recall exceeded precision, indicating that the model captured
a relatively high proportion of foreground pixels while also
including some background regions in its predictions.

The confidence intervals quantify image sampling uncertainty
conditional on the selected checkpoint.

They exclude uncertainty associated with training initialization,
hyperparameter selection and distribution shifts.

---

## Project Structure

```text
pet-imagesegmentation-unet/
│
├── artifacts/
│   ├── images/
│   ├── experiments/
│   └── evaluation/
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
│   ├── 04_threshold_optimization.ipynb
│   └── 05_statistical_evaluation.ipynb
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
│       ├── evaluation/
│       └── inference/
│
├── .gitignore
└── README.md
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/arpit1507/pet-imagesegmentation-unet.git

cd pet-imagesegmentation-unet
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv

source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install torch torchvision numpy pandas matplotlib \
    pillow scikit-learn pyyaml tqdm mlflow jupyter
```

### 4. Prepare the Dataset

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

### 5. Run Training

```bash
python -m src.pet_imagesegmentation_unet.training.train
```

### 6. Launch MLflow

```bash
mlflow ui
```

Open the MLflow dashboard at:

http://127.0.0.1:5000

### 7. Run Evaluation

```bash
jupyter lab
```

Execute the evaluation notebooks in order.

- `04_threshold_optimization.ipynb`
- `05_statistical_evaluation.ipynb`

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

---

## Limitations

- Input resolution of 128 × 128 limits fine boundary reconstruction.
- Boundary pixels are assigned to the background during preprocessing.
- Experiments require additional random seeds for stronger comparisons.
- Performance on images outside the Oxford-IIIT Pet distribution
  remains unverified.
- The current model performs binary segmentation and does not
  distinguish between individual pet instances.

---

## Future Improvements

### Model Evaluation

- [ ] Paired bootstrap model comparison
- [ ] Breed-wise performance analysis
- [ ] Failure case visualization
- [ ] Multi-seed experimentation

### Inference and Optimization

- [ ] Modular inference pipeline
- [ ] ONNX model conversion
- [ ] PyTorch and ONNX numerical equivalence testing
- [ ] Inference latency benchmarking

### Deployment

- [ ] Interactive image segmentation application
- [ ] Azure cloud deployment
- [ ] Automated deployment using GitHub Actions

---

## References

- [U-Net Research Paper](https://arxiv.org/abs/1505.04597)
- [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- [PyTorch](https://pytorch.org/)
- [Torchvision](https://pytorch.org/vision/stable/index.html)
- [MLflow](https://mlflow.org/)

---

## Author

**Arpit Anil Agrawal**

M.Sc. Data Science  
TU Dortmund University, Germany

[GitHub](https://github.com/arpit1507)