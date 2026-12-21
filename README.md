# Pet Image Segmentation using U-Net

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Task](https://img.shields.io/badge/Task-Semantic%20Segmentation-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

A computer vision and MLOps project implementing a lightweight U-Net architecture from scratch in PyTorch for binary semantic segmentation of cats and dogs using the Oxford-IIIT Pet Dataset.

The project covers dataset acquisition, exploratory data analysis, preprocessing, synchronized data augmentation, neural network architecture design, custom loss functions, evaluation metrics, automated training and systematic experimentation using MLflow.

The best verified experimental configuration achieved a **validation Dice Score of 86.26% and an Intersection over Union (IoU) of 77.24%**, using approximately 1.94 million trainable parameters.

## Project Highlights

| Component | Details |
|-----------|---------|
| Architecture | U-Net implemented from scratch |
| Framework | PyTorch |
| Experiment Tracking | MLflow |
| Dataset | Oxford-IIIT Pet Dataset |
| Total Images | 7,349 |
| Trainable Parameters | 1,942,577 |
| Baseline Input Resolution | 128 × 128 |
| Best Loss Function | BCE + Dice Loss |
| Best Optimizer Configuration | Adam |
| Training Device | Apple Silicon MPS |
| Maximum Training Epochs | 20 |
| Verified Experimental Configurations | 5 |
| Best Validation Dice | **86.26%** |
| Best Validation IoU | **77.24%** |
| Checkpoint Size | 7.46 MiB |

> All reported experimental performance metrics are calculated on the validation dataset. The independent test dataset remains reserved for final evaluation.

## Table of Contents

- [Project Overview](#project-overview)
- [Project Architecture](#project-architecture)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Image Preprocessing](#image-preprocessing)
- [Data Augmentation](#data-augmentation)
- [PyTorch Dataset and DataLoader](#pytorch-dataset-and-dataloader)
- [U-Net Architecture](#u-net-architecture)
- [Loss Functions](#loss-functions)
- [Evaluation Metrics](#evaluation-metrics)
- [Training Pipeline](#training-pipeline)
- [Single-Batch Overfitting Test](#single-batch-overfitting-test)
- [Baseline Training Results](#baseline-training-results)
- [Model Checkpointing](#model-checkpointing)
- [Experimental Design](#experimental-design)
- [MLflow Experiment Tracking](#mlflow-experiment-tracking)
- [Experimental Results](#experimental-results)
- [Learning Curve Analysis](#learning-curve-analysis)
- [Key Experimental Findings](#key-experimental-findings)
- [Project Structure](#project-structure)
- [Installation and Usage](#installation-and-usage)
- [Technology Stack](#technology-stack)
- [Key Engineering Decisions](#key-engineering-decisions)
- [Current Limitations](#current-limitations)
- [References](#references)

## Project Overview

Semantic segmentation is a computer vision task in which every pixel of an image is assigned a class label.

The objective of this project is to classify each pixel into one of two categories:

- **Foreground (1):** Pixels belonging to a pet.
- **Background (0):** Pixels belonging to the surrounding environment.

The project emphasizes modular implementation, reproducible experimentation, model optimization and systematic evaluation.

### Project Objectives

- Implement U-Net from scratch using PyTorch.
- Develop a reusable data preprocessing pipeline.
- Preserve spatial alignment between images and segmentation masks.
- Implement custom segmentation loss functions.
- Develop pixel-level evaluation metrics.
- Implement automated model checkpointing.
- Integrate learning rate scheduling and early stopping.
- Conduct controlled experiments across different training configurations.
- Track experimental parameters, metrics and artifacts using MLflow.
- Investigate the relationship between segmentation performance and computational cost.

## Project Architecture

```mermaid
flowchart TD
    A[Oxford-IIIT Pet Dataset] --> B[Dataset Acquisition]
    B --> C[Exploratory Data Analysis]
    C --> D[Data Integrity Validation]
    D --> E[Dataset Splitting]

    E --> F[Training Dataset]
    E --> G[Validation Dataset]
    E --> H[Reserved Test Dataset]

    F --> I[Training Transformations]
    G --> J[Evaluation Transformations]

    I --> K[Training DataLoader]
    J --> L[Validation DataLoader]

    K --> M[U-Net Model]
    M --> N[Loss Computation]
    N --> O[Backpropagation and Optimization]

    O --> P[Validation]
    L --> P

    P --> Q[Evaluation Metrics]
    Q --> R[Learning Rate Scheduling]
    R --> S[Early Stopping]
    S --> T[Model Checkpointing]

    T --> U[MLflow Experiment Tracking]
    U --> V[Comparative Analysis]
    V --> W[Model Selection]
```

## Dataset

The project uses the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), containing images of cats and dogs with pixel-level segmentation annotations.

| Property | Description |
|----------|-------------|
| Total images | 7,349 |
| Total breeds | 37 |
| Cat breeds | 12 |
| Dog breeds | 25 |
| Image format | JPEG |
| Annotation format | PNG |
| Original mask classes | 3 |
| Target classes | 2 |
| Task | Binary Semantic Segmentation |

### Dataset Distribution

The official training and validation partition contains 3,680 images.

An 80:20 random split with a fixed seed of 42 is used to create separate training and validation datasets while preserving the original test partition.

| Dataset | Samples |
|---------|--------:|
| Training | 2,944 |
| Validation | 736 |
| Testing | 3,669 |
| **Total** | **7,349** |

The test dataset is excluded from training, hyperparameter selection and checkpoint selection.

## Exploratory Data Analysis

Exploratory analysis was conducted to understand dataset characteristics and identify preprocessing challenges.

The analysis covered:

- Image dimensions and aspect ratios.
- Image channel distribution.
- Unique segmentation mask values.
- Foreground and background pixel distributions.
- Pixel-level class imbalance.
- Image-mask spatial correspondence.
- Dataset integrity and file consistency.
- Image resolution and interpolation strategies.

### Dataset Integrity

During dataset exploration, discrepancies were identified between the number of files present in the annotation directory and the officially documented dataset size.

| Category | Count |
|----------|------:|
| Total files in trimaps directory | 14,780 |
| Hidden files | 7,390 |
| Non-hidden PNG masks | 7,390 |
| Officially listed samples | 7,349 |
| Difference in mask count | 41 |

Hidden metadata files were identified during file inspection.

Dataset construction uses the official annotation files:

- `trainval.txt`
- `test.txt`

Image and mask paths are generated using their corresponding image identifiers.

```python
df["image_path"] = df["image_id"].apply(
    lambda x: IMAGE_DIR / f"{x}.jpg"
)

df["mask_path"] = df["image_id"].apply(
    lambda x: MASK_DIR / f"{x}.png"
)
```

This avoids dependency on directory ordering and hidden metadata files.

## Image Preprocessing

### 1. Binary Mask Conversion

The original segmentation annotations are provided as trimaps containing three distinct pixel values.

| Original Pixel | Description | Binary Label |
|----------------|-------------|-------------:|
| 1 | Foreground | 1 |
| 2 | Background | 0 |
| 3 | Unclassified boundary | 0 |

For the baseline implementation, uncertain boundary pixels are assigned to the background class.

```python
@staticmethod
def convert_binary_mask(mask):
    return (mask == 1).astype(np.uint8)
```

### 2. Image Resolution Analysis

Different image resolutions were investigated to understand the trade-off between computational requirements and spatial information preservation.

![Image Resolution Comparison](artifacts/images/resized_images_masks_overlay.png)

*Comparison of RGB images, binary segmentation masks and corresponding ground truth overlays across four different resolutions.*

| Resolution | Total Pixels | Relative Pixel Count |
|------------|-------------:|---------------------:|
| 64 × 64 | 4,096 | 0.25× |
| 128 × 128 | 16,384 | 1× |
| 256 × 256 | 65,536 | 4× |
| 512 × 512 | 262,144 | 16× |

#### Observations

- At 64 × 64, fine details around object boundaries become less distinguishable.
- At 128 × 128, the overall object structure remains identifiable.
- Higher resolutions preserve finer spatial details at increased computational cost.
- Increasing the resolution from 128 × 128 to 256 × 256 quadruples the number of input pixels.

A resolution of 128 × 128 was selected for the initial baseline to balance computational efficiency and spatial detail.

### 3. Interpolation Strategy

Bilinear and nearest-neighbor interpolation were compared to investigate their effects on segmentation masks.

![Interpolation Comparison](artifacts/images/interpolation_comparison.png)

*Comparison of bilinear and nearest-neighbor interpolation applied to a segmentation mask.*

Bilinear interpolation calculates weighted averages of neighboring pixels, which can introduce intermediate values in categorical masks.

Nearest-neighbor interpolation preserves the original discrete class labels.

| Data Type | Interpolation Method | Reason |
|-----------|----------------------|--------|
| RGB Image | Bilinear | Smooth spatial resizing |
| Segmentation Mask | Nearest Neighbor | Preservation of categorical labels |

### 4. Pixel Scaling

RGB images are converted from unsigned 8-bit integers to 32-bit floating-point tensors and scaled to the range `[0, 1]`.

```python
v2.ToDtype(torch.float32, scale=True)
```

The scaling operation is defined as:

$$
X_{scaled} = \frac{X}{255}
$$

The baseline preprocessing pipeline uses pixel scaling without additional channel-wise standardization.

## Data Augmentation

Data augmentation is implemented using Torchvision Transforms v2 to introduce variability during training while maintaining spatial correspondence between images and segmentation masks.

All visualizations in this section use transformed input images and their ground truth annotations.

### 1. Random Horizontal Flip

![Horizontal Flip](artifacts/images/horizontal_flip_transformation.png)

A horizontal flip introduces variations in object orientation and position.

The same transformation is applied to both the RGB image and segmentation mask to preserve pixel-level alignment.

```python
v2.RandomHorizontalFlip(p=0.5)
```

### 2. Random Rotation

![Random Rotation](artifacts/images/random_rotation_transformation.png)

Random rotation introduces variations in camera orientation and object positioning.

The transformation is applied jointly to the image and mask using the same sampled rotation angle.

```python
v2.RandomRotation(
    degrees=15,
    interpolation=InterpolationMode.BILINEAR,
    fill=0
)
```

Rotation angles are sampled between -15° and +15°.

Newly introduced regions are filled with zero, corresponding to the background class for binary masks.

### 3. Random Photometric Distortion

![Photometric Distortion](artifacts/images/photometric_distortion_transformation.png)

Photometric distortion introduces variations in lighting and color appearance while preserving the original segmentation annotation.

The transformation includes variations in:

- Brightness
- Contrast
- Saturation
- Hue

```python
v2.RandomPhotometricDistort(
    brightness=(0.8, 1.2),
    contrast=(0.8, 1.2),
    saturation=(0.8, 1.2),
    hue=(-0.05, 0.05),
    p=0.5
)
```

Photometric transformations are applied exclusively to the RGB image.

### 4. Synchronized Transformations

A critical requirement in semantic segmentation is maintaining spatial alignment between input images and their corresponding masks.

Torchvision's `tv_tensors` enables type-specific transformation handling.

```python
image = v2.ToImage()(image)
mask = tv_tensors.Mask(mask)

image, mask = self.transforms(image, mask)
```

Applying transformations jointly ensures that random geometric parameters are shared between the image and mask.

| Transformation | RGB Image | Segmentation Mask |
|----------------|:---------:|:-----------------:|
| Resize | ✅ | ✅ |
| Horizontal Flip | ✅ | ✅ |
| Random Rotation | ✅ | ✅ |
| Brightness Adjustment | ✅ | ❌ |
| Contrast Adjustment | ✅ | ❌ |
| Saturation Adjustment | ✅ | ❌ |
| Hue Adjustment | ✅ | ❌ |
| Pixel Scaling | ✅ | ❌ |

### Training and Evaluation Pipelines

Separate transformation pipelines are maintained for training and evaluation.

| Transformation | Training | Validation | Testing |
|----------------|:--------:|:----------:|:-------:|
| Resize | ✅ | ✅ | ✅ |
| Random Horizontal Flip | ✅ | ❌ | ❌ |
| Random Rotation | ✅ | ❌ | ❌ |
| Photometric Distortion | ✅ | ❌ | ❌ |
| Pixel Scaling | ✅ | ✅ | ✅ |
| Tensor Conversion | ✅ | ✅ | ✅ |

Augmentations are performed dynamically during sample retrieval, avoiding the storage overhead of pre-generated augmented datasets.

## PyTorch Dataset and DataLoader

A custom PyTorch Dataset handles image-mask loading, binary mask conversion and transformation execution.

### Dataset Responsibilities

- Retrieve image and mask paths using a dataframe.
- Load RGB images and segmentation masks.
- Convert trimaps into binary masks.
- Apply synchronized transformations.
- Return tensors suitable for model training.

### Lazy Loading

Images and masks are loaded dynamically inside `__getitem__()`.

This approach reduces memory consumption by avoiding the need to load the entire dataset into memory during initialization.

### Tensor Specifications

| Tensor | Shape | Data Type | Value Range |
|--------|-------|-----------|-------------|
| Image | `[3, 128, 128]` | float32 | 0–1 |
| Mask | `[1, 128, 128]` | float32 | {0, 1} |
| Image Batch | `[16, 3, 128, 128]` | float32 | 0–1 |
| Mask Batch | `[16, 1, 128, 128]` | float32 | {0, 1} |

### DataLoader Configuration

| Parameter | Training | Validation |
|-----------|----------|------------|
| Batch Size | 16 | 16 |
| Shuffle | True | False |
| Total Batches | 184 | 46 |

The initial command-line baseline uses two DataLoader workers. Notebook experiments use zero workers for compatibility with the local execution environment.

## U-Net Architecture

The model is implemented from scratch using PyTorch, following the encoder-decoder architecture introduced by Ronneberger et al. (2015).

A lightweight variant of U-Net is used with an initial feature depth of 16 channels.

The architecture consists of:

- Four encoder blocks.
- One bottleneck block.
- Four decoder blocks.
- Four skip connections.
- A final 1 × 1 convolutional output layer.

### Architecture Overview

```mermaid
flowchart TD
    A["Input Image · 3 × 128 × 128"] --> B["Encoder 1 · 16 × 128 × 128"]
    B -->|MaxPool| C["Encoder 2 · 32 × 64 × 64"]
    C -->|MaxPool| D["Encoder 3 · 64 × 32 × 32"]
    D -->|MaxPool| E["Encoder 4 · 128 × 16 × 16"]

    E -->|MaxPool| F["Bottleneck · 256 × 8 × 8"]

    F -->|Upsample| G["Decoder 4 · 128 × 16 × 16"]
    G -->|Upsample| H["Decoder 3 · 64 × 32 × 32"]
    H -->|Upsample| I["Decoder 2 · 32 × 64 × 64"]
    I -->|Upsample| J["Decoder 1 · 16 × 128 × 128"]

    J -->|1×1 Convolution| K["Output Logits · 1 × 128 × 128"]

    E -. Skip Connection .-> G
    D -. Skip Connection .-> H
    C -. Skip Connection .-> I
    B -. Skip Connection .-> J

    style A fill:#1565C0,color:#fff
    style B fill:#1976D2,color:#fff
    style C fill:#1976D2,color:#fff
    style D fill:#1976D2,color:#fff
    style E fill:#1976D2,color:#fff
    style F fill:#F57C00,color:#fff
    style G fill:#388E3C,color:#fff
    style H fill:#388E3C,color:#fff
    style I fill:#388E3C,color:#fff
    style J fill:#388E3C,color:#fff
    style K fill:#7B1FA2,color:#fff
```

### 1. Convolution Block

The fundamental building block consists of two consecutive convolutional layers, each followed by batch normalization and ReLU activation.

```python
self.conv = nn.Sequential(
    nn.Conv2d(
        in_channels, out_channels,
        kernel_size=3, padding=1, bias=False
    ),
    nn.BatchNorm2d(out_channels),
    nn.ReLU(),

    nn.Conv2d(
        out_channels, out_channels,
        kernel_size=3, padding=1, bias=False
    ),
    nn.BatchNorm2d(out_channels),
    nn.ReLU()
)
```

#### Design Decisions

- Two consecutive 3 × 3 convolutions provide a theoretical 5 × 5 receptive field at unit stride and dilation.
- Padding preserves spatial dimensions.
- Batch normalization stabilizes intermediate feature distributions.
- ReLU introduces nonlinearity.
- Convolution biases are disabled because batch normalization includes a learnable shift.

### 2. Encoder Block

The encoder progressively extracts hierarchical features while reducing spatial dimensions through max pooling.

Each encoder block returns two tensors:

- High-resolution feature maps for skip connections.
- Downsampled feature maps for the next encoder stage.

```python
def forward(self, x):

    x = self.conv_block(x)
    p = self.pool(x)

    return x, p
```

| Encoder | Feature Map | After Max Pooling |
|---------|-------------|-------------------|
| Encoder 1 | 16 × 128 × 128 | 16 × 64 × 64 |
| Encoder 2 | 32 × 64 × 64 | 32 × 32 × 32 |
| Encoder 3 | 64 × 32 × 32 | 64 × 16 × 16 |
| Encoder 4 | 128 × 16 × 16 | 128 × 8 × 8 |

### 3. Bottleneck

The bottleneck represents the deepest convolutional stage of the network.

```python
self.bottleneck = ConvBlock(128, 256)
```

| Property | Value |
|----------|-------|
| Input Channels | 128 |
| Output Channels | 256 |
| Spatial Resolution | 8 × 8 |

### 4. Decoder Block

The decoder progressively restores spatial resolution through transposed convolutions.

Features from the corresponding encoder stage are concatenated with the upsampled decoder features.

```python
def forward(self, x, skip):

    x = self.conv_transpose(x)

    x = torch.cat([x, skip], dim=1)

    x = self.conv_block(x)

    return x
```

| Decoder | Upsampled Channels | Skip Channels | Concatenated Channels | Output Channels |
|---------|-------------------:|--------------:|----------------------:|----------------:|
| Decoder 4 | 128 | 128 | 256 | 128 |
| Decoder 3 | 64 | 64 | 128 | 64 |
| Decoder 2 | 32 | 32 | 64 | 32 |
| Decoder 1 | 16 | 16 | 32 | 16 |

### 5. Skip Connections

Skip connections preserve high-resolution spatial information that may be lost during downsampling.

They enable the decoder to combine contextual features with fine-grained spatial features, supporting object localization and boundary reconstruction.

### 6. Output Layer

A final 1 × 1 convolution projects the 16-channel feature representation into a single-channel segmentation output.

```python
self.output = nn.Conv2d(
    16,
    out_channels,
    kernel_size=1
)
```

The model returns raw logits. Sigmoid is applied within the appropriate loss functions and during evaluation.

### Model Summary

| Property | Value |
|----------|-------|
| Architecture | U-Net |
| Encoder Depth | 4 |
| Decoder Depth | 4 |
| Initial Feature Channels | 16 |
| Bottleneck Channels | 256 |
| Input Channels | 3 |
| Output Channels | 1 |
| Trainable Parameters | 1,942,577 |
| Approximate FP32 Parameter Size | 7.77 MB |
| Saved Checkpoint Size | 7.46 MiB |

### Forward Pass Verification

```python
model = UNet()

x = torch.randn(4, 3, 128, 128)

output = model(x)

assert output.shape == (4, 1, 128, 128)
```

## Loss Functions

Three different loss configurations were evaluated to investigate the influence of optimization objectives on segmentation quality.

### 1. Binary Cross-Entropy Loss

Binary cross-entropy evaluates the classification error of individual pixels.

$$
L_{BCE} =
-\frac{1}{N}
\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
$$

The implementation uses PyTorch's numerically stable `BCEWithLogitsLoss`.

```python
self.bce_loss = nn.BCEWithLogitsLoss()
```

### 2. Dice Loss

Dice Loss directly optimizes foreground overlap and helps address pixel-level class imbalance.

$$
Dice_{soft} =
\frac{2\sum_i p_i y_i+\epsilon}
{\sum_i p_i+\sum_i y_i+\epsilon}
$$

$$
L_{Dice}=1-Dice_{soft}
$$

Dice Loss is calculated independently for each image and averaged across the batch.

### 3. Combined BCE and Dice Loss

The baseline model uses a weighted combination of both loss functions.

$$
L_{Total}=
\alpha L_{BCE}+(1-\alpha)L_{Dice}
$$

For the baseline experiment:

$$
\alpha=0.5
$$

Therefore:

$$
L_{Total}=0.5L_{BCE}+0.5L_{Dice}
$$

```python
combined_loss = (
    self.alpha * bce_loss
    + (1 - self.alpha) * dice_loss
)
```

This objective combines individual pixel classification with region-level segmentation quality.

## Evaluation Metrics

Five segmentation metrics were implemented manually using true positives, true negatives, false positives and false negatives.

Predicted logits are converted into probabilities using sigmoid and thresholded at 0.5.

```python
predictions = torch.sigmoid(logits)

predictions = (predictions >= 0.5).float()
```

### Confusion Matrix

| | Predicted Foreground | Predicted Background |
|---|---|---|
| Actual Foreground | True Positive | False Negative |
| Actual Background | False Positive | True Negative |

### Dice Score

$$
Dice=\frac{2TP}{2TP+FP+FN}
$$

### Intersection over Union

$$
IoU=\frac{TP}{TP+FP+FN}
$$

### Pixel Accuracy

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
$$

### Precision

$$
Precision=\frac{TP}{TP+FP}
$$

### Recall

$$
Recall=\frac{TP}{TP+FN}
$$

### Metric Aggregation

Metrics are calculated independently for each image and averaged across the dataset.

```python
predictions = predictions.flatten(start_dim=1)
targets = targets.flatten(start_dim=1)
```

Preserving the batch dimension allows each image to contribute equally to the final metric.

Dice Score and IoU serve as the primary evaluation metrics because pixel accuracy can be misleading when background pixels dominate an image.

## Training Pipeline

A modular `Trainer` class manages training, validation, learning rate scheduling, checkpointing and early stopping.

### Training Workflow

```mermaid
flowchart TD
    A[Initialize Model] --> B[Initialize Optimizer]
    B --> C[Start Epoch]
    C --> D[Load Training Batch]
    D --> E[Clear Gradients]
    E --> F[Forward Propagation]
    F --> G[Calculate Loss]
    G --> H[Backpropagation]
    H --> I[Update Model Weights]
    I --> J[Accumulate Metrics]

    J --> K{More Training Batches?}

    K -->|Yes| D
    K -->|No| L[Validation]

    L --> M[Update Learning Rate]
    M --> N[Record Training History]

    N --> O{Best Validation Dice?}

    O -->|Yes| P[Save Model Checkpoint]
    O -->|No| Q[Check Early Stopping]

    P --> Q

    Q --> R{Stop Training?}

    R -->|No| C
    R -->|Yes| S[Restore Best Model]
```

### Baseline Training Configuration

Training hyperparameters are managed through a centralized YAML configuration file.

```yaml
data:
  image_size: 128
  batch_size: 16
  num_workers: 2

model:
  in_channels: 3
  out_channels: 1

training:
  epochs: 20
  learning_rate: 0.001
  optimizer: Adam
  loss: bce_dice
  alpha: 0.5
  weight_decay: 0.0
  seed: 42

scheduler:
  name: ReduceLROnPlateau
  mode: min
  factor: 0.5
  patience: 2
  min_lr: 0.000001

early_stopping:
  patience: 5
  min_delta: 0.0001

checkpoint:
  save_path: artifacts/models/unet_baseline_v1.pth

inference:
  threshold: 0.5
```

### Optimizer

The initial baseline uses the Adam optimizer with a learning rate of 0.001.

```python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0
)
```

Adam maintains first and second moment estimates of gradients to adapt parameter updates during optimization.

### Learning Rate Scheduling

A `ReduceLROnPlateau` scheduler monitors validation loss and reduces the learning rate when improvements plateau.

| Parameter | Value |
|-----------|-------|
| Monitoring Metric | Validation Loss |
| Initial Learning Rate | 0.001 |
| Reduction Factor | 0.5 |
| Patience | 2 |
| Minimum Learning Rate | 0.000001 |

### Early Stopping

Early stopping monitors validation Dice Score to avoid unnecessary training when meaningful improvements stop.

| Parameter | Value |
|-----------|-------|
| Monitoring Metric | Validation Dice |
| Mode | Maximize |
| Patience | 5 epochs |
| Minimum Improvement | 0.0001 |

### Training and Validation Behavior

| Operation | Training | Validation |
|-----------|:--------:|:----------:|
| Forward propagation | ✅ | ✅ |
| Loss calculation | ✅ | ✅ |
| Gradient computation | ✅ | ❌ |
| Backpropagation | ✅ | ❌ |
| Parameter updates | ✅ | ❌ |
| Metric calculation | ✅ | ✅ |
| Random augmentation | ✅ | ❌ |

### Reproducibility

Random seeds are initialized across Python, NumPy and PyTorch.

```python
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
```

Each training experiment initializes a fresh model, optimizer and scheduler.

Exact results may vary across hardware, software versions and computational backends.

## Single-Batch Overfitting Test

Before full-scale training, a controlled overfitting experiment was conducted to validate the training pipeline.

The model was repeatedly trained on a fixed batch of four images for 100 optimization steps.

| Parameter | Value |
|-----------|-------|
| Architecture | U-Net |
| Training Samples | 4 |
| Input Resolution | 128 × 128 |
| Optimization Steps | 100 |
| Device | Apple Silicon MPS |
| Loss Function | BCE + Dice Loss |

### Results

| Step | Loss | Dice Score | IoU |
|-----:|-----:|-----------:|----:|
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

The experiment demonstrated successful gradient propagation, parameter optimization and the model's ability to memorize a small training batch.

The resulting 97.90% Dice Score represents a training pipeline sanity check. Generalization performance is evaluated separately using validation data.

## Baseline Training Results

Following the single-batch overfitting experiment, a freshly initialized U-Net was trained on the complete training partition.

### Experimental Setup

| Parameter | Value |
|-----------|-------|
| Experiment | U-Net Baseline V1 |
| Training Images | 2,944 |
| Validation Images | 736 |
| Batch Size | 16 |
| Epochs Completed | 20 |
| Optimizer Updates | 3,680 |
| Optimizer | Adam |
| Initial Learning Rate | 0.001 |
| Final Learning Rate | 0.0005 |
| Loss Function | BCE + Dice |
| Device | Apple Silicon MPS |
| Best Epoch | 20 |

### Training History

| Epoch | Train Loss | Val Loss | Train Dice | Val Dice | Train IoU | Val IoU |
|------:|-----------:|---------:|-----------:|---------:|----------:|--------:|
| 1 | 0.4672 | 0.4040 | 0.6326 | 0.6830 | 0.4834 | 0.5374 |
| 2 | 0.3597 | 0.3307 | 0.7217 | 0.7408 | 0.5853 | 0.6078 |
| 3 | 0.3107 | 0.2949 | 0.7605 | 0.7576 | 0.6336 | 0.6361 |
| 4 | 0.2860 | 0.2655 | 0.7786 | 0.7909 | 0.6572 | 0.6731 |
| 5 | 0.2668 | 0.2655 | 0.7944 | 0.7862 | 0.6777 | 0.6706 |
| 6 | 0.2553 | 0.2538 | 0.8035 | 0.8020 | 0.6904 | 0.6870 |
| 7 | 0.2452 | 0.2816 | 0.8116 | 0.7641 | 0.7008 | 0.6462 |
| 8 | 0.2396 | 0.2432 | 0.8149 | 0.8198 | 0.7056 | 0.7135 |
| 9 | 0.2279 | 0.2254 | 0.8243 | 0.8248 | 0.7188 | 0.7196 |
| 10 | 0.2241 | 0.2175 | 0.8282 | 0.8298 | 0.7239 | 0.7260 |
| 11 | 0.2180 | 0.2042 | 0.8329 | 0.8386 | 0.7299 | 0.7388 |
| 12 | 0.2149 | 0.2027 | 0.8349 | 0.8410 | 0.7328 | 0.7413 |
| 13 | 0.2092 | 0.2303 | 0.8388 | 0.8232 | 0.7383 | 0.7199 |
| 14 | 0.2049 | 0.2043 | 0.8426 | 0.8357 | 0.7438 | 0.7385 |
| 15 | 0.2010 | 0.2082 | 0.8448 | 0.8340 | 0.7465 | 0.7335 |
| 16 | 0.1843 | 0.1835 | 0.8566 | 0.8531 | 0.7625 | 0.7593 |
| 17 | 0.1804 | 0.1770 | 0.8609 | 0.8579 | 0.7686 | 0.7656 |
| 18 | 0.1753 | 0.1785 | 0.8645 | 0.8599 | 0.7737 | 0.7678 |
| 19 | 0.1746 | 0.1889 | 0.8650 | 0.8496 | 0.7746 | 0.7554 |
| **20** | **0.1719** | **0.1763** | **0.8667** | **0.8610** | **0.7773** | **0.7699** |

### Initial Baseline Performance

| Evaluation Metric | Training | Validation |
|-------------------|---------:|-----------:|
| Combined Loss | 0.1719 | 0.1763 |
| Dice Score | 86.67% | 86.10% |
| Intersection over Union | 77.73% | 76.99% |
| Pixel Accuracy | 93.00% | 93.04% |
| Precision | 85.86% | 86.22% |
| Recall | 89.43% | 88.11% |

### Performance Improvement

| Metric | Epoch 1 | Epoch 20 | Improvement |
|--------|--------:|---------:|------------:|
| Training Loss | 0.4672 | 0.1719 | 63.21% reduction |
| Validation Loss | 0.4040 | 0.1763 | 56.36% reduction |
| Validation Dice | 68.30% | 86.10% | +17.80 pp |
| Validation IoU | 53.74% | 76.99% | +23.25 pp |

### Learning Rate Analysis

| Epoch Range | Learning Rate |
|-------------|--------------:|
| 1–15 | 0.0010 |
| 16–20 | 0.0005 |

Validation loss reached 0.2027 at epoch 12 and subsequently failed to improve for three consecutive epochs.

The scheduler reduced the learning rate by 50% for epoch 16.

Following this adjustment:

- Validation loss decreased from 0.2082 to 0.1835.
- Validation Dice increased from 83.40% to 85.31%.
- Validation IoU increased from 73.35% to 75.93%.

The best baseline validation performance was recorded at epoch 20.

## Model Checkpointing

The training pipeline automatically saves model weights whenever the validation Dice Score improves.

```python
torch.save({
    "epoch": epoch,
    "dice": best_dice,
    "model": self.model.state_dict()
}, checkpoint_path)
```

The best-performing checkpoint is restored after training completes.

### Generated Training Artifacts

| Artifact | Description |
|----------|-------------|
| `unet_baseline_v1.pth` | Initial baseline model checkpoint |
| `unet_baseline_v1.json` | Initial baseline training history |
| `best_model.pth` | Best checkpoint for an experiment |
| `best_model.json` | Experiment-specific training history |
| `config.yaml` | Experiment-specific configuration |
| `complete.json` | Experiment execution summary |

The training history contains epoch-wise training and validation loss, Dice, IoU, accuracy, precision, recall and learning rate.

## Experimental Design

Following baseline development, controlled experiments were designed to investigate how individual training decisions influence segmentation performance.

The experiments are orchestrated through a Jupyter notebook using reusable Python modules and configuration-driven initialization.

### Research Questions

| Experiment | Research Question |
|------------|-------------------|
| E1 | What performance can the baseline U-Net achieve under notebook execution? |
| E2 | Does AdamW with weight decay improve validation performance? |
| E2b | How does coupled weight decay compare with decoupled weight decay? |
| E3 | Does directly optimizing foreground overlap improve segmentation? |
| E4 | Is pixel-wise binary cross-entropy sufficient? |
| E5 | Does increasing image resolution improve segmentation boundaries? |
| E6 | Does channel-wise standardization improve generalization? |

### Experimental Configurations

| Experiment | Optimizer | Loss | Resolution | Weight Decay | Standardization |
|------------|-----------|------|------------|-------------:|:---------------:|
| E1 | Adam | BCE + Dice | 128 × 128 | 0 | No |
| E2 | AdamW | BCE + Dice | 128 × 128 | 0.0001 | No |
| E2b | Adam | BCE + Dice | 128 × 128 | 0.0001 | No |
| E3 | Adam | Dice | 128 × 128 | 0 | No |
| E4 | Adam | BCE | 128 × 128 | 0 | No |
| E5 | Adam | BCE + Dice | 256 × 256 | 0 | No |
| E6 | Adam | BCE + Dice | 128 × 128 | 0 | Yes, intended |

### Controlled Variables

The following settings are held constant across the verified notebook experiments:

- U-Net architecture.
- Training and validation partitions.
- Random seed of 42.
- Initial learning rate of 0.001.
- Batch size of 16.
- Maximum training duration of 20 epochs.
- Data augmentation strategy.
- Learning rate scheduling policy.
- Early stopping configuration.
- Classification threshold of 0.5.
- Model checkpoint selection criterion.

Each experiment initializes a fresh model, optimizer and learning rate scheduler to prevent information transfer between runs.

### Experiment Execution Workflow

```mermaid
flowchart TD
    A[Base Configuration] --> B[Experiment Dictionary]
    B --> C[Select Experiment]
    C --> D{Previously Completed?}

    D -->|Yes| E[Load Existing Results]
    D -->|No| F[Create Independent Configuration]

    F --> G[Initialize Data Pipeline]
    G --> H[Initialize Fresh U-Net]
    H --> I[Select Optimizer and Loss]
    I --> J[Initialize MLflow Run]
    J --> K[Train and Validate]
    K --> L[Save Best Checkpoint]
    L --> M[Log Metrics and Artifacts]

    E --> N{More Experiments?}
    M --> N

    N -->|Yes| C
    N -->|No| O[Comparative Analysis]
```

### Configuration-Driven Experimentation

Experiment-specific configurations are generated using deep copies of the baseline configuration.

```python
config = deepcopy(base_config)

config["training"]["optimizer"] = params["optimizer"]
config["training"]["loss"] = params["loss"]
config["training"]["weight_decay"] = params["weight_decay"]
config["data"]["image_size"] = params["image_size"]
```

This ensures that modifying one configuration does not unintentionally modify another experiment.

### Automated Experiment Execution

Experiments are executed sequentially through the notebook.

```python
experiment_queue = [
    "E2_AdamW",
    "E2b_Adam_WeightDecay",
    "E3_Dice",
    "E4_BCE"
]

for experiment_name in experiment_queue:

    history = run_experiment(
        experiment_name,
        seed=42
    )
```

The experiment runner supports:

- Dynamic optimizer selection.
- Dynamic loss function selection.
- Independent model initialization.
- Automatic checkpoint creation.
- Experiment-specific configuration storage.
- Training duration measurement.
- Model file size measurement.
- Automated MLflow logging.
- Skipping previously completed experiments.

## MLflow Experiment Tracking

MLflow is integrated into the experimentation pipeline to maintain a centralized record of model configurations, training metrics and generated artifacts.

The tracking infrastructure uses a local SQLite backend.

### MLflow Architecture

```mermaid
flowchart TD
    A[Experiment Notebook] --> B[MLflow Tracking API]
    B --> C[Experiment Runs]
    C --> D[Parameters]
    C --> E[Metrics]
    C --> F[Artifacts]

    D --> G[SQLite Metadata Store]
    E --> G
    F --> H[Local Artifact Storage]

    G --> I[MLflow Dashboard]
    H --> I

    I --> J[Run Comparison]
    I --> K[Learning Curve Analysis]
    I --> L[Model Selection]
```

### Experiment Initialization

```python
import mlflow

mlflow.set_tracking_uri(
    "sqlite:///notebooks/mlflow.db"
)

mlflow.set_experiment(
    "Pet-Image-Segmentation-UNet"
)
```

The tracking URI is resolved relative to the repository root in this example.

### Logged Hyperparameters

| Parameter | Description |
|-----------|-------------|
| `architecture` | Neural network architecture |
| `optimizer` | Optimization algorithm |
| `loss` | Training objective |
| `learning_rate` | Initial learning rate |
| `weight_decay` | Regularization coefficient |
| `batch_size` | Samples per batch |
| `image_size` | Input image resolution |
| `standardization` | Standardization configuration flag |
| `max_epochs` | Maximum training epochs |
| `seed` | Random initialization seed |
| `device` | Training hardware |
| `trainable_parameters` | Number of trainable weights and biases |

### Logged Metrics

| Training Metrics | Validation Metrics |
|------------------|--------------------|
| `train_loss` | `val_loss` |
| `train_dice` | `val_dice` |
| `train_iou` | `val_iou` |
| `train_accuracy` | `val_accuracy` |
| `train_precision` | `val_precision` |
| `train_recall` | `val_recall` |

Additional experiment-level metrics include:

- Best validation Dice Score.
- Validation IoU at the selected checkpoint.
- Validation precision and recall at the selected checkpoint.
- Best training epoch.
- Total completed epochs.
- Training duration.
- Model checkpoint size.
- Learning rate history.

### Logged Artifacts

Each completed experiment stores:

```text
Experiment Run/
├── best_model.pth
├── best_model.json
└── config.yaml
```

This maintains the association between model weights, training history and experimental configuration.

### Retrieving Experimental Results

MLflow's Python API is used to retrieve successful training runs and rank them by validation Dice Score.

```python
experiment = mlflow.get_experiment_by_name(
    "Pet-Image-Segmentation-UNet"
)

runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.best_val_dice DESC"]
)
```

The retrieved results are converted into Pandas DataFrames for comparative analysis and visualization.

## Experimental Results

The following table summarizes the five verified experimental configurations recorded in MLflow.

The notebook baseline was trained independently from the original command-line baseline.

| Rank | Experiment | Best Epoch | Validation Dice | Validation IoU | Training Time | Model Size |
|-----:|------------|-----------:|----------------:|---------------:|--------------:|-----------:|
| 1 | **E1 — Adam + BCE-Dice** | **20** | **86.26%** | **77.24%** | 20.72 min | 7.46 MiB |
| 2 | E2 — AdamW | 20 | 86.08% | 77.03% | 19.76 min | 7.46 MiB |
| 3 | E4 — BCE | 20 | 85.71% | 76.52% | 19.37 min | 7.46 MiB |
| 4 | E2b — Adam + Weight Decay | 19 | 85.40% | 76.01% | 19.20 min | 7.46 MiB |
| 5 | E3 — Dice | 19 | 83.09% | 72.71% | 19.67 min | 7.46 MiB |

### Experimental Performance Comparison

![Experiment Comparison](artifacts/images/experiment_comparison.png)

*Comparison of segmentation metrics across experimental configurations. The initial E6 run is excluded from the verified ranking pending correction.*

### Experiment Validation

| Experiment | Status |
|------------|--------|
| E1 — Baseline | Completed |
| E2 — AdamW | Completed |
| E2b — Adam with Weight Decay | Completed |
| E3 — Dice Loss | Completed |
| E4 — BCE Loss | Completed |
| E5 — Higher Resolution | Pending |
| E6 — Standardization | Requires corrected rerun |

The initial E6 run produced identical model checkpoint and training history files to E1. Investigation identified that the standardization configuration flag was enabled without applying the corresponding normalization transformation.

The run is excluded from comparative conclusions until the preprocessing implementation is corrected and the experiment is repeated.

## Learning Curve Analysis

### Validation Dice Comparison

![Validation Dice Comparison](artifacts/images/experiment_dice_comparison.png)

*Epoch-wise comparison of validation Dice scores across recorded experimental runs.*

Learning curves are used to analyze:

- Convergence speed.
- Optimization stability.
- Validation performance.
- Performance fluctuations.
- Effects of learning rate scheduling.
- Differences between training objectives.

### Training and Validation Curves

![Experiment Learning Curves](artifacts/images/experiment_learning_curves.png)

*Comparison of training and validation Dice and IoU across experiments.*

Raw loss values from experiments using different objective functions are not directly comparable. Model selection therefore prioritizes common segmentation metrics.

### Generalization Gap Analysis

The generalization gap is calculated as the difference between training and validation performance.

$$
Gap_{Dice}=Dice_{train}-Dice_{validation}
$$

$$
Gap_{IoU}=IoU_{train}-IoU_{validation}
$$

![Generalization Gap](artifacts/images/generalization_gap.png)

*Epoch-wise differences between training and validation Dice scores.*

The generalization gap is used as a diagnostic measure for identifying potential overfitting and differences in learning behavior.

Training metrics are accumulated across augmented samples while model parameters are changing. Validation metrics are calculated using a fixed set of model parameters at the end of each epoch. This distinction is considered when interpreting the observed gaps.

## Key Experimental Findings

### 1. Loss Function Comparison

The influence of different loss functions was investigated while maintaining the same architecture, optimizer and input resolution.

| Loss Function | Validation Dice | Validation IoU |
|---------------|----------------:|---------------:|
| **BCE + Dice** | **86.26%** | **77.24%** |
| BCE | 85.71% | 76.52% |
| Dice | 83.09% | 72.71% |

The combined loss achieved the highest validation performance among the tested loss configurations.

Compared with BCE alone, the combined loss improved validation Dice by approximately 0.55 percentage points.

Compared with Dice Loss alone, the combined loss improved validation Dice by approximately 3.17 percentage points.

These results suggest that combining pixel-level classification and foreground overlap objectives was beneficial under the tested training conditions.

### 2. Optimizer Comparison

| Optimizer | Weight Decay | Validation Dice | Validation IoU |
|-----------|-------------:|----------------:|---------------:|
| **Adam** | 0 | **86.26%** | **77.24%** |
| AdamW | 0.0001 | 86.08% | 77.03% |
| Adam | 0.0001 | 85.40% | 76.01% |

Adam without weight decay achieved the highest validation Dice Score.

When comparing optimizers with the same weight decay coefficient, AdamW outperformed Adam by approximately 0.68 percentage points in validation Dice.

This controlled comparison investigates the effect of coupled and decoupled weight decay.

### 3. Computational Performance

| Experiment | Training Time | Checkpoint Size |
|------------|--------------:|----------------:|
| E1 — Baseline | 20.72 min | 7.46 MiB |
| E2 — AdamW | 19.76 min | 7.46 MiB |
| E2b — Adam Weight Decay | 19.20 min | 7.46 MiB |
| E3 — Dice | 19.67 min | 7.46 MiB |
| E4 — BCE | 19.37 min | 7.46 MiB |

The verified experimental configurations completed within approximately 19–21 minutes each.

All configurations retained the same model checkpoint size because the underlying network architecture remained unchanged.

Training duration can also be influenced by hardware utilization, background processes and thermal conditions.

### 4. Current Best Configuration

| Hyperparameter | Selected Value |
|----------------|----------------|
| Architecture | U-Net |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Weight Decay | 0 |
| Loss Function | BCE + Dice |
| Alpha | 0.5 |
| Input Resolution | 128 × 128 |
| Batch Size | 16 |
| Standardization | Disabled |
| Classification Threshold | 0.5 |
| Best Epoch | 20 |
| Validation Dice | **86.26%** |
| Validation IoU | **77.24%** |

The baseline configuration remains the strongest verified candidate based on validation Dice.

The observed differences are based on single-seed experiments. Repeated experiments are required to establish whether small performance differences are consistent across random initializations.

## Project Structure

```text
pet-imagesegmentation-unet/
│
├── artifacts/
│   ├── images/
│   │   ├── horizontal_flip_transformation.png
│   │   ├── interpolation_comparison.png
│   │   ├── photometric_distortion_transformation.png
│   │   ├── random_rotation_transformation.png
│   │   ├── resized_images_masks_overlay.png
│   │   ├── experiment_comparison.png
│   │   ├── experiment_dice_comparison.png
│   │   ├── experiment_learning_curves.png
│   │   └── generalization_gap.png
│   │
│   ├── models/
│   │   ├── unet_baseline_v1.pth
│   │   └── unet_baseline_v1.json
│   │
│   └── experiments/
│       └── v1/
│           ├── E1_Baseline_seed_42/
│           ├── E2_AdamW_seed_42/
│           ├── E2b_Adam_WeightDecay_seed_42/
│           ├── E3_Dice_seed_42/
│           └── E4_BCE_seed_42/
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
│   ├── mlflow.db
│   └── mlruns/
│
├── src/
│   └── pet_imagesegmentation_unet/
│       ├── __init__.py
│       │
│       ├── data_pipeline/
│       │   ├── __init__.py
│       │   ├── download.py
│       │   ├── dataset.py
│       │   ├── transforms.py
│       │   └── dataloader.py
│       │
│       ├── models/
│       │   ├── __init__.py
│       │   ├── blocks.py
│       │   └── unet.py
│       │
│       ├── training/
│       │   ├── __init__.py
│       │   ├── losses.py
│       │   ├── metrics.py
│       │   ├── train.py
│       │   └── validate.py
│       │
│       └── utils/
│           ├── __init__.py
│           ├── helpers.py
│           └── visualization.py
│
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

Downloaded datasets, generated checkpoints and MLflow tracking databases are local artifacts.

### Module Responsibilities

| Module | Responsibility |
|--------|----------------|
| `data_pipeline/dataset.py` | Custom Dataset and binary mask conversion |
| `data_pipeline/transforms.py` | Training and evaluation transformations |
| `data_pipeline/dataloader.py` | Dataset splitting and batch generation |
| `models/blocks.py` | Reusable convolution, encoder and decoder blocks |
| `models/unet.py` | Complete U-Net architecture |
| `training/losses.py` | Dice Loss and combined loss implementation |
| `training/metrics.py` | Segmentation evaluation metrics |
| `training/train.py` | Training, validation, scheduling and checkpointing |
| `config/config.yaml` | Centralized hyperparameter configuration |
| `03_Experiments.ipynb` | Experiment orchestration and MLflow integration |

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/arpit1507/pet-imagesegmentation-unet.git

cd pet-imagesegmentation-unet
```

### 2. Install Dependencies

The project uses uv for dependency management and specifies Python 3.13 or higher.

```bash
uv sync
```

Ensure additional training and visualization dependencies are available.

```bash
uv pip install pyyaml tqdm seaborn
```

### 3. Activate the Virtual Environment

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Download the Dataset

Execute the following command from the project root.

```bash
python -c "from torchvision.datasets import OxfordIIITPet; OxfordIIITPet(root='data/raw', split='trainval', target_types='segmentation', download=True)"
```

The extracted dataset should be available under:

```text
data/raw/oxford-iiit-pet/
```

### 5. Verify the Model Architecture

```bash
python -m src.pet_imagesegmentation_unet.models.unet
```

### 6. Train the Baseline Model

Review the hyperparameters and checkpoint destination in `config/config.yaml`.

```bash
python -m src.pet_imagesegmentation_unet.training.train
```

The training script automatically selects the available execution device in the following order:

1. NVIDIA CUDA
2. Apple Silicon MPS
3. CPU

The trainer saves the best model checkpoint and epoch-wise training history inside the configured artifacts directory.

Change the checkpoint filename before running a new experiment to preserve previous results.

### 7. Run Experiments

Launch Jupyter:

```bash
jupyter lab
```

Open the experimentation notebook:

[03_Experiments.ipynb](notebooks/03_Experiments.ipynb)

Execute the configuration, initialization and experiment runner cells in order.

Individual experiments can be executed using:

```python
history = run_experiment(
    "E2_AdamW",
    seed=42
)
```

Multiple experiments can be executed sequentially using:

```python
experiment_queue = [
    "E2_AdamW",
    "E2b_Adam_WeightDecay",
    "E3_Dice",
    "E4_BCE"
]

for experiment_name in experiment_queue:

    run_experiment(
        experiment_name,
        seed=42
    )
```

### 8. Launch MLflow Dashboard

From the repository root, execute:

```bash
mlflow server \
    --backend-store-uri sqlite:///notebooks/mlflow.db \
    --host 127.0.0.1 \
    --port 5002
```

Open the local dashboard:

[http://127.0.0.1:5002](http://127.0.0.1:5002)

Ensure the notebook and MLflow server reference the same SQLite database.

The dashboard supports:

- Experiment comparison.
- Hyperparameter filtering.
- Learning curve visualization.
- Historical run inspection.
- Model checkpoint inspection.
- Performance-based model selection.

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| PyTorch | Neural network implementation and training |
| Torchvision v2 | Dataset acquisition and synchronized transformations |
| MLflow | Experiment tracking and artifact management |
| SQLite | MLflow metadata storage |
| NumPy | Numerical operations |
| Pandas | Dataset management and experimental analysis |
| Pillow | Image loading |
| OpenCV | Image resizing and interpolation experiments |
| Matplotlib | Data visualization |
| Seaborn | Comparative performance visualization |
| Scikit-learn | Dataset splitting |
| PyYAML | Configuration management |
| tqdm | Training progress monitoring |
| Jupyter | Interactive experimentation |
| Apple Silicon MPS | Hardware-accelerated model training |
| uv | Dependency management |
| Git | Version control |

## Key Engineering Decisions

| Challenge | Implementation |
|-----------|----------------|
| Inconsistent directory file counts | Annotation-based sample selection |
| Variable image dimensions | Fixed-resolution resizing |
| Categorical mask preservation | Nearest-neighbor interpolation |
| Image-mask misalignment | Synchronized transformations |
| Memory consumption | Lazy loading |
| Storage consumption | Online data augmentation |
| Spatial information loss | U-Net skip connections |
| Pixel-level class imbalance | Combined BCE and Dice Loss |
| Numerical stability | BCEWithLogitsLoss and Dice smoothing |
| Training pipeline debugging | Single-batch overfitting test |
| Learning rate optimization | ReduceLROnPlateau |
| Overfitting management | Early stopping |
| Model selection | Best validation Dice checkpoint |
| Experiment reproducibility | Fixed random seed and independent initialization |
| Configuration isolation | Deep copies of baseline configuration |
| Experiment automation | Configuration-driven notebook execution |
| Experiment tracking | MLflow |
| Artifact management | Experiment-specific directories |
| Comparative analysis | Common validation metrics |
| Code maintainability | Modular object-oriented implementation |

## Current Limitations

- The verified experimental configurations use a fixed resolution of 128 × 128.
- Square resizing can distort the original aspect ratio.
- Uncertain boundary pixels are assigned to the background class.
- The current training-validation split does not explicitly stratify by breed.
- Experimental comparisons are based on a single random seed.
- The standardization experiment requires a corrected rerun.
- Higher-resolution training remains pending.
- Independent test performance has not yet been measured.
- Checkpoints support weight restoration, while exact training resumption is pending.

## Development Progress

### Phase 1 — Data Engineering

- [x] Dataset acquisition
- [x] Exploratory data analysis
- [x] Dataset integrity analysis
- [x] Training, validation and testing splits
- [x] Binary mask conversion
- [x] Image resolution experiments
- [x] Interpolation comparison
- [x] Synchronized data augmentation
- [x] Custom PyTorch Dataset
- [x] DataLoader implementation

### Phase 2 — Model Architecture

- [x] Double convolution block
- [x] Encoder block
- [x] Bottleneck implementation
- [x] Decoder block
- [x] Transposed convolution
- [x] Skip connections
- [x] U-Net implementation from scratch
- [x] Forward pass verification
- [x] Trainable parameter analysis

### Phase 3 — Model Training

- [x] Binary Cross-Entropy Loss
- [x] Custom Dice Loss
- [x] Combined BCE and Dice Loss
- [x] Custom segmentation metrics
- [x] Adam optimizer
- [x] Training and validation loops
- [x] Single-batch overfitting test
- [x] Learning rate scheduling
- [x] Early stopping
- [x] Automated model checkpointing
- [x] Training history persistence
- [x] Full 20-epoch baseline training
- [x] Validation performance analysis

### Phase 4 — Experimentation and MLOps

- [x] MLflow integration
- [x] SQLite tracking backend
- [x] Configuration-driven experimentation
- [x] Automated experiment execution
- [x] Independent model initialization
- [x] Dynamic optimizer selection
- [x] Dynamic loss selection
- [x] Hyperparameter tracking
- [x] Epoch-wise metric tracking
- [x] Model artifact management
- [x] Optimizer comparison
- [x] Loss function ablation study
- [x] Weight decay comparison
- [x] Computational performance analysis
- [x] Learning curve visualization
- [x] Generalization gap analysis

## References

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597).
2. Kingma, D. P., & Ba, J. (2014). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
3. Loshchilov, I., & Hutter, F. (2017). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).
4. [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).
5. [PyTorch Documentation](https://pytorch.org/docs/stable/index.html).
6. [Torchvision Transforms v2](https://docs.pytorch.org/vision/stable/transforms.html).
7. [MLflow Documentation](https://mlflow.org/docs/latest/).

## Author

**Arpit Anil Agrawal**

M.Sc. Data Science  
TU Dortmund University, Germany

[GitHub](https://github.com/arpit1507)