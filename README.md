# Pet Image Segmentation using U-Net

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Task](https://img.shields.io/badge/Task-Semantic%20Segmentation-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

A computer vision project implementing a U-Net architecture from scratch in PyTorch for binary semantic segmentation of cats and dogs using the Oxford-IIIT Pet Dataset.

The project covers dataset acquisition, exploratory data analysis, preprocessing, synchronized data augmentation, neural network architecture design, custom loss functions, evaluation metrics and a modular training pipeline.

The baseline model achieved a **validation Dice Score of 86.10% and an Intersection over Union (IoU) of 76.99%** after 20 epochs of training, using approximately 1.94 million trainable parameters.

## Project Highlights

| Component | Details |
|-----------|---------|
| Architecture | U-Net implemented from scratch |
| Framework | PyTorch |
| Dataset | Oxford-IIIT Pet Dataset |
| Total Images | 7,349 |
| Trainable Parameters | 1,942,577 |
| Input Resolution | 128 × 128 |
| Loss Function | BCE + Dice Loss |
| Optimizer | Adam |
| Training Device | Apple Silicon MPS |
| Training Epochs | 20 |
| Best Validation Dice | **86.10%** |
| Best Checkpoint Validation IoU | **76.99%** |
| Best Checkpoint Pixel Accuracy | **93.04%** |

> All reported performance metrics are calculated on the validation dataset. The independent test dataset remains reserved for final evaluation.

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
- [Project Structure](#project-structure)
- [Installation and Usage](#installation-and-usage)
- [Technology Stack](#technology-stack)
- [Key Engineering Decisions](#key-engineering-decisions)
- [References](#references)

## Project Overview

Semantic segmentation is a computer vision task in which every pixel of an image is assigned a class label.

The objective of this project is to classify each pixel into one of two categories:

- **Foreground (1):** Pixels belonging to a pet.
- **Background (0):** Pixels belonging to the surrounding environment.

The project emphasizes understanding the complete deep learning development process, including modular implementation, reproducible experimentation, model optimization and evaluation.

### Project Objectives

- Implement U-Net from scratch using PyTorch.
- Develop a reusable data preprocessing pipeline.
- Preserve spatial alignment between images and segmentation masks.
- Implement custom segmentation loss functions.
- Develop pixel-level evaluation metrics.
- Implement automated model checkpointing.
- Integrate learning rate scheduling and early stopping.
- Establish a reproducible baseline for future experiments.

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
    M --> N[Combined BCE and Dice Loss]
    N --> O[Backpropagation and Adam]

    O --> P[Validation]
    L --> P

    P --> Q[Evaluation Metrics]
    Q --> R[Learning Rate Scheduling]
    R --> S[Early Stopping]
    S --> T[Best Model Checkpoint]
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

Exploratory analysis was conducted to understand the dataset characteristics and identify preprocessing challenges.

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

To ensure consistent image-mask pairing, dataset construction uses the official annotation files:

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

This approach avoids dependency on directory ordering and hidden metadata files.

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

This converts the original segmentation task into binary pixel-wise classification.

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

**Preprocessing decision:** A resolution of 128 × 128 was selected for the initial baseline to balance computational efficiency and spatial detail.

Direct square resizing can introduce aspect ratio distortion, which remains a limitation of the current preprocessing approach.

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

Random augmentations are excluded from validation and testing to ensure consistent evaluation conditions.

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
| Number of Workers | 2 | 2 |
| Total Batches | 184 | 46 |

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

This stage extracts contextual features at the lowest spatial resolution.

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

They enable the decoder to combine contextual features with fine-grained spatial features, supporting accurate object localization and boundary reconstruction.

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

### Forward Pass Verification

```python
model = UNet()

x = torch.randn(4, 3, 128, 128)

output = model(x)

assert output.shape == (4, 1, 128, 128)
```

Expected output:

```text
Input:  torch.Size([4, 3, 128, 128])
Output: torch.Size([4, 1, 128, 128])
```

## Loss Functions

Two complementary loss functions are combined to optimize pixel-wise classification and foreground region overlap.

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

Where:

- \(p_i\) represents the predicted foreground probability.
- \(y_i\) represents the ground truth pixel label.
- \(\epsilon\) is a smoothing constant of 0.000001.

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

Measures the overlap between predicted and ground truth foreground regions.

$$
Dice=\frac{2TP}{2TP+FP+FN}
$$

### Intersection over Union

Measures the intersection of predicted and ground truth regions relative to their union.

$$
IoU=\frac{TP}{TP+FP+FN}
$$

### Pixel Accuracy

Measures the proportion of correctly classified pixels.

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
$$

### Precision

Measures the proportion of predicted foreground pixels that are correctly classified.

$$
Precision=\frac{TP}{TP+FP}
$$

### Recall

Measures the proportion of actual foreground pixels successfully identified.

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
    F --> G[Calculate Combined Loss]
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

### Training Configuration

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

The baseline uses the Adam optimizer with an initial learning rate of 0.001.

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

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2,
    min_lr=1e-6
)
```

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

The baseline completed all 20 epochs without triggering early stopping.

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

Validation uses `model.eval()` and `torch.no_grad()` to ensure evaluation-specific layer behavior and disable gradient tracking.

### Reproducibility

Random seeds are initialized across Python, NumPy and PyTorch.

```python
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
```

These settings improve experimental reproducibility. Exact results may vary across hardware, software versions and computational backends.

## Single-Batch Overfitting Test

Before full-scale training, a controlled overfitting experiment was conducted to validate the training pipeline.

The model was repeatedly trained on a fixed batch of four images for 100 optimization steps.

### Experimental Configuration

| Parameter | Value |
|-----------|-------|
| Architecture | U-Net |
| Training Samples | 4 |
| Input Resolution | 128 × 128 |
| Optimization Steps | 100 |
| Device | Apple Silicon MPS |
| Loss Function | BCE + Dice Loss |

### Experimental Results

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

The resulting 97.90% Dice Score represents a debugging experiment on previously observed training samples. Generalization performance is assessed separately using validation data.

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

### Epoch-wise Training History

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

### Best Model Performance

| Evaluation Metric | Training | Validation |
|-------------------|---------:|-----------:|
| Combined Loss | 0.1719 | **0.1763** |
| Dice Score | 86.67% | **86.10%** |
| Intersection over Union | 77.73% | **76.99%** |
| Pixel Accuracy | 93.00% | **93.04%** |
| Precision | 85.86% | **86.22%** |
| Recall | 89.43% | **88.11%** |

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

The learning rate scheduler reduced the learning rate by 50% for epoch 16.

Following this adjustment:

- Validation loss decreased from 0.2082 to 0.1835 between epochs 15 and 16.
- Validation Dice increased from 83.40% to 85.31%.
- Validation IoU increased from 73.35% to 75.93%.

The best validation performance was recorded at epoch 20.

### Generalization Analysis

The difference between training and validation Dice at epoch 20 was approximately 0.57 percentage points.

| Metric | Train-Validation Absolute Gap |
|--------|------------------------------:|
| Loss | 0.0044 |
| Dice Score | 0.57 pp |
| IoU | 0.74 pp |
| Accuracy | 0.04 pp |

The small observed gaps suggest limited evidence of severe overfitting during the baseline experiment.

Training metrics are accumulated across augmented batches while model parameters are changing. Validation metrics are calculated using the model at the end of each epoch. This distinction should be considered when interpreting the generalization gap.

Independent test evaluation is required to establish final generalization performance.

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
| `artifacts/models/unet_baseline_v1.pth` | Best-performing model checkpoint |
| `artifacts/models/unet_baseline_v1.json` | Complete epoch-wise training history |

The training history contains:

- Training and validation loss.
- Dice Score.
- Intersection over Union.
- Pixel accuracy.
- Precision.
- Recall.
- Learning rate.
- Epoch number.

The current checkpoint stores the best model weights and associated metadata. Exact training resumption would additionally require optimizer state, scheduler state and random generator states.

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
│   │   └── resized_images_masks_overlay.png
│   │
│   └── models/
│       ├── unet_baseline_v1.pth
│       └── unet_baseline_v1.json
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
│   └── 02_preprocessing.ipynb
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

The structure above focuses on the data preparation and model training components. Downloaded datasets and generated training artifacts are local outputs.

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

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/arpit1507/pet-imagesegmentation-unet.git

cd pet-imagesegmentation-unet
```

### 2. Install Dependencies

The project uses [uv](https://docs.astral.sh/uv/) for dependency management and specifies Python 3.13 or higher.

```bash
uv sync
```

Ensure the training dependencies are available.

```bash
uv pip install pyyaml tqdm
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

### 6. Train the Model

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

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| PyTorch | Neural network implementation and training |
| Torchvision v2 | Dataset acquisition and synchronized transformations |
| NumPy | Numerical operations |
| Pandas | Dataset management and analysis |
| Pillow | Image loading |
| OpenCV | Image resizing and interpolation experiments |
| Matplotlib | Data visualization |
| Scikit-learn | Dataset splitting |
| PyYAML | Configuration management |
| tqdm | Training progress monitoring |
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
| Experiment reproducibility | Fixed random seed and YAML configuration |
| Code maintainability | Modular object-oriented implementation |

## Current Limitations

- The baseline uses a fixed input resolution of 128 × 128.
- Square resizing can distort the original aspect ratio.
- Uncertain boundary pixels are assigned to the background class.
- The current training-validation split does not explicitly stratify by breed.
- Results represent a single baseline training run.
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

## References

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597).
2. [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).
3. [PyTorch Documentation](https://pytorch.org/docs/stable/index.html).
4. [Torchvision Transforms v2](https://docs.pytorch.org/vision/stable/transforms.html).
5. Kingma, D. P., & Ba, J. (2014). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).

## Author

**Arpit Anil Agrawal**

M.Sc. Data Science  
TU Dortmund University, Germany

[GitHub](https://github.com/arpit1507)