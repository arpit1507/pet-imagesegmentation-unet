# Pet Image Segmentation using U-Net

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

A computer vision project focused on binary semantic segmentation of cats and dogs using the Oxford-IIIT Pet Dataset.

The objective is to develop a U-Net architecture from scratch in PyTorch to classify individual pixels as foreground or background, with an emphasis on reproducible preprocessing, modular software design and systematic experimentation.

> **Current milestone:** Data exploration, preprocessing, augmentation and PyTorch data loading pipeline completed.

## Table of Contents

- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Data Pipeline](#data-pipeline)
- [Image Preprocessing](#image-preprocessing)
- [Data Augmentation](#data-augmentation)
- [PyTorch Dataset and DataLoader](#pytorch-dataset-and-dataloader)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Roadmap](#roadmap)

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
| Input resolution | 128 × 128 |
| Task | Binary Semantic Segmentation |

### Dataset Distribution

The official training and validation partition is divided using an 80:20 stratified split, preserving the original test dataset.

| Dataset | Samples |
|---------|--------:|
| Training | 2,944 |
| Validation | 736 |
| Testing | 3,669 |
| **Total** | **7,349** |

Stratified sampling helps maintain the distribution of pet breeds across the training and validation partitions.

## Exploratory Data Analysis

Exploratory analysis was conducted to understand the dataset characteristics and identify potential preprocessing challenges.

The analysis covered:

- Image dimensions and aspect ratios
- Image channel distribution
- Unique segmentation mask values
- Foreground and background pixel distributions
- Pixel-level class imbalance
- Image-mask spatial correspondence
- Dataset integrity and file consistency

### Dataset Integrity

During dataset exploration, discrepancies were identified between the number of files present in the annotation directory and the officially documented dataset size.

| Category | Count |
|----------|------:|
| Total files in trimaps directory | 14,780 |
| Hidden files | 7,390 |
| Non-hidden PNG masks | 7,390 |
| Officially listed samples | 7,349 |
| Difference in mask count | 41 |

To ensure consistent image-mask pairing, dataset construction uses the official annotation files:

- `trainval.txt`
- `test.txt`

Image and mask paths are generated using their corresponding image identifiers, avoiding dependency on directory ordering and hidden metadata files.

## Data Pipeline

The preprocessing pipeline follows a modular architecture that separates dataset acquisition, transformation and batch generation.

```mermaid
flowchart TD
    A[Oxford-IIIT Pet Dataset] --> B[Dataset Acquisition]
    B --> C[Data Integrity Checks]
    C --> D[Dataset Splitting]

    D --> E[Training Dataset]
    D --> F[Validation Dataset]
    D --> G[Test Dataset]

    E --> H[Training Transformations]
    F --> I[Evaluation Transformations]
    G --> I

    H --> J[PyTorch DataLoader]
    I --> J

    J --> K[Image and Mask Batches]
```

## Image Preprocessing

### 1. Binary Mask Conversion

The original dataset provides segmentation annotations in the form of trimaps containing three distinct pixel values.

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

*Comparison of RGB images, binary segmentation masks and corresponding overlays across four different resolutions.*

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

**Decision:** A resolution of 128 × 128 was selected for the initial baseline to balance computational efficiency and spatial detail.

The impact of higher resolutions on segmentation accuracy will be evaluated during model training.

### 3. Interpolation Strategy

Bilinear and nearest-neighbor interpolation were compared to investigate their effects on segmentation masks.

![Interpolation Comparison](artifacts/images/interpolation_comparison.webp)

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

Mathematically:

$$
X_{scaled} = \frac{X}{255}
$$

The initial preprocessing pipeline uses pixel scaling without additional channel-wise standardization.

## Data Augmentation

Data augmentation is implemented using Torchvision Transforms v2 to introduce variability during training while maintaining spatial correspondence between images and segmentation masks.

The following visualizations use transformed input images and their ground truth masks.

### 1. Random Horizontal Flip

![Horizontal Flip](artifacts/images/horizontal_flip_transformation.webp)

A horizontal flip introduces variations in object orientation and position.

The same transformation is applied to both the RGB image and segmentation mask to preserve pixel-level alignment.

```python
v2.RandomHorizontalFlip(p=0.5)
```

### 2. Random Rotation

![Random Rotation](artifacts/images/random_rotation_transformation.webp)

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

![Photometric Distortion](artifacts/images/photometric_distortion_transformation.webp)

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
| Image Batch | `[B, 3, 128, 128]` | float32 | 0–1 |
| Mask Batch | `[B, 1, 128, 128]` | float32 | {0, 1} |

`B` represents the batch size.

The single-channel floating-point segmentation masks are prepared for binary segmentation using `BCEWithLogitsLoss`.

## Project Structure

```text
pet-imagesegmentation-unet/
│
├── artifacts/
│   └── images/
│       ├── horizontal_flip_transformation.webp
│       ├── interpolation_comparison.webp
│       ├── photometric_distortion_transformation.webp
│       ├── random_rotation_transformation.webp
│       └── resized_images_masks_overlay.webp
│
├── config/
│   └── config.yaml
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
│   └── data/
│       ├── download.py
│       ├── dataset.py
│       ├── transforms.py
│       └── dataloader.py
│
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

### Module Responsibilities

| Module | Responsibility |
|--------|----------------|
| `download.py` | Dataset acquisition and extraction |
| `dataset.py` | Custom Dataset and binary mask conversion |
| `transforms.py` | Training and evaluation transformations |
| `dataloader.py` | Batch creation and data loading |
| `config.yaml` | Centralized configuration management |

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| PyTorch | Dataset and DataLoader implementation |
| Torchvision v2 | Image and mask transformations |
| NumPy | Numerical operations |
| Pandas | Dataset management |
| Pillow | Image loading |
| OpenCV | Image resizing and interpolation experiments |
| Matplotlib | Data visualization |
| Scikit-learn | Dataset splitting |
| PyYAML | Configuration management |
| uv | Dependency management |

## Key Engineering Decisions

| Challenge | Implementation |
|-----------|----------------|
| Inconsistent directory file counts | Annotation-based sample selection |
| Variable image dimensions | Fixed-resolution resizing |
| Categorical mask preservation | Nearest-neighbor interpolation |
| Image-mask misalignment | Synchronized transformations |
| Memory consumption | Lazy loading |
| Storage consumption | Online data augmentation |
| Reproducible dataset splitting | Fixed random seed |
| Configuration management | YAML-based configuration |
| Code maintainability | Modular data pipeline |

## Roadmap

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

### Phase 2 — Model Development

- [ ] Implement U-Net from scratch
- [ ] Implement encoder and decoder blocks
- [ ] Implement skip connections
- [ ] Implement BCE and Dice loss functions
- [ ] Develop training and validation pipelines
- [ ] Implement model checkpointing and early stopping

### Phase 3 — Evaluation and Experimentation

- [ ] Evaluate Dice Score and Intersection over Union
- [ ] Compare different loss functions
- [ ] Evaluate augmentation effectiveness
- [ ] Compare input resolutions
- [ ] Perform segmentation error analysis
- [ ] Integrate MLflow experiment tracking

### Phase 4 — Deployment and MLOps

- [ ] Export trained model to ONNX
- [ ] Benchmark inference latency
- [ ] Develop FastAPI inference endpoints
- [ ] Build an interactive Streamlit application
- [ ] Implement automated tests
- [ ] Containerize using Docker
- [ ] Deploy on Azure Container Apps
- [ ] Automate deployment using GitHub Actions

## References

- [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Torchvision Transforms v2](https://docs.pytorch.org/vision/stable/transforms.html)

## Author

**Arpit Anil Agrawal**

M.Sc. Data Science, TU Dortmund University, Germany

[GitHub](https://github.com/arpit1507)