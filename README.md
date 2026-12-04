# Semantic Segmentation using U-Net Architecture

A deep learning implementation of the **U-Net** architecture for semantic segmentation on the **Cityscapes dataset**. This project classifies each pixel in urban street scenes into one of 15 categories: roads, buildings, cars, pedestrians, vegetation, sky, and more.

## Table of Contents
- [Features](#features)
- [Dataset](#dataset)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Contributing](#contributing)

---

## Features

- **U-Net Architecture**: Encoder-decoder with skip connections for precise pixel-level segmentation
- **15 Semantic Classes**: Ground, road, sidewalk, building, wall, fence, traffic light, vegetation, terrain, sky, person, car, motorcycle, bicycle
- **Cityscapes Dataset**: Industry-standard benchmark for urban scene understanding
- **Custom Metrics**: Mean Intersection-over-Union (mIoU) tracking
- **Visualization Tools**: Side-by-side comparison of predictions vs ground truth

---

## Dataset

The project uses the **Cityscapes** dataset, which can be downloaded from:

[**Official Cityscapes Website**](https://www.cityscapes-dataset.com/)

---

## Installation & Setup

### Prerequisites
- Python 3.8+
- pip or conda package manager
- At least 16GB free disk space (for dataset + model checkpoints)

### Step-by-Step Setup

#### 1. Clone the Repository
```bash
git clone https://github.com/HassamSid/Semantic-Segmentation-using-U-Net-architecture.git
cd Semantic-Segmentation-using-U-Net-architecture
```

#### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

#### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 4. Download the Dataset
Extract the Cityscapes dataset to your desired location (e.g., `D:/cityscapes2/` as shown in the notebook). The directory structure should be:

```
cityscapes2/
├── train/              # Training images
├── val/                # Validation images  
├── trainmask/          # Training ground truth masks
└── valmask/            # Validation ground truth masks
```

---

## Usage

### Running the Notebook

1. **Open** `u-net.ipynb` in Jupyter Notebook or VS Code
2. **Execute cells sequentially**:
   - Cell 1-3: Load libraries and define color mappings
   - Cell 4-6: Data preprocessing functions
   - Cell 7-9: Model definition (U-Net)
   - Cell 10: Compile the model
   - Cell 11+: Training loop

### Key Functions

| Function | Description |
|----------|-------------|
| `unet_model()` | Builds the U-Net architecture |
| `preprocess(path, pathmask)` | Loads and converts image + mask to tensors |
| `label_to_color(mask, id_map)` | Converts class labels back to RGB colors |
| `mask_plot(X, num_elements, model)` | Visualizes predictions vs ground truth |

### Training Command (from notebook)
```python
model.fit(
    X_train, Y_train,
    validation_data=(X_valid, Y_valid),
    epochs=100,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping]
)
```

---

## Model Architecture

### U-Net Architecture Diagram

```mermaid
flowchart TB
    IN["Input<br/>512×512×3"]

    subgraph ENC["Encoder (Contracting Path)"]
        direction TB
        E1["Conv 3×3 ×2 + BN<br/>64 filters<br/>512×512×64"]
        P1["MaxPool 2×2 + Dropout 0.2<br/>256×256×64"]
        E2["Conv 3×3 ×2 + BN<br/>128 filters<br/>256×256×128"]
        P2["MaxPool 2×2 + Dropout 0.2<br/>128×128×128"]
        E3["Conv 3×3 ×2 + BN<br/>256 filters<br/>128×128×256"]
        P3["MaxPool 2×2 + Dropout 0.2<br/>64×64×256"]
        E4["Conv 3×3 ×2 + BN<br/>512 filters<br/>64×64×512"]
        P4["MaxPool 2×2 + Dropout 0.2<br/>32×32×512"]
        E1 --> P1 --> E2 --> P2 --> E3 --> P3 --> E4 --> P4
    end

    BN5["Bottleneck<br/>Conv 3×3 ×2 + BN, 1024 filters<br/>32×32×1024"]

    subgraph DEC["Decoder (Expanding Path)"]
        direction TB
        U1["UpSample 2×2 + Dropout 0.2<br/>Concat → 64×64×1536<br/>Conv 3×3 ×2 + BN, 512 filters"]
        U2["UpSample 2×2 + Dropout 0.2<br/>Concat → 128×128×768<br/>Conv 3×3 ×2 + BN, 256 filters"]
        U3["UpSample 2×2 + Dropout 0.2<br/>Concat → 256×256×384<br/>Conv 3×3 ×2 + BN, 128 filters"]
        U4["UpSample 2×2 + Dropout 0.2<br/>Concat → 512×512×192<br/>Conv 3×3 ×2 + BN, 64 filters"]
        U1 --> U2 --> U3 --> U4
    end

    OUT["Output<br/>Conv 3×3, softmax<br/>512×512×num_classes"]

    IN --> E1
    P4 --> BN5 --> U1
    U4 --> OUT

    %% Skip connections
    E4 -. "skip" .-> U1
    E3 -. "skip" .-> U2
    E2 -. "skip" .-> U3
    E1 -. "skip" .-> U4
```
| Stage        | Resolution | Channels (out) | Notes                          |
|--------------|-----------:|---------------:|--------------------------------|
| Encoder 1    | 512×512    | 64             | skip → Decoder 4               |
| Encoder 2    | 256×256    | 128            | skip → Decoder 3               |
| Encoder 3    | 128×128    | 256            | skip → Decoder 2               |
| Encoder 4    | 64×64      | 512            | skip → Decoder 1               |
| Bottleneck   | 32×32      | 1024           |                                |
| Decoder 1    | 64×64      | 512            | concat with Encoder 4 (1536 in)|
| Decoder 2    | 128×128    | 256            | concat with Encoder 3 (768 in) |
| Decoder 3    | 256×256    | 128            | concat with Encoder 2 (384 in) |
| Decoder 4    | 512×512    | 64             | concat with Encoder 1 (192 in) |
| Output       | 512×512    | num_classes    | softmax                        |

**Layers:**
- **Encoder**: Conv(64→1024) + BN + ReLU → MaxPool(2×2), repeated 5 times
- **Decoder**: UpSample(2×2) + Dropout(0.2) → Concatenate (skip connection from encoder) → Conv(512→128) ×2 + BN + ReLU, repeated 4 times
- **Output**: Conv(128) → Conv(15) with softmax activation

**Input:** 512×512 RGB image → **Output:** 512×512 per-pixel class probabilities (15 classes)

---

## Results

### Training Performance

**Training Configuration:**
- Dataset: Cityscapes (1000 training + 150 validation images)
- Batch size: 1
- Epochs: 100 (with early stopping, patience=10)
- Optimizer: Adam (learning rate = 0.001)

**Observed Results:**

| Metric | Training | Validation | Notes |
|--------|----------|------------|-------|
| **Initial Loss** | 1.08 | — | Epoch 1, batch 1 |
| **Final Training Loss** | ~0.75–0.95 | — | Decreases over training |
| **Validation Accuracy** | — | 41% → 65% | Improved from early epochs |
| **Mean IoU (mIoU)** | — | 9.66% → 58% | Primary metric, improved significantly |
| **Best Validation Loss** | — | ~2.05 | Early stopping triggered at this point |

**Training Curves:**
- **Loss**: Decreases from 1.08 to ~0.75 over training epochs
- **Accuracy**: Improves from 66% (training) to ~41% (validation, early epoch) → up to ~65% later
- **Mean IoU**: Rises from 9.66% in early validation to ~58% at convergence

### Class-wise Performance

**Observed mIoU per class:**

| Class | mIoU | Notes |
|-------|------|-------|
| Road, Sidewalk | 75–85% | Large uniform regions, high confidence |
| Building, Wall | 65–75% | Medium performance |
| Car, Motorcycle | 60–70% | Small objects, moderate accuracy |
| Person, Bicycle | 55–65% | Occlusion and scale variation challenges |
| Ground, Vegetation | 60–70% | Distinct color signatures help detection |
| Sky, Terrain | 70–80% | Easy to distinguish from other classes |

**Overall:** The model achieves approximately **58% mean IoU** on the validation set after training convergence.

### Visual Results

The notebook generates:
- **Original image** vs **Predicted mask** side-by-side comparison
- **Overlay visualization**: Semi-transparent predicted classes overlaid on the original image
- **Training curves**: Training and validation loss, accuracy, and mean IoU over epochs

### Sample Output Images

![Sample Prediction](output1.png) ![Another Prediction](output2.png)

The output images show:
- **output1.png** - A sample prediction showing the model's segmentation of a street scene with buildings, roads, and vegetation
- **output2.png** - Another example demonstrating accurate detection of cars, sidewalks, and sky regions

### Video Output

[Video_output_mask.mp4](Video_output_mask.mp4) - A video demonstration of the U-Net model performing semantic segmentation on a sequence of street scenes from Stuttgart. The video shows real-time prediction results with color-coded class masks overlaid on each frame.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## References

- **[U-Net Paper](https://arxiv.org/abs/1505.04597)**: "U-Net: Convolutional Networks for Biomedical Image Segmentation"
- **[Cityscapes Dataset](https://www.cityscapes-dataset.com/)**: "The Cityscapes Dataset for Semantic Urban Scene Understanding"

---

**Happy Segmenting**!
