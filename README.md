# 🧩 Sudoku Digit Recognizer

A pipeline for recognizing digits in Sudoku cells. It generates synthetic training data, trains a CNN classifier, and exports models for deployment—including mobile-ready TorchScript Lite format.

## Overview

This project classifies individual Sudoku cell images into **10 classes**:

| Label | Meaning |
|-------|---------|
| `E`   | Empty cell |
| `1`–`9` | Filled digits |

The workflow has three parts:

1. **`generate.py`** — create a synthetic dataset with varied fonts, colors, and augmentations
2. **`train.ipynb`** — train a CNN, evaluate it, and export checkpoints
3. **`ensemble.py`** — combine multiple trained models into a single ensemble predictor

## ✅ Pre-trained Model (`models/model.ptl`)

The repo includes a ready-to-use model at `models/model.ptl`. You can load it directly without training.

It is an **ensemble of 3 digit recognizer models**. Their predictions are averaged to produce the final class. On the author's private test cases, it reaches **almost 100% accuracy**. Those test images are not included in this repository.

**Important:** This model is trained on synthetic Sudoku-style cell images (printed/typeface digits with varied fonts and backgrounds). It is **not designed for handwritten digits**, and its performance on handwriting has not been evaluated.

Example usage with PyTorch Mobile:

```python
import torch
from PIL import Image
from torchvision import transforms

model = torch.jit.load("models/model.ptl", map_location="cpu")
model.eval()

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.Grayscale(),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])

img = transform(Image.open("cell.jpg")).unsqueeze(0)
with torch.no_grad():
    predIdx = model(img).argmax(1).item()

classNames = ["E", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
print(classNames[predIdx])
```

Input should be a single cropped Sudoku cell image, grayscale or RGB, resized to 64×64 with the same normalization used during training.

## 📦 Requirements

```bash
pip install torch torchvision pillow numpy tqdm matplotlib seaborn scikit-learn
```

GPU is optional but recommended for training.

## 🚀 Getting Started

### 1. Generate data

Update `outputDir` in `generate.py`, then run:

```bash
python generate.py
```

Images are saved under class folders:

```
path/to/your/data/
├── E/
├── 1/
├── 2/
...
└── 9/
```

You can also place your own images in the same folder structure. Supported formats: `.jpg`, `.jpeg`, `.png`.

Optional: add custom fonts to a local `fonts/` directory next to `generate.py`.

### 2. Train a model

Open `train.ipynb` and set your paths in the **Configuration** cell:

```python
dataDir = "./path/to/your/data"
modelsDir = "./path/to/your/models"
```

Run all cells in order. The notebook will:

- Split data into train / validation / test sets
- Train a CNN with early stopping
- Save `best_model.pth` and `model.pt`
- Show test accuracy and a confusion matrix
- Export a mobile model as `model.ptl`

### 3. Build an ensemble (optional)

Edit the model paths in `ensemble.py`, then run:

```bash
python ensemble.py
```

This loads multiple `.ptl` models, averages their softmax outputs, and saves `ensemble.ptl`.

## 📁 Project Structure

```
Sudoku Box Extractor/
├── generate.py       # Synthetic dataset generation
├── train.ipynb       # Model training and export
├── ensemble.py       # Multi-model ensemble
├── models/
│   └── model.ptl     # Pre-trained ensemble model (ready to use)
├── fonts/            # Optional custom fonts
├── path/to/your/data/    # Training images (you create this)
└── path/to/your/models/  # Checkpoints and exports (you create this)
```

## 🧠 Model Outputs

| File | Description |
|------|-------------|
| `models/model.ptl` | Pre-trained 3-model ensemble, ready for inference |
| `best_model.pth` | Best weights from training (PyTorch state dict) |
| `model.pt` | TorchScript model for inference |
| `model.ptl` | Mobile-optimized TorchScript Lite model (from training) |
| `ensemble.ptl` | Custom ensemble built via `ensemble.py` |

## Notes

- Replace all `./path/to/your/...` placeholders with your actual directories before running.
- `generate.py` searches system font directories on Windows, macOS, and Linux automatically.
- The training notebook uses a stratified split so each class is represented in train, validation, and test sets.
"# digit-recognizer" 
