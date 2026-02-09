# Hologram CNN Classifier (Google Colab)

PyTorch-based CNN for grayscale image classification (5 classes).  
The notebook was developed in Google Colab and trains a simple CNN, evaluates it on a validation split, and generates a `submission.csv` for test predictions.

## What it does
- Loads PNG images from Google Drive (train/test folders)
- Trains a CNN on 224×224 grayscale inputs
- Tracks validation loss + confusion matrix
- Focuses on **class 0 (Chlorella)** by tuning a probability threshold to improve precision while keeping recall ≥ 0.5
- Generates `submission.csv` with `ID,TARGET`

## Model
A lightweight CNN:
- 4 convolution blocks (Conv2D + BatchNorm + ReLU + MaxPool)
- Global average pooling + MLP head
- CrossEntropy loss, Adam optimizer, ReduceLROnPlateau scheduler

## Data layout (Google Drive)
Expected structure on Drive:
```
NN_Contest/
├─ train/
│ ├─ class0/
│ │ ├─ 1.png
│ │ └─ ...
│ ├─ class1/
│ └─ ...
└─ test/
├─ 1.png
├─ 2.png
└─ ...
```

> Note: the dataset is not included in this repository.

## How to run (Colab)
1. Open the notebook in Google Colab
2. Mount Drive when prompted:
   - `drive.mount('/content/drive')`
3. Set `data_root` to your dataset folder:
   - `/content/drive/MyDrive/NN_Contest`
4. Run all cells from top to bottom

Optional:
- Enable GPU: `Runtime → Change runtime type → GPU`

## Output
- Printed training/validation metrics per epoch
- Validation confusion matrix
- Threshold sweep results for class 0 (Chlorella)
- `submission.csv` exported at the end

Example rows in `submission.csv`:
```
ID,TARGET
1,0
2,3
3,1
```

## Notes on threshold tuning
Instead of always using `argmax`, predictions are adjusted:
- If `P(class0) >= T` → predict class 0
- Otherwise → pick the best of classes 1..4

The threshold `T` is chosen by sweeping values and selecting the best precision for class 0 while enforcing recall ≥ 0.5.

## Tech stack
- Python, NumPy, Pandas
- PyTorch + torchvision
- scikit-learn metrics (precision/recall/confusion matrix)
- Google Colab + Google Drive
