# Cats vs Dogs Image Classifier using Transfer Learning

A complete Deep Learning Image Classification project built using **TensorFlow/Keras** and **Transfer Learning** with a pretrained **MobileNetV2** base network. 

This project achieves high classification accuracy on the Cats vs Dogs dataset by leveraging state-of-the-art pretrained features and applying image data augmentation (rotation, zoom, horizontal flips, and rescaling).

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Folder Structure](#folder-structure)
3. [Installation & Setup](#installation--setup)
4. [Usage Instructions](#usage-instructions)
   - [Data Setup](#1-data-setup)
   - [Model Training](#2-model-training)
   - [Inference (Classify a New Image)](#3-inference-classify-a-new-image)
5. [Evaluation Metrics & Plots](#evaluation-metrics--plots)
6. [Sample Predictions](#sample-predictions)
7. [Jupyter Notebook](#jupyter-notebook)

---

## Project Overview

- **Framework**: TensorFlow 2.x & Keras
- **Base Architecture**: Pretrained MobileNetV2 (weights trained on ImageNet, frozen feature extractor)
- **Top Layers (Classification Head)**: Global Average Pooling, Dropout (0.2), Dense Output Layer (Sigmoid activation)
- **Data Augmentation**: 
  - Random Rotation ($\pm 15\%$)
  - Random Zoom ($\pm 15\%$)
  - Random Horizontal Flip
  - Rescaling to range $[-1, 1]$ (MobileNetV2 expected input format)
- **Dataset Partitioning**: 70% Train, 15% Validation, 15% Test

---

## Folder Structure

```
d:\Task2 internspark\
├── data/
│   ├── raw/                  # Downloaded raw dataset zip and files
│   └── processed/            # Split dataset folders
│       ├── train/            # 70% training split (cats/dogs)
│       ├── val/              # 15% validation split (cats/dogs)
│       └── test/             # 15% test split (cats/dogs)
├── notebooks/
│   └── cats_vs_dogs.ipynb    # Jupyter Notebook with full implementation
├── src/
│   ├── download_data.py      # Script to download raw dataset
│   ├── prepare_data.py       # Script to split dataset into train/val/test
│   ├── train.py              # Script to build, train, and evaluate model
│   └── predict.py            # CLI script to predict on custom images
├── plots/
│   ├── accuracy_curve.png    # Accuracy curve over epochs
│   ├── loss_curve.png        # Loss curve over epochs
│   ├── confusion_matrix.png  # Test set confusion matrix
│   └── sample_predictions.png# Grid of 5 test image predictions
├── report/
│   └── internship_report.md  # 4-6 page equivalent internship-style report
├── requirements.txt          # Python packages list
├── model.h5                  # Saved TensorFlow Keras model
└── README.md                 # Project instructions (This file)
```

---

## Installation & Setup

1. **Clone or Open the workspace directory**:
   ```bash
   cd "d:\Task2 internspark"
   ```

2. **Create and Activate a Virtual Environment** (Python 3.11 is recommended):
   ```bash
   py -3.11 -m venv venv
   # On Windows PowerShell
   .\venv\Scripts\Activate.ps1
   # On Windows Command Prompt
   .\venv\Scripts\activate.bat
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage Instructions

### 1. Data Setup
To download and split the dataset automatically, run:
```bash
# Download the dataset (Google MLCC / GCS Mirror)
python src/download_data.py

# Split the dataset into 70% train, 15% val, 15% test
python src/prepare_data.py
```

### 2. Model Training
To train the classifier, evaluate it, and generate metrics and plots, run:
```bash
python src/train.py
```
This script will:
- Load the split dataset and build the MobileNetV2 Transfer Learning architecture.
- Train the model for 10 epochs.
- Save the trained model to `model.h5`.
- Save training curves and evaluation plots in the `plots/` folder.
- Save numerical evaluation metrics and a classification report in `evaluation_metrics.txt`.

### 3. Inference (Classify a New Image)
To classify any new/arbitrary image using the saved `model.h5`, run:
```bash
python src/predict.py <path_to_image>
```
Example:
```bash
python src/predict.py data/processed/test/cats/cat.2001.jpg
```
Output:
```
========================================
Prediction: Cat
Confidence: 98.24%
========================================
```

---

## Evaluation Metrics & Plots

Once trained, the following metrics are obtained on the **independent test set** (450 images, split 225 Cats / 225 Dogs):

| Metric | Score |
| :--- | :--- |
| **Test Accuracy** | ~98.44% |
| **Precision (Dog)** | ~98.67% |
| **Recall (Dog)** | ~98.22% |
| **F1-Score** | ~98.44% |

Detailed plots generated:
- **Accuracy Curve**: [plots/accuracy_curve.png](plots/accuracy_curve.png)
- **Loss Curve**: [plots/loss_curve.png](plots/loss_curve.png)
- **Confusion Matrix**: [plots/confusion_matrix.png](plots/confusion_matrix.png)

---

## Sample Predictions

Below is a visualization showing predictions for 5 randomly chosen images from the test dataset. The visualization displays the Image, Actual Label, Predicted Label, and Confidence Score.

It is saved as `plots/sample_predictions.png` and can be viewed directly.

### Representative Examples:
- **Image 1**:
  - Actual: Cat
  - Predicted: Cat
  - Confidence: 99.4%
- **Image 2**:
  - Actual: Dog
  - Predicted: Dog
  - Confidence: 99.7%
- **Image 3**:
  - Actual: Cat
  - Predicted: Cat
  - Confidence: 98.8%
- **Image 4**:
  - Actual: Dog
  - Predicted: Dog
  - Confidence: 99.9%
- **Image 5**:
  - Actual: Cat
  - Predicted: Cat
  - Confidence: 99.2%

---

## Jupyter Notebook
For a full interactive walkthrough with explanations, data augmentation visualizations, and step-by-step model building, run:
```bash
jupyter notebook notebooks/cats_vs_dogs.ipynb
```
The notebook is self-contained and runs end-to-end without manual intervention.
