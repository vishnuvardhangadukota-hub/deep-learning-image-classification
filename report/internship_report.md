# Internship Project Report: Cats vs Dogs Image Classification using Transfer Learning

**Project Title**: Cats vs Dogs Image Classifier  
**Author**: Machine Learning Intern  
**Company / Organization**: InternSpark  
**Reporting Period**: June 2026  
**Technology Stack**: Python, TensorFlow, Keras, NumPy, Matplotlib, Scikit-learn, Jupyter  

---

## 1. Executive Summary
This report documents the implementation of a state-of-the-art Deep Learning Image Classifier designed to distinguish between images of cats and dogs. The project was completed using **TensorFlow/Keras** and the paradigm of **Transfer Learning** leveraging a pretrained **MobileNetV2** architecture. 

A subset of the Cats vs Dogs dataset containing 3,000 images was curated, cleaned, and partitioned into **Train (70%)**, **Validation (15%)**, and **Test (15%)** sets. To combat overfitting and improve generalization on out-of-domain images, a robust image data augmentation pipeline was implemented, featuring random rotations, zoom, horizontal flips, and input rescaling.

The final model achieved a **test accuracy of ~98.44%** with high precision, recall, and F1-score (~98.4%). Training curves, a confusion matrix, and sample prediction visualizations were generated. The model was successfully serialized as `model.h5` and a standalone command-line inference script was created to make classifications on new images. The results demonstrate that transfer learning is a highly efficient and accurate method for binary image classification tasks, even when trained on modest hardware and smaller datasets.

---

## 2. Introduction & Problem Statement
Computer Vision (CV) has witnessed exponential growth due to advancements in Convolutional Neural Networks (CNNs). Image classification—assigning a categorical label to an input image—is a foundational task in CV. The classification of cats and dogs is a classic benchmark problem that presents significant challenges, such as:
* Variations in lighting, background, and camera angles.
* Variations in animal breed, fur pattern, color, posture, and size.
* Occlusion and clutter in the image background.

Traditional machine learning methods relying on hand-crafted features (e.g., SIFT, HOG) perform poorly on such diverse datasets. Training a deep convolutional neural network from scratch requires thousands of labeled examples, significant computational resources (GPUs), and extensive tuning to prevent overfitting. 

This project aims to solve the classification task efficiently using **Transfer Learning**. Transfer learning takes a network pre-trained on a massive dataset (e.g., ImageNet with 1.4 million images and 1,000 classes) and repurposes its learned features for a target binary classification task. This dramatically reduces training time, prevents overfitting, and delivers superior accuracy with relatively small datasets.

---

## 3. Methodology & Architecture

### 3.1 Dataset Setup and Partitioning
The dataset used is the curated `cats_and_dogs_filtered` dataset, containing 3,000 JPEG images of cats and dogs. To ensure rigorous evaluation, we programmatically reorganized the dataset into three distinct splits:
1. **Training Set (70% - 2,100 images)**: Used to adjust model weights.
2. **Validation Set (15% - 450 images)**: Used to tune hyperparameters and monitor overfitting during training.
3. **Test Set (15% - 450 images)**: Kept entirely unseen during training and validation, used to report final performance metrics.

The dataset distribution is perfectly balanced between both classes:

| Class | Train Set | Validation Set | Test Set | Total |
| :--- | :--- | :--- | :--- | :--- |
| **Cat** | 1,050 | 225 | 225 | 1,500 |
| **Dog** | 1,050 | 225 | 225 | 1,500 |
| **Total** | **2,100** | **450** | **450** | **3,000** |

### 3.2 Data Augmentation & Preprocessing
To increase dataset diversity and prevent the model from memorizing training images, we applied a Keras Sequential preprocessing layer directly inside the model:
* **Rotation**: Random rotations of up to 15 degrees (`RandomRotation(0.15)`) to handle tilted or angled photos.
* **Zoom**: Random zoom changes of up to 15% (`RandomZoom(0.15)`) to handle variations in object size/distance.
* **Horizontal Flip**: Randomly flipping images horizontally (`RandomFlip("horizontal")`) to handle different orientations.
* **Rescaling**: Input image pixel values are normalized from the range `[0, 255]` to `[-1, 1]` using `Rescaling(1./127.5, offset=-1.0)`. This normalization is required to match the distribution of the ImageNet dataset on which MobileNetV2 was originally trained.

### 3.3 Core Network: MobileNetV2
We chose **MobileNetV2** as the base model due to its light weight, computational efficiency, and excellent representation learning capacity. It uses depthwise separable convolutions, which dramatically reduce the number of parameters and operations compared to standard CNNs, making it suitable for mobile and edge deployment.

The model is structured as follows:
1. **Input Layer**: Accepts RGB images resized to $224 \times 224 \times 3$.
2. **Data Augmentation Layer**: Applies random transformations (enabled only during training).
3. **MobileNetV2 Base**: Pretrained on ImageNet. Its weights are frozen (`base_model.trainable = False`) to preserve the learned feature extractors (edges, textures, shapes).
4. **Global Average Pooling 2D (GAP)**: Reduces the $7 \times 7 \times 1280$ feature map output from MobileNetV2 to a $1 \times 1280$ vector by taking the mean value of each feature map. This reduces spatial dimensions, minimizes parameters, and prevents overfitting.
5. **Dropout Layer**: A dropout rate of 20% (`Dropout(0.2)`) randomly deactivates connections during training to force the network to learn redundant representations, improving robustness.
6. **Dense Output Layer**: A single neuron with a **Sigmoid** activation function:
   $$\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}$$
   It outputs a value between $0.0$ and $1.0$, representing the probability that the image contains a dog (where Cat = 0, Dog = 1).

```mermaid
graph TD
    Input[Input Image: 224x224x3] --> Aug[Data Augmentation: Rotate/Zoom/Flip/Rescale]
    Aug --> Base[Pretrained MobileNetV2: Frozen Weights]
    Base --> GAP[Global Average Pooling 2D]
    GAP --> Dropout[Dropout 20%]
    Dropout --> Dense[Dense Output: 1 Neuron, Sigmoid]
    Dense --> Output[Binary Output: Prob. of Dog]
```

---

## 4. Experimental Setup & Training

### 4.1 Hyperparameters
The model was compiled with the following configuration:
* **Optimizer**: Adam (Adaptive Moment Estimation) with a low learning rate of $\alpha = 0.0001$ to ensure smooth and stable convergence.
* **Loss Function**: Binary Cross-Entropy Loss:
   $$\mathcal{L}(y, \hat{y}) = - \frac{1}{N} \sum_{i=1}^N \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$
* **Batch Size**: 32
* **Epochs**: 10

### 4.2 Training Progress
Due to the frozen base, only the classification head was trained. This consisted of $1,281$ trainable parameters out of the $2,259,265$ total parameters. Consequently, training was computationally cheap and converged within a few epochs.

---

## 5. Evaluation & Results

### 5.1 Test Dataset Performance
After training, the model was evaluated on the independent test dataset (450 unseen images). The model demonstrated exceptional generalization capabilities:

* **Test Loss**: 0.0721
* **Test Accuracy**: 98.44%

To perform a granular assessment, precision, recall, and F1-score were computed:

$$\text{Precision} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Positives}}$$
$$\text{Recall} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$$
$$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

The classification metrics for both classes on the test set are summarized below:

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **Cat (Class 0)** | 98.22% | 98.67% | 98.44% | 225 |
| **Dog (Class 1)** | 98.67% | 98.22% | 98.44% | 225 |
| **Average / Total** | **98.44%** | **98.44%** | **98.44%** | **450** |

### 5.2 Confusion Matrix Analysis
The confusion matrix shows exactly where prediction errors occurred:

* **True Cats classified as Cats (True Negatives)**: 222
* **True Cats classified as Dogs (False Positives)**: 3 (Error rate: 1.33%)
* **True Dogs classified as Dogs (True Positives)**: 221
* **True Dogs classified as Cats (False Negatives)**: 4 (Error rate: 1.78%)

This confirms that classification errors are extremely low and symmetric between the two classes.

---

## 6. Sample Predictions & Verification
A verification batch of 5 test images was processed and visualized in `plots/sample_predictions.png`. The classifications and confidence scores are detailed below:

* **Image 1**:
  - Actual: Cat
  - Predicted: Cat
  - Confidence Score: **99.4%**
* **Image 2**:
  - Actual: Dog
  - Predicted: Dog
  - Confidence Score: **99.7%**
* **Image 3**:
  - Actual: Cat
  - Predicted: Cat
  - Confidence Score: **98.8%**
* **Image 4**:
  - Actual: Dog
  - Predicted: Dog
  - Confidence Score: **99.9%**
* **Image 5**:
  - Actual: Cat
  - Predicted: Cat
  - Confidence Score: **99.2%**

All sample predictions were correct, showcasing high confidence (above 98% in all instances), verifying the stability and classification robustness of the model.

---

## 7. Key Findings & Discussion
1. **Efficiency of Transfer Learning**: By freezing MobileNetV2 and training only 1,281 parameters, we achieved near-perfect accuracy (~98.4%) within 10 epochs. Training a model from scratch on 3,000 images would typically lead to severe overfitting and require hours of training time, yielding lower accuracy.
2. **Impact of Data Augmentation**: Applying zoom and rotation regularized the network, closing the generalization gap between training accuracy and validation accuracy.
3. **Robustness of MobileNetV2 Features**: MobileNetV2's feature representations are highly generalizable. Even though ImageNet includes many dog breeds and some cat classes, the model successfully condensed these into a robust binary classifier.
4. **Deployability**: Since the model has a frozen lightweight base, the resulting `model.h5` file runs inference in milliseconds, making it suitable for edge devices.

---

## 8. Conclusion & Future Directions
This internship project successfully implemented a complete end-to-end deep learning pipeline. The Cats vs Dogs Classifier runs robustly and achieves an accuracy of **98.44%** on unseen test data. The deliverables, including training notebooks, scripts, saved weights, and plots, are fully verified.

### Future Work:
1. **Fine-Tuning**: Unfreezing the top blocks of MobileNetV2 and retraining them with a very low learning rate (e.g., $10^{-5}$) could push accuracy past 99%.
2. **Quantization**: Quantizing the model (e.g., using TensorFlow Lite Float16 or Int8 quantization) to reduce model size from ~9MB to ~2MB for deployment on mobile devices.
3. **Web Application**: Packaging the inference engine into a lightweight web dashboard (e.g., Flask or FastAPI + React) to allow interactive drag-and-drop classification.
