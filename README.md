# Handwritten Digit Recognition using CNN

A deep learning project that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN) trained on the MNIST dataset.

## Project Overview

This project uses TensorFlow and Keras to build a CNN model that classifies grayscale handwritten digit images into one of ten classes (0–9).

The model learns visual patterns from handwritten images and predicts the corresponding digit.

## Technologies Used

- Python
- TensorFlow & Keras
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Dataset

**MNIST Handwritten Digit Dataset**

- 60,000 training images
- 10,000 testing images
- Image dimensions: 28 × 28 pixels
- Grayscale images
- 10 output classes (digits 0–9)

The dataset is loaded directly using TensorFlow's Keras API.

## Model Architecture

The CNN model consists of:

1. **Reshape Layer:** Converts images into a format suitable for convolution.
2. **Convolutional Layer:** Extracts visual features using 32 filters and ReLU activation.
3. **Max Pooling Layer:** Reduces spatial dimensions.
4. **Flatten Layer:** Converts feature maps into a one-dimensional vector.
5. **Dense Layer:** Learns higher-level patterns using 64 neurons.
6. **Output Layer:** Uses 10 neurons with Softmax activation to classify digits.

## Data Preprocessing

- Loaded the MNIST dataset.
- Normalized pixel values from 0–255 to 0–1.
- Reshaped images to include a grayscale channel.

## Model Training

- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Evaluation Metric: Accuracy
- Training Epochs: 3

## Model Evaluation

The trained model is evaluated using the MNIST test dataset.

Additional evaluation includes:

- Confusion Matrix
- Classification Report
- Precision
- Recall
- F1-score

These metrics help analyze the model's classification performance beyond accuracy.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/pratyusha558/Digit-recognizer.git
cd Digit-recognizer
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the project

```bash
python main.py
```

## Future Improvements

- Experiment with different CNN architectures.
- Increase training epochs and tune hyperparameters.
- Visualize training and validation performance.
- Analyze misclassified handwritten digits.
- Build an interactive interface for digit prediction.

## Author

**Pratyusha Kotagiri**

[GitHub](https://github.com/pratyusha558)