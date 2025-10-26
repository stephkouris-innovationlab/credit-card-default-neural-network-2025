# credit-card-default-neural-network-2025
# Neural Network from Scratch - Credit Card Default Prediction

A professional implementation of a feedforward neural network built entirely from scratch using only NumPy, applied to real-world credit card default prediction. This project demonstrates deep understanding of machine learning fundamentals without relying on high-level frameworks like TensorFlow or PyTorch.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24+-orange.svg)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Project Overview

This project implements a complete neural network system for financial risk assessment, predicting which credit card customers are likely to default on their payments. Built from the ground up to understand the mathematical foundations of deep learning.

### Key Results
- **81% Test Accuracy** on 30,000 real customer records
- **0.76 AUC-ROC Score** demonstrating strong discriminative ability
- **37% Recall Rate** on defaults while maintaining 94% specificity
- Handles realistic class imbalance (22% default rate)

## Dataset

**Source:** UCI Machine Learning Repository - Default of Credit Card Clients Dataset

- **Records:** 30,000 customers from Taiwan (2005)
- **Features:** 23 variables including:
  - Demographics: Age, sex, education, marital status
  - Credit information: Credit limit
  - Payment history: 6 months of payment status
  - Financial data: 6 months of bill amounts and payment amounts
- **Target Variable:** Binary classification (1 = default, 0 = no default)
- **Class Distribution:** 22% default, 78% no default (realistic imbalance)

**Download Dataset:**
- [Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) (Recommended)
- [UCI Repository](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)

## Quick Start

### Prerequisites

```bash
Python 3.8 or higher
```

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/credit-card-default-neural-network.git
cd credit-card-default-neural-network
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Download the dataset**
   - Download `UCI_Credit_Card.csv` from [Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)
   - Place it in the project root directory
   - Note: If dataset is not found, synthetic data will be automatically generated

4. **Run the demo**
```bash
python Credit_Card_Default_Demo.py
```

## Project Structure

```
.
├── neural_network.py              # Core neural network implementation
├── Credit_Card_Default_Demo.py   # Full demonstration and training script
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
├── UCI_Credit_Card.csv           # Dataset (download separately)
└── output/                        # Generated visualizations
    ├── roc_curve.png
    ├── training_history.png
    ├── confusion_matrix.png
    └── prediction_distribution.png
```

## Technical Implementation

### Architecture

**Neural Network Structure:**
- **Input Layer:** 23 features (customer financial data)
- **Hidden Layer 1:** 32 neurons with ReLU activation
- **Hidden Layer 2:** 16 neurons with ReLU activation
- **Output Layer:** 1 neuron with Sigmoid activation (binary classification)

**Architecture Diagram:**
```
Input (23) → Hidden (32) → Hidden (16) → Output (1)
             ReLU           ReLU          Sigmoid
```

### Key Features

- **From Scratch Implementation** - Pure NumPy, no deep learning frameworks
- **Backpropagation** - Full gradient computation using chain rule
- **He Initialization** - Prevents vanishing/exploding gradients with ReLU
- **Mini-Batch Gradient Descent** - Efficient training with batch size of 64
- **Binary Cross-Entropy Loss** - Appropriate for classification tasks
- **Data Preprocessing** - StandardScaler normalization for stable training
- **Validation Monitoring** - Detects overfitting during training
- **Professional Visualizations** - ROC curves, confusion matrices, training history

### Training Process

```python
from neural_network import NeuralNetwork

# Initialize model
model = NeuralNetwork(
    layer_sizes=[23, 32, 16, 1],
    learning_rate=0.05
)

# Train with validation
history = model.train(
    X_train, y_train,
    epochs=100,
    batch_size=64,
    validation_data=(X_test, y_test),
    verbose=True
)

# Make predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)
```

## Results and Visualizations

### Performance Metrics

| Metric | Score | Description |
|--------|-------|-------------|
| **Test Accuracy** | 81% | Overall correct predictions |
| **AUC-ROC** | 0.76 | Discriminative ability |
| **Precision (Default)** | 63% | Accuracy when flagging defaults |
| **Recall (Default)** | 37% | % of actual defaults caught |
| **Specificity** | 94% | Accuracy on non-defaults |

### Generated Visualizations

The demo automatically generates 4 professional visualizations:

#### 1. ROC Curve
Shows the model's ability to discriminate between classes across all thresholds.

#### 2. Training History
Tracks loss and accuracy over epochs - demonstrates stable convergence without overfitting.

#### 3. Confusion Matrix
Detailed breakdown showing true positives, false positives, true negatives, and false negatives.

#### 4. Prediction Distribution
Histogram of model confidence scores, showing separation between default and non-default customers.

## Business Impact

This model enables financial institutions to:
- **Proactively identify high-risk customers** before defaults occur
- **Balance investigation costs** against missed default losses
- **Make data-driven lending decisions** with quantified risk scores
- **Optimize credit approval thresholds** based on business risk tolerance

### Real-World Application

The model catches approximately **1 out of 3 defaults** while maintaining high accuracy on safe customers. This trade-off can be adjusted by changing the decision threshold based on business needs:

- **Lower threshold (0.3):** Catch more defaults, more false alarms
- **Higher threshold (0.7):** Fewer false alarms, miss more defaults

## Code Examples

### Basic Usage

```python
from neural_network import NeuralNetwork
import numpy as np
from sklearn.preprocessing import StandardScaler

# Prepare data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and train model
model = NeuralNetwork([23, 32, 16, 1], learning_rate=0.05)
history = model.train(X_train_scaled, y_train, epochs=100, batch_size=64)

# Evaluate
test_predictions = model.predict(X_test_scaled)
test_probabilities = model.predict_proba(X_test_scaled)

print(f"Test Accuracy: {np.mean(test_predictions == y_test):.2%}")
```

### Custom Architecture

```python
# Deeper network
model = NeuralNetwork([23, 64, 32, 16, 1], learning_rate=0.05)

# Shallower network (faster training)
model = NeuralNetwork([23, 16, 1], learning_rate=0.05)

# Custom learning rate
model = NeuralNetwork([23, 32, 16, 1], learning_rate=0.01)
```

### Custom Threshold

```python
# More conservative (catch more defaults)
predictions = model.predict(X_test, threshold=0.3)

# More selective (fewer false alarms)
predictions = model.predict(X_test, threshold=0.7)
```

## Skills Demonstrated

This project demonstrates proficiency in:

### 1. Neural Network Fundamentals
- Forward propagation and backpropagation algorithms
- Activation functions (ReLU, Sigmoid) and their derivatives
- Loss functions (Binary Cross-Entropy)
- Weight initialization strategies (He initialization)

### 2. Machine Learning Engineering
- Data preprocessing and normalization
- Train-test splitting and validation
- Handling imbalanced datasets
- Model evaluation metrics (accuracy, precision, recall, AUC-ROC)

### 3. Software Development
- Object-oriented design in Python
- Type annotations for code clarity
- Modular, reusable architecture
- Professional documentation

### 4. Domain Knowledge
- Financial risk assessment
- Cost-benefit analysis in lending
- Business metrics interpretation
- Trade-offs in classification thresholds

## Customization

### Modify Network Architecture

Edit `Credit_Card_Default_Demo.py` line 256-258:

```python
model = NeuralNetwork(
    layer_sizes=[23, 64, 32, 1],  # Change these numbers
    learning_rate=0.01             # Adjust learning rate
)
```

### Adjust Training Parameters

Edit `Credit_Card_Default_Demo.py` lines 264-269:

```python
history = model.train(
    X_train, y_train,
    epochs=200,        # More training
    batch_size=32,     # Smaller batches
    validation_data=(X_test, y_test),
    verbose=True
)
```

## Contributing

This is an educational project, but suggestions are welcome. Feel free to:
- Open issues for bugs or questions
- Submit pull requests for improvements
- Share how you have extended the project

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **Dataset:** UCI Machine Learning Repository
- **Inspiration:** Understanding neural networks from first principles
- **Tools:** NumPy, Matplotlib, Seaborn, Scikit-learn

## Contact
Stephan Kouris
LinkedIn Profile: https://www.linkedin.com/in/stephankouris/

---

**If you found this project helpful, please consider starring the repository.**

Built to demonstrate machine learning fundamentals and software engineering best practices.

