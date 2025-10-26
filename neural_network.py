"""
Neural Network Implementation
This module defines a simple feedforward neural network with backpropagation
for binary classification tasks, such as credit risk assessment.
"""

import numpy as np
from typing import List, Tuple


class NeuralNetwork:
    """
    A simple feedforward neural network with backpropagation.
    
    Features:
    - Customizable architecture (number of layers and neurons)
    - ReLU activation for hidden layers, Sigmoid for output
    - Binary cross-entropy loss
    - Mini-batch gradient descent
    """
    
    def __init__(self, layer_sizes: List[int], learning_rate: float = 0.01):
        """
        Initialize the neural network.
        
        Args:
            layer_sizes: List of integers specifying number of neurons in each layer
                        (e.g., [784, 128, 64, 1] for input->hidden1->hidden2->output)
            learning_rate: Learning rate for gradient descent
        """
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.num_layers = len(layer_sizes)
        
        # Initialize weights and biases using He initialization
        self.weights = []
        self.biases = []
        
        for i in range(self.num_layers - 1):
            # He initialization for better training with ReLU
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i + 1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def relu(self, z: np.ndarray) -> np.ndarray:
        """
        ReLU (Rectified Linear Unit) activation function.

        Purpose: Introduces non-linearity to learn complex patterns.
        - Outputs z if z > 0, otherwise outputs 0
        - Prevents vanishing gradient problem (unlike sigmoid/tanh)
        - Computationally efficient (just a max operation)
        - Used in hidden layers to learn hierarchical features

        Example: relu(-2) = 0, relu(3) = 3
        """
        return np.maximum(0, z)

    def relu_derivative(self, z: np.ndarray) -> np.ndarray:
        """
        Derivative of ReLU for backpropagation.

        Returns 1 if z > 0, otherwise 0.
        This tells us how much to adjust weights during learning.
        """
        return (z > 0).astype(float)

    def sigmoid(self, z: np.ndarray) -> np.ndarray:
        """
        Sigmoid activation function.

        Purpose: Squashes any input to a probability between 0 and 1.
        Formula: 1 / (1 + e^(-z))

        - Output of 0.5 = neutral
        - Output near 1 = high confidence "default"
        - Output near 0 = high confidence "no default"
        - Used in output layer for binary classification

        Note: We clip z to prevent overflow in exp() for very large/small values.
        """
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))  # Clip to prevent overflow

    def sigmoid_derivative(self, z: np.ndarray) -> np.ndarray:
        """
        Derivative of sigmoid for backpropagation.

        Formula: sigmoid(z) * (1 - sigmoid(z))
        Used to compute how much to adjust output layer weights.
        """
        s = self.sigmoid(z)
        return s * (1 - s)
    
    def forward_pass(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Perform forward propagation through the network.

        Purpose: Compute predictions by passing input data through all layers.

        Process:
        1. Start with input features (e.g., credit limit, age, payment history)
        2. For each layer:
           - Linear transformation: z = X * weights + biases
           - Non-linear activation: a = activation_function(z)
        3. Final layer outputs probability of default (0 to 1)

        Think of it as: Raw features → Hidden patterns → Risk score

        Args:
            X: Input data of shape (batch_size, input_features)

        Returns:
            activations: List of activations for each layer (what neurons output)
            z_values: List of pre-activation values (before applying activation function)
                     Saved for use in backpropagation
        """
        activations = [X]
        z_values = []
        
        for i in range(self.num_layers - 1):
            # Linear transformation
            z = np.dot(activations[-1], self.weights[i]) + self.biases[i]
            z_values.append(z)
            
            # Apply activation function
            if i < self.num_layers - 2:  # Hidden layers use ReLU
                a = self.relu(z)
            else:  # Output layer uses Sigmoid
                a = self.sigmoid(z)
            
            activations.append(a)
        
        return activations, z_values
    
    def backward_pass(self, X: np.ndarray, y: np.ndarray,
                     activations: List[np.ndarray],
                     z_values: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Perform backpropagation to compute gradients.

        Purpose: Calculate how much each weight contributed to prediction error,
                 so we know how to adjust them to improve accuracy.

        Process (working backwards through layers):
        1. Calculate output error: How wrong was our prediction?
        2. For each layer (from output to input):
           - Compute weight gradients: How much did these weights contribute to error?
           - Propagate error backwards: Pass error signal to previous layer
        3. Use chain rule from calculus to connect errors across layers

        Think of it as: "If this weight was slightly different, how much better
        would our prediction be?" This guides the learning process.

        Args:
            X: Input data
            y: True labels (actual defaults/non-defaults)
            activations: Activations from forward pass
            z_values: Pre-activation values from forward pass

        Returns:
            weight_gradients: How much to adjust each weight (direction & magnitude)
            bias_gradients: How much to adjust each bias
        """
        m = X.shape[0]  # Batch size
        weight_gradients = []
        bias_gradients = []
        
        # Output layer error
        delta = activations[-1] - y
        
        # Backpropagate through layers
        for i in range(self.num_layers - 2, -1, -1):
            # Compute gradients
            dw = np.dot(activations[i].T, delta) / m
            db = np.sum(delta, axis=0, keepdims=True) / m
            
            weight_gradients.insert(0, dw)
            bias_gradients.insert(0, db)
            
            # Propagate error to previous layer
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * self.relu_derivative(z_values[i - 1])
        
        return weight_gradients, bias_gradients
    
    def update_parameters(self, weight_gradients: List[np.ndarray], 
                         bias_gradients: List[np.ndarray]):
        """Update weights and biases using gradient descent"""
        for i in range(self.num_layers - 1):
            self.weights[i] -= self.learning_rate * weight_gradients[i]
            self.biases[i] -= self.learning_rate * bias_gradients[i]
    
    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute binary cross-entropy loss"""
        epsilon = 1e-15  # Prevent log(0)
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss
    
    def train(self, X: np.ndarray, y: np.ndarray, 
             epochs: int = 100, batch_size: int = 32, 
             validation_data: Tuple[np.ndarray, np.ndarray] = None,
             verbose: bool = True) -> dict:
        """
        Train the neural network.
        
        Args:
            X: Training data
            y: Training labels
            epochs: Number of training epochs
            batch_size: Size of mini-batches
            validation_data: Optional tuple of (X_val, y_val)
            verbose: Whether to print training progress
            
        Returns:
            history: Dictionary containing training history
        """
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(X.shape[0])
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            # Mini-batch training
            for i in range(0, X.shape[0], batch_size):
                X_batch = X_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]
                
                # Forward and backward pass
                activations, z_values = self.forward_pass(X_batch)
                weight_gradients, bias_gradients = self.backward_pass(
                    X_batch, y_batch, activations, z_values
                )
                self.update_parameters(weight_gradients, bias_gradients)
            
            # Compute metrics
            train_pred = self.predict_proba(X)
            train_loss = self.compute_loss(y, train_pred)
            train_acc = np.mean((train_pred > 0.5).astype(int) == y)
            
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            
            # Validation metrics
            if validation_data is not None:
                X_val, y_val = validation_data
                val_pred = self.predict_proba(X_val)
                val_loss = self.compute_loss(y_val, val_pred)
                val_acc = np.mean((val_pred > 0.5).astype(int) == y_val)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
                
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch + 1}/{epochs} - "
                          f"Loss: {train_loss:.4f}, Acc: {train_acc:.4f} - "
                          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch + 1}/{epochs} - "
                          f"Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        
        return history
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability for input data"""
        activations, _ = self.forward_pass(X)
        return activations[-1]
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict class labels for input data"""
        probabilities = self.predict_proba(X)
        return (probabilities > threshold).astype(int)
