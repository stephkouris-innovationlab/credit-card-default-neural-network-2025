"""
Neural Network Demonstration - Credit Card Default Prediction
Training a neural network to predict credit card payment defaults using real financial data.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import seaborn as sns
import os

from neural_network import NeuralNetwork


def load_credit_default_data(filepath: str = None):
    """
    Load and preprocess the Credit Card Default dataset.
    
    Dataset Info:
    - 30,000 credit card clients in Taiwan
    - 23 features including credit limit, payment history, bill amounts
    - Binary target: default payment next month (1=yes, 0=no)
    
    Download from: https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients
    Or Kaggle: https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset
    """
    
    if filepath and os.path.exists(filepath):
        # Load from provided file
        if filepath.endswith('.xls') or filepath.endswith('.xlsx'):
            df = pd.read_excel(filepath, header=1)  # Skip first row (metadata)
        else:
            df = pd.read_csv(filepath)
        
        print(f"   ✓ Loaded dataset from {filepath}")
    else:
        print("   ! Dataset file not found. Using synthetic credit default data...")
        print("   ! For real data, download from:")
        print("     https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset")
        return generate_synthetic_credit_data()
    
    # Column mapping (UCI format)
    if 'default payment next month' in df.columns:
        target_col = 'default payment next month'
    elif 'default.payment.next.month' in df.columns:
        target_col = 'default.payment.next.month'
    elif 'Y' in df.columns:
        target_col = 'Y'
    else:
        # Try to find the last column as target
        target_col = df.columns[-1]
    
    # Remove ID column if present
    if 'ID' in df.columns:
        df = df.drop('ID', axis=1)
    
    # Separate features and target
    y = df[target_col].values.reshape(-1, 1)
    X = df.drop(target_col, axis=1).values
    
    print(f"   ✓ Dataset shape: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"   ✓ Default rate: {y.mean():.2%}")
    
    return X, y


def generate_synthetic_credit_data(n_samples: int = 5000):
    """
    Generate synthetic credit card default data with realistic characteristics.
    Used as fallback if real dataset is not available.
    """
    np.random.seed(42)
    
    # Feature generation to mimic credit card data
    credit_limit = np.random.lognormal(11, 0.8, n_samples)  # Credit limit
    age = np.random.normal(35, 10, n_samples).clip(21, 75)  # Age
    bill_amt = np.random.lognormal(9, 1.2, n_samples) * (credit_limit / 100000)  # Bill amounts
    pay_amt = bill_amt * np.random.beta(2, 5, n_samples)  # Payment amounts
    
    # Payment delay history (0-3 months)
    pay_delay = np.random.poisson(0.3, (n_samples, 6))
    
    # Education and marriage (categorical)
    education = np.random.choice([1, 2, 3, 4], n_samples)
    marriage = np.random.choice([1, 2, 3], n_samples)
    sex = np.random.choice([1, 2], n_samples)
    
    # Stack features
    X = np.column_stack([
        credit_limit, age, education, marriage, sex,
        pay_delay,  # 6 features
        bill_amt, bill_amt * 0.9, bill_amt * 0.8,  # Bill amounts
        pay_amt, pay_amt * 1.1, pay_amt * 0.95  # Payment amounts
    ])
    
    # Generate target with realistic logic
    risk_score = (
        -0.3 * (credit_limit / 100000) +
        0.4 * pay_delay.mean(axis=1) +
        0.3 * (bill_amt / pay_amt).clip(0, 10) +
        np.random.normal(0, 0.5, n_samples)
    )
    
    y = (risk_score > np.percentile(risk_score, 78)).astype(int).reshape(-1, 1)
    
    print(f"   ✓ Generated synthetic dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"   ✓ Default rate: {y.mean():.2%}")
    
    return X, y


def plot_roc_curve(y_true, y_pred_proba):
    """Plot ROC curve for binary classification"""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = roc_auc_score(y_true, y_pred_proba)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(fpr, tpr, color='darkorange', lw=3.5,
            label=f'Neural Network Model (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2.5, linestyle='--',
            label='Random Classifier (AUC = 0.500)')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate\n(Proportion of Non-Defaults Incorrectly Flagged)',
                  fontsize=13, fontweight='bold', labelpad=10)
    ax.set_ylabel('True Positive Rate\n(Proportion of Defaults Successfully Caught)',
                  fontsize=13, fontweight='bold', labelpad=10)
    ax.set_title('ROC Curve - Credit Card Default Prediction',
                 fontsize=15, fontweight='bold', pad=15)
    ax.legend(loc="lower right", fontsize=12, frameon=True, shadow=True,
              fancybox=True, framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)

    plt.tight_layout()
    return fig


def plot_prediction_distribution(y_true, y_pred_proba):
    """Plot distribution of prediction probabilities"""
    fig, ax = plt.subplots(figsize=(12, 8))

    # Separate by actual class
    non_default = y_pred_proba[y_true.ravel() == 0]
    default = y_pred_proba[y_true.ravel() == 1]

    ax.hist(non_default, bins=50, alpha=0.75,
            label=f'Actually No Default (n={len(non_default):,})',
            color='forestgreen', edgecolor='darkgreen', linewidth=0.5)
    ax.hist(default, bins=50, alpha=0.75,
            label=f'Actually Default (n={len(default):,})',
            color='crimson', edgecolor='darkred', linewidth=0.5)

    ax.axvline(x=0.5, color='black', linestyle='--', linewidth=3,
               label='Decision Threshold (0.5)', zorder=5)

    ax.set_xlabel('Predicted Probability of Default\n(0.0 = Definitely Safe  →  1.0 = Definitely Will Default)',
                  fontsize=13, fontweight='bold', labelpad=10)
    ax.set_ylabel('Number of Customers', fontsize=13, fontweight='bold', labelpad=10)
    ax.set_title('Prediction Distribution by Actual Outcome',
                 fontsize=15, fontweight='bold', pad=15)
    ax.legend(fontsize=12, frameon=True, shadow=True, loc='upper center',
              fancybox=True, framealpha=0.95, ncol=3)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.7)

    plt.tight_layout()
    return fig


def plot_training_history(history):
    """Plot training and validation metrics"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss plot
    ax1.plot(epochs, history['train_loss'], label='Training Loss',
             linewidth=3, color='#1f77b4', marker='o', markersize=4, markevery=10)
    if history['val_loss']:
        ax1.plot(epochs, history['val_loss'], label='Validation Loss',
                linewidth=3, color='#ff7f0e', marker='s', markersize=4, markevery=10)
    ax1.set_xlabel('Epoch (Training Iteration)', fontsize=13, fontweight='bold', labelpad=10)
    ax1.set_ylabel('Binary Cross-Entropy Loss', fontsize=13, fontweight='bold', labelpad=10)
    ax1.set_title('Model Loss During Training',
                  fontsize=14, fontweight='bold', pad=12)
    ax1.legend(fontsize=12, frameon=True, shadow=True, loc='upper right',
               fancybox=True, framealpha=0.95)
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)

    # Accuracy plot
    ax2.plot(epochs, history['train_acc'], label='Training Accuracy',
             linewidth=3, color='#1f77b4', marker='o', markersize=4, markevery=10)
    if history['val_acc']:
        ax2.plot(epochs, history['val_acc'], label='Validation Accuracy',
                linewidth=3, color='#ff7f0e', marker='s', markersize=4, markevery=10)
    ax2.set_xlabel('Epoch (Training Iteration)', fontsize=13, fontweight='bold', labelpad=10)
    ax2.set_ylabel('Accuracy (Proportion Correct)', fontsize=13, fontweight='bold', labelpad=10)
    ax2.set_title('Model Accuracy During Training',
                  fontsize=14, fontweight='bold', pad=12)
    ax2.legend(fontsize=12, frameon=True, shadow=True, loc='lower right',
               fancybox=True, framealpha=0.95)
    ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)
    ax2.set_ylim([0.7, 0.88])  # Focus on relevant range

    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred):
    """Plot confusion matrix with clear labels"""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))

    # Create simple annotations with just counts
    annotations = np.array([[f'{count:,}'
                            for count in row_counts]
                           for row_counts in cm])

    # Create clean heatmap
    sns.heatmap(cm, annot=annotations, fmt='', cmap='Blues',
                xticklabels=['Predicted: No Default', 'Predicted: Default'],
                yticklabels=['Actual: No Default', 'Actual: Default'],
                cbar=False,
                linewidths=2, linecolor='gray',
                annot_kws={'fontsize': 18, 'fontweight': 'bold'},
                square=True, ax=ax)

    # Clean tick labels
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=14, rotation=0)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=14, rotation=0, va='center')

    ax.set_xlabel('Predicted Label', fontsize=15, fontweight='bold', labelpad=15)
    ax.set_ylabel('Actual Label', fontsize=15, fontweight='bold', labelpad=20)
    ax.set_title('Confusion Matrix',
                 fontsize=18, fontweight='bold', pad=20)

    # Adjust layout to prevent label cutoff
    plt.subplots_adjust(left=0.15, right=0.95, top=0.95, bottom=0.1)

    return fig


def main():
    """Main demonstration function"""
    print("=" * 70)
    print("Neural Network - Credit Card Default Prediction")
    print("=" * 70)
    
    # Load credit default data
    print("\n1. Loading Credit Card Default dataset...")

    # Check if UCI_Credit_Card.csv exists
    if os.path.exists('UCI_Credit_Card.csv'):
        X, y = load_credit_default_data('UCI_Credit_Card.csv')
    else:
        print("   UCI_Credit_Card.csv not found in current directory.")
        X, y = load_credit_default_data(None)  # Use synthetic data
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardize features (critical for neural networks!)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"   Training samples: {X_train.shape[0]}")
    print(f"   Testing samples: {X_test.shape[0]}")
    print(f"   Features: {X_train.shape[1]}")
    print(f"   Class distribution - Default: {y_train.mean():.2%}, Non-default: {(1-y_train.mean()):.2%}")
    
    # Initialize neural network
    print("\n2. Initializing Neural Network...")
    # Architecture: input_features -> 32 hidden -> 16 hidden -> 1 output
    input_size = X_train.shape[1]
    model = NeuralNetwork(
        layer_sizes=[input_size, 32, 16, 1],
        learning_rate=0.05
    )
    print(f"   Architecture: {' -> '.join(map(str, model.layer_sizes))}")

    # Train the model
    print("\n3. Training the model...")
    history = model.train(
        X_train, y_train,
        epochs=100,
        batch_size=64,
        validation_data=(X_test, y_test),
        verbose=True
    )
    
    # Evaluate the model
    print("\n4. Evaluating the model...")
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    y_test_proba = model.predict_proba(X_test)
    
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_auc = roc_auc_score(y_test, y_test_proba)
    
    print(f"\n   Training Accuracy: {train_accuracy:.4f}")
    print(f"   Testing Accuracy: {test_accuracy:.4f}")
    print(f"   Testing AUC-ROC: {test_auc:.4f}")
    
    print("\n   Classification Report (Test Set):")
    print(classification_report(y_test, y_test_pred, 
                                target_names=['No Default', 'Default']))
    
    # Calculate business metrics
    conf_matrix = confusion_matrix(y_test, y_test_pred)
    tn, fp, fn, tp = conf_matrix.ravel()
    
    print("\n   Business Metrics:")
    print(f"   • True Negatives (Correct non-default predictions): {tn}")
    print(f"   • False Positives (Incorrectly flagged as default): {fp}")
    print(f"   • False Negatives (Missed defaults - COSTLY!): {fn}")
    print(f"   • True Positives (Correctly identified defaults): {tp}")
    
    # Visualizations
    print("\n5. Generating visualizations...")
    
    # Plot ROC curve
    fig1 = plot_roc_curve(y_test, y_test_proba)
    fig1.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
    print("   ✓ ROC curve plot saved")

    # Plot training history
    fig2 = plot_training_history(history)
    fig2.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print("   ✓ Training history plot saved")

    # Plot confusion matrix
    fig3 = plot_confusion_matrix(y_test, y_test_pred)
    fig3.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("   ✓ Confusion matrix plot saved")

    # Plot prediction distribution
    fig4 = plot_prediction_distribution(y_test, y_test_proba)
    fig4.savefig('prediction_distribution.png', dpi=300, bbox_inches='tight')
    print("   ✓ Prediction distribution plot saved")
    
    print("\n" + "=" * 70)
    print("Demonstration complete!")
    print("\n💡 Business Insight:")
    print(f"The model can identify {tp}/{tp+fn} defaults ({tp/(tp+fn):.1%} recall)")
    print(f"while maintaining {tn/(tn+fp):.1%} accuracy on non-defaults.")
    print("=" * 70)
    
    plt.show()


if __name__ == "__main__":
    main()
