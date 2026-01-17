"""
Model Evaluation Module

Functions for evaluating model performance.

Author: Junior Data Scientist
Date: 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)


def evaluate_model(y_true, y_pred, y_pred_proba=None):
    """
    Calculate and print model evaluation metrics.
    
    Args:
        y_true: true labels
        y_pred: predicted labels
        y_pred_proba: predicted probabilities (optional)
        
    Returns:
        dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred)
    }
    
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
    
    # Print results
    print("=" * 50)
    print("MODEL EVALUATION RESULTS")
    print("=" * 50)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    if 'roc_auc' in metrics:
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print("=" * 50)
    
    return metrics


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    """
    Plot confusion matrix.
    
    Args:
        y_true: true labels
        y_pred: predicted labels
        title: plot title
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Predicted Repaid', 'Predicted Default'],
                yticklabels=['Actually Repaid', 'Actually Default'])
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.show()
    
    # Print breakdown
    tn, fp, fn, tp = cm.ravel()
    print(f"\nConfusion Matrix Breakdown:")
    print(f"True Negatives (correctly predicted repaid): {tn}")
    print(f"False Positives (incorrectly predicted default): {fp}")
    print(f"False Negatives (missed defaults): {fn} ← Costly!")
    print(f"True Positives (correctly caught defaults): {tp}")


def plot_roc_curve(y_true, y_pred_proba, title="ROC Curve"):
    """
    Plot ROC curve.
    
    Args:
        y_true: true labels
        y_pred_proba: predicted probabilities
        title: plot title
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'Model (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Guess')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def compare_models(models_dict, y_true):
    """
    Compare multiple models.
    
    Args:
        models_dict: dict with format {'model_name': {'pred': y_pred, 'proba': y_pred_proba}}
        y_true: true labels
        
    Returns:
        comparison DataFrame
    """
    results = []
    
    for model_name, preds in models_dict.items():
        y_pred = preds['pred']
        y_pred_proba = preds.get('proba', None)
        
        result = {
            'Model': model_name,
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision_score(y_true, y_pred),
            'Recall': recall_score(y_true, y_pred),
            'F1 Score': f1_score(y_true, y_pred)
        }
        
        if y_pred_proba is not None:
            result['ROC-AUC'] = roc_auc_score(y_true, y_pred_proba)
        
        results.append(result)
    
    comparison_df = pd.DataFrame(results)
    
    print("\nMODEL COMPARISON")
    print("=" * 70)
    print(comparison_df.to_string(index=False))
    print("=" * 70)
    
    return comparison_df


def print_classification_report(y_true, y_pred):
    """
    Print detailed classification report.
    
    Args:
        y_true: true labels
        y_pred: predicted labels
    """
    print("\nDETAILED CLASSIFICATION REPORT")
    print("=" * 50)
    print(classification_report(y_true, y_pred, 
                                target_names=['Repaid (0)', 'Default (1)']))


def explain_metrics():
    """
    Print explanation of evaluation metrics.
    """
    explanation = """
    
    UNDERSTANDING EVALUATION METRICS
    ================================
    
    ACCURACY: Overall correctness
    - What % of predictions were correct?
    - WARNING: Misleading for imbalanced data!
    
    PRECISION: Of predicted defaults, how many were correct?
    - High precision = fewer false alarms
    - Important for not rejecting good borrowers
    
    RECALL: Of actual defaults, how many did we catch?
    - High recall = catching more bad loans
    - Important for minimizing losses
    
    F1 SCORE: Balance between precision and recall
    - Harmonic mean of precision and recall
    - Good overall metric
    
    ROC-AUC: Overall ability to distinguish classes
    - 0.5 = random guessing
    - 1.0 = perfect classification
    - 0.7-0.8 is decent, 0.8-0.9 is good
    
    BUSINESS IMPACT:
    ----------------
    False Negatives (FN): Approved loans that defaulted → LOST MONEY
    False Positives (FP): Rejected good borrowers → LOST OPPORTUNITY
    
    In credit risk, FN is usually more costly!
    """
    print(explanation)
