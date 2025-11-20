"""
Utility Functions for Motor Failure Prediction Project

This module contains helper functions for visualization, metrics, and data processing.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from typing import Tuple, Optional, List
from datetime import datetime, timedelta


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         save_path: Optional[str] = None):
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Healthy', 'Faulty'],
                yticklabels=['Healthy', 'Faulty'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_roc_curve(y_true: np.ndarray, y_pred_proba: np.ndarray,
                   save_path: Optional[str] = None):
    
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                     y_pred_proba: Optional[np.ndarray] = None) -> dict:
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
    
    return metrics


def print_metrics(metrics: dict):
    
    print("\n" + "="*50)
    print("Model Evaluation Metrics")
    print("="*50)
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name.capitalize()}: {metric_value:.4f}")
    print("="*50 + "\n")


def plot_prediction_timeline(timestamps: List[datetime], 
                            predictions: np.ndarray,
                            true_labels: Optional[np.ndarray] = None,
                            failure_time: Optional[datetime] = None,
                            save_path: Optional[str] = None):
    
    plt.figure(figsize=(14, 6))
    
    # Plot predictions
    plt.plot(timestamps, predictions, label='Predicted Probability', 
             alpha=0.7, linewidth=2)
    
    # Plot true labels if provided
    if true_labels is not None:
        plt.scatter([ts for i, ts in enumerate(timestamps) if true_labels[i] == 1],
                   [predictions[i] for i in range(len(predictions)) if true_labels[i] == 1],
                   color='red', marker='x', s=100, label='Actual Failures', zorder=5)
    
    # Plot failure time if provided
    if failure_time:
        plt.axvline(x=failure_time, color='red', linestyle='--', 
                   linewidth=2, label='Failure Time', alpha=0.7)
    
    # Add threshold line
    plt.axhline(y=0.5, color='gray', linestyle='--', 
               linewidth=1, alpha=0.5, label='Threshold (0.5)')
    
    plt.xlabel('Time')
    plt.ylabel('Failure Probability')
    plt.title('Prediction Timeline: Motor Failure Probability Over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def calculate_lead_time(timestamps: List[datetime], 
                       predictions: np.ndarray,
                       failure_time: datetime,
                       threshold: float = 0.5) -> Optional[float]:
    
    above_threshold = np.where(predictions >= threshold)[0]
    
    if len(above_threshold) == 0:
        return None
    
    # Get timestamp of first prediction above threshold
    first_alert_time = timestamps[above_threshold[0]]
    
    # Calculate time difference
    time_diff = failure_time - first_alert_time
    lead_time_hours = time_diff.total_seconds() / 3600
    
    return max(0, lead_time_hours)  # Return 0 if negative (failure already happened)


def plot_training_history(history: dict, save_path: Optional[str] = None):
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot loss
    axes[0].plot(history['loss'], label='Training Loss')
    if 'val_loss' in history:
        axes[0].plot(history['val_loss'], label='Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Model Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot accuracy
    if 'accuracy' in history:
        axes[1].plot(history['accuracy'], label='Training Accuracy')
        if 'val_accuracy' in history:
            axes[1].plot(history['val_accuracy'], label='Validation Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Model Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_feature_distributions(features: np.ndarray, feature_names: Optional[List[str]] = None,
                               save_path: Optional[str] = None):
   
    num_features = features.shape[1]
    if feature_names is None:
        feature_names = [f'Feature {i+1}' for i in range(num_features)]
    
    # Create subplots
    cols = 4
    rows = (num_features + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4*rows))
    axes = axes.flatten() if num_features > 1 else [axes]
    
    for i in range(num_features):
        axes[i].hist(features[:, i], bins=50, alpha=0.7, edgecolor='black')
        axes[i].set_title(feature_names[i])
        axes[i].set_xlabel('Value')
        axes[i].set_ylabel('Frequency')
        axes[i].grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(num_features, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_signal_comparison(healthy_signal: np.ndarray, faulty_signal: np.ndarray,
                          sampling_rate: float = 20000,
                          save_path: Optional[str] = None):
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    # Time axis
    time_healthy = np.arange(len(healthy_signal)) / sampling_rate
    time_faulty = np.arange(len(faulty_signal)) / sampling_rate
    
    # Plot healthy signal
    axes[0].plot(time_healthy, healthy_signal, alpha=0.7)
    axes[0].set_title('Healthy Motor Signal')
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].grid(True, alpha=0.3)
    
    # Plot faulty signal
    axes[1].plot(time_faulty, faulty_signal, alpha=0.7, color='red')
    axes[1].set_title('Faulty Motor Signal')
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Amplitude')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def save_results(metrics: dict, filepath: str):
    
    with open(filepath, 'w') as f:
        f.write("Motor Failure Prediction - Evaluation Results\n")
        f.write("="*50 + "\n\n")
        for metric_name, metric_value in metrics.items():
            f.write(f"{metric_name.capitalize()}: {metric_value:.4f}\n")


if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Generate sample data
    y_true = np.random.randint(0, 2, 100)
    y_pred = np.random.randint(0, 2, 100)
    y_pred_proba = np.random.rand(100)
    
    # Test metrics
    metrics = calculate_metrics(y_true, y_pred, y_pred_proba)
    print_metrics(metrics)
    
    print("Utility functions tested successfully!")

