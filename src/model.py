"""
Model Training Module

Contains functions for training and managing credit risk models.

Author: Junior Data Scientist
Date: 2024
"""

import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


class CreditRiskModel:
    """
    Wrapper class for credit risk prediction models.
    """
    
    def __init__(self, model_type='random_forest'):
        """
        Initialize model.
        
        Args:
            model_type: 'logistic_regression' or 'random_forest'
        """
        self.model_type = model_type
        
        if model_type == 'logistic_regression':
            self.model = LogisticRegression(
                random_state=42, 
                max_iter=1000, 
                class_weight='balanced'
            )
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            )
        else:
            raise ValueError("model_type must be 'logistic_regression' or 'random_forest'")
    
    def train(self, X_train, y_train):
        """
        Train the model.
        
        Args:
            X_train: training features
            y_train: training labels
        """
        self.model.fit(X_train, y_train)
        print(f"✓ {self.model_type} trained successfully!")
    
    def predict(self, X):
        """
        Make predictions.
        
        Args:
            X: feature matrix
            
        Returns:
            predictions (0 or 1)
        """
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        
        Args:
            X: feature matrix
            
        Returns:
            probability of default (class 1)
        """
        return self.model.predict_proba(X)[:, 1]
    
    def get_feature_importance(self, feature_names):
        """
        Get feature importance (only for tree-based models).
        
        Args:
            feature_names: list of feature names
            
        Returns:
            DataFrame with features and their importance
        """
        if self.model_type == 'random_forest':
            import pandas as pd
            importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': self.model.feature_importances_
            }).sort_values('Importance', ascending=False)
            return importance
        else:
            print("Feature importance only available for tree-based models")
            return None
    
    def save(self, file_path):
        """
        Save model to file.
        
        Args:
            file_path: path to save pickle file
        """
        with open(file_path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"✓ Model saved to {file_path}")
    
    def load(self, file_path):
        """
        Load model from file.
        
        Args:
            file_path: path to pickle file
        """
        with open(file_path, 'rb') as f:
            self.model = pickle.load(f)
        print(f"✓ Model loaded from {file_path}")


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into train and test sets with stratification.
    
    Args:
        X: feature matrix
        y: target vector
        test_size: proportion of test set
        random_state: random seed
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Important for imbalanced data!
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test


def get_risk_category(probability):
    """
    Convert probability to risk category.
    
    Args:
        probability: default probability (0-1)
        
    Returns:
        risk category string
    """
    if probability < 0.3:
        return "Low Risk"
    elif probability < 0.6:
        return "Medium Risk"
    else:
        return "High Risk"
