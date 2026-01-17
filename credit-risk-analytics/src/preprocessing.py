"""
Data Preprocessing Module

This module handles all data preprocessing steps:
- Missing value imputation
- Feature engineering
- Encoding categorical variables
- Feature scaling

Author: Junior Data Scientist
Date: 2024
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder


class CreditDataPreprocessor:
    """
    Preprocessor for credit risk data.
    
    Handles missing values, creates new features, encodes categories,
    and scales numerical features.
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = None
        self.label_encoders = {}
        
    def handle_missing_values(self, df):
        """
        Fill missing values with median.
        
        Args:
            df: pandas DataFrame
            
        Returns:
            DataFrame with no missing values
        """
        df = df.copy()
        
        # Fill numerical missing values with median
        if 'person_emp_length' in df.columns:
            df['person_emp_length'].fillna(df['person_emp_length'].median(), inplace=True)
        
        if 'loan_int_rate' in df.columns:
            df['loan_int_rate'].fillna(df['loan_int_rate'].median(), inplace=True)
            
        return df
    
    def create_features(self, df):
        """
        Engineer new features from existing ones.
        
        Args:
            df: pandas DataFrame
            
        Returns:
            DataFrame with new features
        """
        df = df.copy()
        
        # Income to loan ratio
        df['income_to_loan_ratio'] = df['person_income'] / (df['loan_amnt'] + 1)
        
        # Age groups
        df['age_group'] = pd.cut(df['person_age'], 
                                  bins=[0, 30, 50, 100], 
                                  labels=['Young', 'Mid', 'Senior'])
        
        # High risk flag: previous default + high loan-to-income
        df['high_risk_flag'] = (
            (df['cb_person_default_on_file'] == 'Y') & 
            (df['loan_percent_income'] > 0.4)
        ).astype(int)
        
        return df
    
    def encode_categories(self, df):
        """
        Encode categorical variables.
        
        Uses label encoding for binary/ordinal and one-hot for nominal.
        
        Args:
            df: pandas DataFrame
            
        Returns:
            DataFrame with encoded categories
        """
        df = df.copy()
        
        # Label encode binary feature
        if 'cb_person_default_on_file' in df.columns:
            le = LabelEncoder()
            df['cb_person_default_on_file'] = le.fit_transform(df['cb_person_default_on_file'])
            self.label_encoders['cb_person_default_on_file'] = le
        
        # Map loan grade (ordinal)
        if 'loan_grade' in df.columns:
            grade_mapping = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
            df['loan_grade'] = df['loan_grade'].map(grade_mapping)
        
        # One-hot encode nominal features
        categorical_cols = ['person_home_ownership', 'loan_intent', 'age_group']
        existing_cols = [col for col in categorical_cols if col in df.columns]
        
        if existing_cols:
            df = pd.get_dummies(df, columns=existing_cols, drop_first=True)
        
        return df
    
    def fit_transform(self, df, target_col='loan_status'):
        """
        Fit preprocessor and transform data.
        
        Args:
            df: pandas DataFrame
            target_col: name of target column
            
        Returns:
            X_scaled, y
        """
        df = self.handle_missing_values(df)
        df = self.create_features(df)
        df = self.encode_categories(df)
        
        # Separate features and target
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y
    
    def transform(self, df):
        """
        Transform new data using fitted preprocessor.
        
        Args:
            df: pandas DataFrame
            
        Returns:
            X_scaled
        """
        df = self.handle_missing_values(df)
        df = self.create_features(df)
        df = self.encode_categories(df)
        
        # Ensure same columns as training
        # (one-hot encoding might create different columns)
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        
        # Keep only training columns in same order
        df = df[self.feature_names]
        
        # Scale
        X_scaled = self.scaler.transform(df)
        
        return X_scaled


def load_and_preprocess_data(file_path):
    """
    Convenience function to load and preprocess data.
    
    Args:
        file_path: path to CSV file
        
    Returns:
        X_scaled, y, preprocessor
    """
    df = pd.read_csv(file_path)
    preprocessor = CreditDataPreprocessor()
    X_scaled, y = preprocessor.fit_transform(df)
    
    return X_scaled, y, preprocessor
