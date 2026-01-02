"""
One-Class SVM Model for ChironML
Better alternative to PCA for anomaly detection.
"""

import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import logging
import time
from typing import Dict, Any, List, Optional
from utils.config import ConfigManager


class OneClassSVMAnomalyDetector:
    """
    One-Class SVM based anomaly detector for log data.
    Better alternative to PCA for anomaly detection.
    """
    
    def __init__(self, config: ConfigManager):
        """Initialize One-Class SVM detector."""
        self.config = config
        self.model_config = config.baseline_models_config.get('ocsvm', {})
        
        self.logger = logging.getLogger(__name__)
        
        # Model parameters from configuration
        self.nu = self.model_config.get('nu', 0.1)  # Fraction of outliers
        self.kernel = self.model_config.get('kernel', 'rbf')
        self.gamma = self.model_config.get('gamma', 'scale')
        
        # Initialize model and scaler
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.training_time = 0.0
        
    def fit(self, X, y=None):
        """Train the One-Class SVM model."""
        self.logger.info("Training One-Class SVM model...")
        
        start_time = time.time()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Initialize One-Class SVM
        self.model = OneClassSVM(
            nu=self.nu,
            kernel=self.kernel,
            gamma=self.gamma
        )
        
        # Fit model (unsupervised)
        self.model.fit(X_scaled)
        self.is_fitted = True
        
        self.training_time = time.time() - start_time
        self.logger.info(f"One-Class SVM training completed in {self.training_time:.2f}s")
        
        return self
    
    def predict(self, X):
        """Predict anomalies."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Get predictions (-1 for outliers, 1 for inliers)
        predictions = self.model.predict(X_scaled)
        
        # Convert to binary format (0 for normal, 1 for anomaly)
        # One-Class SVM: -1 = anomaly, 1 = normal
        binary_predictions = np.where(predictions == -1, 1, 0)
        
        return binary_predictions
    
    def decision_function(self, X):
        """Get anomaly scores."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before scoring")
        
        X_scaled = self.scaler.transform(X)
        return self.model.decision_function(X_scaled)