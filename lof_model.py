"""
Local Outlier Factor Model for ChironML
Another excellent alternative to PCA for anomaly detection.
"""

import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
import logging
import time
from typing import Dict, Any, List, Optional
from utils.config import ConfigManager


class LOFAnomalyDetector:
    """
    Local Outlier Factor based anomaly detector for log data.
    Excellent alternative to PCA for anomaly detection.
    """
    
    def __init__(self, config: ConfigManager):
        """Initialize LOF detector."""
        self.config = config
        self.model_config = config.baseline_models_config.get('lof', {})
        
        self.logger = logging.getLogger(__name__)
        
        # Model parameters from configuration
        self.n_neighbors = self.model_config.get('n_neighbors', 20)
        self.contamination = self.model_config.get('contamination', 0.1)
        
        # Initialize model and scaler
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.training_time = 0.0
        self.training_data = None
        
    def fit(self, X, y=None):
        """Train the LOF model."""
        self.logger.info("Training Local Outlier Factor model...")
        
        start_time = time.time()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Initialize LOF
        self.model = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            contamination=self.contamination,
            novelty=True  # Enable prediction on new data
        )
        
        # Fit model
        self.model.fit(X_scaled)
        self.training_data = X_scaled  # Store for potential use
        self.is_fitted = True
        
        self.training_time = time.time() - start_time
        self.logger.info(f"LOF training completed in {self.training_time:.2f}s")
        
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
        # LOF: -1 = anomaly, 1 = normal
        binary_predictions = np.where(predictions == -1, 1, 0)
        
        return binary_predictions
    
    def decision_function(self, X):
        """Get anomaly scores."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before scoring")
        
        X_scaled = self.scaler.transform(X)
        return self.model.decision_function(X_scaled)