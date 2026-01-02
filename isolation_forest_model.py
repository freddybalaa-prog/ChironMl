"""
Isolation Forest Model for ChironML

Implementation of Isolation Forest for unsupervised anomaly detection in log data.
Designed for thesis-level academic rigor with comprehensive evaluation and explanation.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple, List
import logging
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV
import joblib
from pathlib import Path
import json
import time

from utils.config import ConfigManager


class IsolationForestAnomalyDetector:
    """
    Isolation Forest-based anomaly detector for log data.
    
    This implementation provides:
    - Unsupervised anomaly detection using isolation principles
    - Hyperparameter tuning via grid search
    - Comprehensive evaluation metrics
    - Thesis-ready documentation and reporting
    - Feature importance analysis
    """
    
    def __init__(self, config: ConfigManager):
        """
        Initialize Isolation Forest detector.
        
        Args:
            config: ConfigManager instance with model configuration
        """
        self.config = config
        self.model_config = config.baseline_models_config['isolation_forest']
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Initialize model
        self.model = None
        self.is_fitted = False
        
        # Training and evaluation metrics
        self.training_time = 0.0
        self.evaluation_metrics = {}
        self.feature_importance = {}
        
        # Model parameters for thesis documentation
        self.model_params = {}
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None, 
            feature_names: Optional[List[str]] = None) -> 'IsolationForestAnomalyDetector':
        """
        Train the Isolation Forest model.
        
        Args:
            X: Feature matrix for training
            y: Optional labels (not used in unsupervised training, but kept for evaluation)
            feature_names: Optional names for features (for interpretation)
            
        Returns:
            Self for method chaining
        """
        self.logger.info("Training Isolation Forest model...")
        
        start_time = time.time()
        
        # Initialize model with configuration parameters
        self.model = IsolationForest(
            n_estimators=self.model_config.get('n_estimators', 100),
            contamination=self.model_config.get('contamination', 0.1),
            random_state=self.model_config.get('random_state', 42),
            max_samples=self.model_config.get('max_samples', 1.0),
            n_jobs=-1  # Use all available cores
        )
        
        # Store model parameters for thesis documentation
        self.model_params = self.model.get_params()
        
        # Fit the model
        self.model.fit(X)
        self.is_fitted = True
        
        # Record training time
        self.training_time = time.time() - start_time
        
        # Store feature names for interpretation
        if feature_names is not None:
            self.feature_names = feature_names
        else:
            self.feature_names = [f'feature_{i}' for i in range(X.shape[1])]
        
        # Calculate feature importance based on isolation paths
        self._calculate_feature_importance(X)
        
        self.logger.info(f"Isolation Forest training completed in {self.training_time:.2f} seconds")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomalies using the trained model.
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            Binary predictions (1 for normal, -1 for anomaly)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get anomaly scores (decision function values).
        
        Args:
            X: Feature matrix for scoring
            
        Returns:
            Anomaly scores (lower values indicate more anomalous)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before computing scores")
        
        return self.model.decision_function(X)
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
        """
        Comprehensive evaluation of the model.
        
        Args:
            X: Feature matrix for evaluation
            y_true: True labels (1 for normal, 0 for anomaly)
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        self.logger.info("Evaluating Isolation Forest model...")
        
        # Get predictions and scores
        y_pred_raw = self.predict(X)
        scores = self.predict_proba(X)
        
        # Convert predictions to binary format (0 for anomaly, 1 for normal)
        y_pred = np.where(y_pred_raw == -1, 0, 1)
        
        # Ensure y_true is in correct format
        if np.all(np.isin(y_true, [-1, 1])):
            y_true = np.where(y_true == -1, 0, 1)
        
        # Calculate evaluation metrics
        metrics = {}
        
        # Basic classification metrics
        try:
            report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
            metrics.update({
                'accuracy': report['accuracy'],
                'precision': report['weighted avg']['precision'],
                'recall': report['weighted avg']['recall'],
                'f1_score': report['weighted avg']['f1-score']
            })
            
            # Per-class metrics
            if '0' in report:  # Anomaly class
                metrics.update({
                    'anomaly_precision': report['0']['precision'],
                    'anomaly_recall': report['0']['recall'],
                    'anomaly_f1': report['0']['f1-score']
                })
            
            if '1' in report:  # Normal class
                metrics.update({
                    'normal_precision': report['1']['precision'],
                    'normal_recall': report['1']['recall'],
                    'normal_f1': report['1']['f1-score']
                })
        
        except Exception as e:
            self.logger.warning(f"Failed to calculate classification metrics: {e}")
        
        # ROC-AUC score
        try:
            # Convert scores to probabilities (higher scores = more normal)
            scores_normalized = (scores - scores.min()) / (scores.max() - scores.min())
            roc_auc = roc_auc_score(y_true, scores_normalized)
            metrics['roc_auc'] = roc_auc
        except Exception as e:
            self.logger.warning(f"Failed to calculate ROC-AUC: {e}")
            metrics['roc_auc'] = 0.0
        
        # False positive rate
        try:
            cm = confusion_matrix(y_true, y_pred)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                metrics['false_positive_rate'] = fpr
                
                # Additional metrics
                metrics['true_positive_rate'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                metrics['true_negative_rate'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                
                # Store confusion matrix
                metrics['confusion_matrix'] = cm.tolist()
        except Exception as e:
            self.logger.warning(f"Failed to calculate confusion matrix metrics: {e}")
        
        # Model-specific metrics
        metrics.update({
            'contamination': self.model_params.get('contamination', 0.1),
            'n_estimators': self.model_params.get('n_estimators', 100),
            'training_time': self.training_time,
            'n_features': X.shape[1],
            'n_samples': X.shape[0]
        })
        
        self.evaluation_metrics = metrics
        
        self.logger.info("Isolation Forest evaluation completed")
        return metrics
    
    def _calculate_feature_importance(self, X: np.ndarray):
        """
        Calculate feature importance based on isolation paths.
        
        Args:
            X: Training data used to estimate feature importance
        """
        try:
            # Isolation Forest doesn't directly provide feature importance
            # We'll estimate it by measuring the impact of each feature on anomaly scores
            
            original_scores = self.model.decision_function(X)
            feature_importance = {}
            
            for i, feature_name in enumerate(self.feature_names):
                # Create a copy of X with feature i permuted
                X_permuted = X.copy()
                np.random.shuffle(X_permuted[:, i])
                
                # Calculate scores with permuted feature
                permuted_scores = self.model.decision_function(X_permuted)
                
                # Importance is the absolute difference in mean scores
                importance = np.abs(np.mean(original_scores) - np.mean(permuted_scores))
                feature_importance[feature_name] = importance
            
            # Normalize importance scores
            total_importance = sum(feature_importance.values())
            if total_importance > 0:
                self.feature_importance = {
                    name: importance / total_importance 
                    for name, importance in feature_importance.items()
                }
            else:
                # Uniform importance if calculation fails
                uniform_importance = 1.0 / len(self.feature_names)
                self.feature_importance = {
                    name: uniform_importance for name in self.feature_names
                }
            
        except Exception as e:
            self.logger.warning(f"Failed to calculate feature importance: {e}")
            # Fallback to uniform importance
            uniform_importance = 1.0 / len(self.feature_names)
            self.feature_importance = {
                name: uniform_importance for name in self.feature_names
            }
    
    def get_feature_importance(self, top_k: int = 10) -> Dict[str, float]:
        """
        Get top-k most important features.
        
        Args:
            top_k: Number of top features to return
            
        Returns:
            Dictionary of feature names and their importance scores
        """
        if not self.feature_importance:
            return {}
        
        # Sort features by importance
        sorted_features = sorted(
            self.feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return dict(sorted_features[:top_k])
    
    def hyperparameter_tuning(self, X: np.ndarray, y: Optional[np.ndarray] = None,
                            param_grid: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Perform hyperparameter tuning using grid search.
        
        Args:
            X: Training features
            y: Optional labels for evaluation (not used in fitting)
            param_grid: Custom parameter grid (optional)
            
        Returns:
            Best parameters and cross-validation results
        """
        self.logger.info("Starting hyperparameter tuning for Isolation Forest...")
        
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'contamination': [0.05, 0.1, 0.15, 0.2],
                'max_samples': [0.8, 1.0]
            }
        
        # Create base model
        base_model = IsolationForest(
            random_state=self.model_config.get('random_state', 42),
            n_jobs=-1
        )
        
        # Custom scoring function for unsupervised learning
        def isolation_scorer(estimator, X):
            # Score based on the isolation score distribution
            scores = estimator.decision_function(X)
            return -np.var(scores)  # Prefer higher variance in scores
        
        # Perform grid search
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            scoring=isolation_scorer,
            cv=3,  # 3-fold CV
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X)
        
        # Update model with best parameters
        self.model = grid_search.best_estimator_
        self.is_fitted = True
        self.model_params = self.model.get_params()
        
        results = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
        
        self.logger.info(f"Hyperparameter tuning completed. Best parameters: {grid_search.best_params_}")
        return results
    
    def save_model(self, output_path: str):
        """
        Save trained model and metadata.
        
        Args:
            output_path: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save the model
        joblib.dump(self.model, output_path)
        
        # Save metadata
        metadata = {
            'model_type': 'IsolationForest',
            'model_params': self.model_params,
            'training_time': self.training_time,
            'evaluation_metrics': self.evaluation_metrics,
            'feature_importance': self.feature_importance,
            'feature_names': self.feature_names,
            'thesis_info': {
                'model_class': 'Baseline',
                'algorithm': 'Isolation Forest',
                'learning_type': 'Unsupervised',
                'purpose': 'Log anomaly detection for cybersecurity'
            }
        }
        
        metadata_path = output_path.parent / f"{output_path.stem}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        self.logger.info(f"Model saved to {output_path}")
        self.logger.info(f"Metadata saved to {metadata_path}")
    
    def load_model(self, model_path: str):
        """
        Load trained model and metadata.
        
        Args:
            model_path: Path to the saved model
        """
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load the model
        self.model = joblib.load(model_path)
        self.is_fitted = True
        
        # Load metadata if available
        metadata_path = model_path.parent / f"{model_path.stem}_metadata.json"
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                
                self.model_params = metadata.get('model_params', {})
                self.training_time = metadata.get('training_time', 0.0)
                self.evaluation_metrics = metadata.get('evaluation_metrics', {})
                self.feature_importance = metadata.get('feature_importance', {})
                self.feature_names = metadata.get('feature_names', [])
                
                self.logger.info(f"Model and metadata loaded from {model_path}")
                
            except Exception as e:
                self.logger.warning(f"Failed to load metadata: {e}")
        else:
            self.logger.info(f"Model loaded from {model_path} (no metadata found)")
    
    def generate_model_report(self) -> str:
        """
        Generate comprehensive model report for thesis documentation.
        
        Returns:
            Formatted report string
        """
        report_lines = [
            "=== Isolation Forest Model Report ===",
            "",
            "=== Model Configuration ===",
            f"N Estimators: {self.model_params.get('n_estimators', 'N/A')}",
            f"Contamination: {self.model_params.get('contamination', 'N/A')}",
            f"Max Samples: {self.model_params.get('max_samples', 'N/A')}",
            f"Random State: {self.model_params.get('random_state', 'N/A')}",
            "",
            "=== Training Information ===",
            f"Training Time: {self.training_time:.2f} seconds",
            f"Features Used: {len(self.feature_names)}",
            "",
        ]
        
        if self.evaluation_metrics:
            report_lines.extend([
                "=== Evaluation Metrics ===",
                f"Accuracy: {self.evaluation_metrics.get('accuracy', 'N/A'):.4f}",
                f"Precision: {self.evaluation_metrics.get('precision', 'N/A'):.4f}",
                f"Recall: {self.evaluation_metrics.get('recall', 'N/A'):.4f}",
                f"F1-Score: {self.evaluation_metrics.get('f1_score', 'N/A'):.4f}",
                f"ROC-AUC: {self.evaluation_metrics.get('roc_auc', 'N/A'):.4f}",
                f"False Positive Rate: {self.evaluation_metrics.get('false_positive_rate', 'N/A'):.4f}",
                ""
            ])
        
        if self.feature_importance:
            top_features = self.get_feature_importance(5)
            report_lines.extend([
                "=== Top 5 Most Important Features ===",
            ])
            for i, (feature, importance) in enumerate(top_features.items(), 1):
                report_lines.append(f"{i}. {feature}: {importance:.4f}")
            report_lines.append("")
        
        report_lines.extend([
            "=== Algorithm Details ===",
            "- Isolation Forest uses isolation principles for anomaly detection",
            "- Unsupervised learning approach suitable for unlabeled log data",
            "- Efficient for high-dimensional data with linear time complexity",
            "- Contamination parameter controls expected anomaly proportion",
            "",
            "=== Thesis Integration ===",
            "- Serves as baseline model for comparative analysis",
            "- Demonstrates unsupervised anomaly detection capabilities",
            "- Feature importance provides interpretability insights",
            "- Training time and evaluation metrics support methodology discussion"
        ])
        
        return "\n".join(report_lines)