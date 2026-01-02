"""
PCA-based Anomaly Detection Model for ChironML

Implementation of PCA reconstruction error-based anomaly detection for log data.
Uses dimensionality reduction and reconstruction error thresholding for unsupervised
anomaly detection. Designed for thesis-level academic rigor and reproducibility.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple, List
import logging
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV
import joblib
from pathlib import Path
import json
import time
import matplotlib.pyplot as plt
import seaborn as sns

from utils.config import ConfigManager


class PCAAnomalyDetector:
    """
    PCA reconstruction error-based anomaly detector for log data.
    
    This implementation provides:
    - Dimensionality reduction using Principal Component Analysis
    - Reconstruction error-based anomaly scoring
    - Automatic threshold selection via percentiles
    - Comprehensive evaluation metrics
    - Thesis-ready documentation and reporting
    - Feature importance through component analysis
    """
    
    def __init__(self, config: ConfigManager):
        """
        Initialize PCA anomaly detector.
        
        Args:
            config: ConfigManager instance with model configuration
        """
        self.config = config
        self.model_config = config.baseline_models_config['pca_anomaly']
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.pca = None
        self.scaler = None
        self.threshold = None
        self.is_fitted = False
        
        # Training and evaluation metrics
        self.training_time = 0.0
        self.evaluation_metrics = {}
        self.reconstruction_errors = None
        
        # Model parameters for thesis documentation
        self.model_params = {}
        
        # Feature analysis
        self.feature_names = []
        self.explained_variance_ratio = None
        self.components = None
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None, 
            feature_names: Optional[List[str]] = None) -> 'PCAAnomalyDetector':
        """
        Train the PCA anomaly detection model.
        
        Args:
            X: Feature matrix for training
            y: Optional labels (not used in unsupervised training, kept for compatibility)
            feature_names: Optional names for features (for interpretation)
            
        Returns:
            Self for method chaining
        """
        self.logger.info("Training PCA anomaly detection model...")
        
        start_time = time.time()
        
        # Store feature names
        if feature_names is not None:
            self.feature_names = feature_names
        else:
            self.feature_names = [f'feature_{i}' for i in range(X.shape[1])]
        
        # Scale features (critical for PCA)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Determine number of components
        n_components = self._determine_n_components(X_scaled)
        
        # Initialize and fit PCA
        self.pca = PCA(
            n_components=n_components,
            whiten=self.model_config.get('whiten', False),
            random_state=42
        )
        
        # Fit PCA and get reconstructions
        X_pca = self.pca.fit_transform(X_scaled)
        X_reconstructed = self.pca.inverse_transform(X_pca)
        
        # Calculate reconstruction errors
        self.reconstruction_errors = np.sum((X_scaled - X_reconstructed) ** 2, axis=1)
        
        # Set threshold based on percentile
        threshold_percentile = self.model_config.get('threshold_percentile', 95)
        self.threshold = np.percentile(self.reconstruction_errors, threshold_percentile)
        
        # Store model parameters
        self.model_params = {
            'n_components': self.pca.n_components_,
            'explained_variance_ratio': float(np.sum(self.pca.explained_variance_ratio_)),
            'threshold_percentile': threshold_percentile,
            'threshold_value': float(self.threshold),
            'whiten': self.model_config.get('whiten', False),
            'n_features': X.shape[1],
            'n_samples': X.shape[0]
        }
        
        # Store explained variance and components for analysis
        self.explained_variance_ratio = self.pca.explained_variance_ratio_
        self.components = self.pca.components_
        
        self.is_fitted = True
        self.training_time = time.time() - start_time
        
        self.logger.info(f"PCA training completed in {self.training_time:.2f} seconds")
        self.logger.info(f"Explained variance ratio: {self.model_params['explained_variance_ratio']:.4f}")
        self.logger.info(f"Anomaly threshold: {self.threshold:.4f}")
        
        return self
    
    def _determine_n_components(self, X_scaled: np.ndarray) -> int:
        """
        Determine optimal number of PCA components.
        
        Args:
            X_scaled: Scaled feature matrix
            
        Returns:
            Number of components to use
        """
        n_components_config = self.model_config.get('n_components', 0.95)
        
        if isinstance(n_components_config, float) and n_components_config <= 1.0:
            # Variance-based selection
            temp_pca = PCA()
            temp_pca.fit(X_scaled)
            
            cumsum_var = np.cumsum(temp_pca.explained_variance_ratio_)
            n_components = np.argmax(cumsum_var >= n_components_config) + 1
            
            self.logger.info(f"Selected {n_components} components for {n_components_config:.1%} variance")
            
        else:
            # Fixed number of components
            n_components = min(int(n_components_config), X_scaled.shape[1], X_scaled.shape[0])
            self.logger.info(f"Using fixed {n_components} components")
        
        return n_components
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomalies using reconstruction error threshold.
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            Binary predictions (1 for normal, 0 for anomaly)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        reconstruction_errors = self.predict_proba(X)
        
        # Convert to binary predictions (0 for anomaly, 1 for normal)
        predictions = np.where(reconstruction_errors > self.threshold, 0, 1)
        
        return predictions
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get anomaly scores (reconstruction errors).
        
        Args:
            X: Feature matrix for scoring
            
        Returns:
            Reconstruction error scores (higher values indicate more anomalous)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before computing scores")
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # PCA transform and reconstruct
        X_pca = self.pca.transform(X_scaled)
        X_reconstructed = self.pca.inverse_transform(X_pca)
        
        # Calculate reconstruction errors
        reconstruction_errors = np.sum((X_scaled - X_reconstructed) ** 2, axis=1)
        
        return reconstruction_errors
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
        """
        Comprehensive evaluation of the PCA model.
        
        Args:
            X: Feature matrix for evaluation
            y_true: True labels (1 for normal, 0 for anomaly)
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        self.logger.info("Evaluating PCA anomaly detection model...")
        
        # Get predictions and scores
        y_pred = self.predict(X)
        scores = self.predict_proba(X)
        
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
        
        # ROC-AUC score (using reconstruction error as score)
        try:
            roc_auc = roc_auc_score(y_true, scores)
            metrics['roc_auc'] = roc_auc
        except Exception as e:
            self.logger.warning(f"Failed to calculate ROC-AUC: {e}")
            metrics['roc_auc'] = 0.0
        
        # False positive rate and confusion matrix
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
        
        # PCA-specific metrics
        metrics.update({
            'n_components': self.model_params.get('n_components', 0),
            'explained_variance_ratio': self.model_params.get('explained_variance_ratio', 0),
            'threshold': self.model_params.get('threshold_value', 0),
            'training_time': self.training_time,
            'mean_reconstruction_error': float(np.mean(scores)),
            'std_reconstruction_error': float(np.std(scores))
        })
        
        self.evaluation_metrics = metrics
        
        self.logger.info("PCA evaluation completed")
        return metrics
    
    def get_component_importance(self, top_k: int = 10) -> Dict[str, float]:
        """
        Get feature importance based on PCA component loadings.
        
        Args:
            top_k: Number of top features to return
            
        Returns:
            Dictionary of feature names and their importance scores
        """
        if not self.is_fitted or self.components is None:
            return {}
        
        # Calculate feature importance as sum of absolute loadings weighted by variance
        feature_importance = {}
        
        for i, feature_name in enumerate(self.feature_names):
            importance = 0
            for j in range(len(self.explained_variance_ratio)):
                # Weight by explained variance ratio of each component
                importance += abs(self.components[j, i]) * self.explained_variance_ratio[j]
            
            feature_importance[feature_name] = importance
        
        # Normalize importance scores
        total_importance = sum(feature_importance.values())
        if total_importance > 0:
            feature_importance = {
                name: importance / total_importance
                for name, importance in feature_importance.items()
            }
        
        # Sort by importance
        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return dict(sorted_features[:top_k])
    
    def plot_components(self, n_components: int = 5, output_dir: str = "results/plots"):
        """
        Plot PCA components for visualization and analysis.
        
        Args:
            n_components: Number of components to plot
            output_dir: Directory to save plots
        """
        if not self.is_fitted:
            self.logger.warning("Model must be fitted before plotting")
            return
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot explained variance
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(range(1, len(self.explained_variance_ratio) + 1), 
                self.explained_variance_ratio, 'bo-')
        plt.xlabel('Principal Component')
        plt.ylabel('Explained Variance Ratio')
        plt.title('Explained Variance by Component')
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        cumsum_var = np.cumsum(self.explained_variance_ratio)
        plt.plot(range(1, len(cumsum_var) + 1), cumsum_var, 'ro-')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Explained Variance')
        plt.title('Cumulative Explained Variance')
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(output_dir / "pca_explained_variance.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot reconstruction error distribution
        if self.reconstruction_errors is not None:
            plt.figure(figsize=(10, 6))
            plt.hist(self.reconstruction_errors, bins=50, alpha=0.7, edgecolor='black')
            plt.axvline(self.threshold, color='red', linestyle='--', 
                       label=f'Threshold = {self.threshold:.3f}')
            plt.xlabel('Reconstruction Error')
            plt.ylabel('Frequency')
            plt.title('Distribution of Reconstruction Errors')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(output_dir / "pca_reconstruction_errors.png", dpi=300, bbox_inches='tight')
            plt.close()
        
        self.logger.info(f"PCA visualizations saved to {output_dir}")
    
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
        
        # Save the model components
        model_data = {
            'pca': self.pca,
            'scaler': self.scaler,
            'threshold': self.threshold
        }
        
        joblib.dump(model_data, output_path)
        
        # Save metadata
        metadata = {
            'model_type': 'PCA_AnomalyDetection',
            'model_params': self.model_params,
            'training_time': self.training_time,
            'evaluation_metrics': self.evaluation_metrics,
            'feature_names': self.feature_names,
            'explained_variance_ratio': self.explained_variance_ratio.tolist() if self.explained_variance_ratio is not None else None,
            'thesis_info': {
                'model_class': 'Baseline',
                'algorithm': 'PCA Reconstruction Error',
                'learning_type': 'Unsupervised',
                'purpose': 'Log anomaly detection via dimensionality reduction'
            }
        }
        
        metadata_path = output_path.parent / f"{output_path.stem}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        self.logger.info(f"PCA model saved to {output_path}")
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
        model_data = joblib.load(model_path)
        self.pca = model_data['pca']
        self.scaler = model_data['scaler']
        self.threshold = model_data['threshold']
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
                self.feature_names = metadata.get('feature_names', [])
                
                explained_var = metadata.get('explained_variance_ratio')
                if explained_var is not None:
                    self.explained_variance_ratio = np.array(explained_var)
                
                self.logger.info(f"PCA model and metadata loaded from {model_path}")
                
            except Exception as e:
                self.logger.warning(f"Failed to load metadata: {e}")
        else:
            self.logger.info(f"PCA model loaded from {model_path} (no metadata found)")
    
    def generate_model_report(self) -> str:
        """
        Generate comprehensive model report for thesis documentation.
        
        Returns:
            Formatted report string
        """
        report_lines = [
            "=== PCA Anomaly Detection Model Report ===",
            "",
            "=== Model Configuration ===",
            f"N Components: {self.model_params.get('n_components', 'N/A')}",
            f"Explained Variance Ratio: {self.model_params.get('explained_variance_ratio', 0):.4f}",
            f"Threshold Percentile: {self.model_params.get('threshold_percentile', 'N/A')}%",
            f"Threshold Value: {self.model_params.get('threshold_value', 0):.6f}",
            f"Whiten: {self.model_params.get('whiten', 'N/A')}",
            "",
            "=== Training Information ===",
            f"Training Time: {self.training_time:.2f} seconds",
            f"Features Used: {len(self.feature_names)}",
            f"Training Samples: {self.model_params.get('n_samples', 'N/A'):,}",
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
                "",
                "=== Reconstruction Error Statistics ===",
                f"Mean Reconstruction Error: {self.evaluation_metrics.get('mean_reconstruction_error', 'N/A'):.6f}",
                f"Std Reconstruction Error: {self.evaluation_metrics.get('std_reconstruction_error', 'N/A'):.6f}",
                ""
            ])
        
        # Top contributing features
        top_features = self.get_component_importance(5)
        if top_features:
            report_lines.extend([
                "=== Top 5 Most Important Features (Component Analysis) ===",
            ])
            for i, (feature, importance) in enumerate(top_features.items(), 1):
                report_lines.append(f"{i}. {feature}: {importance:.4f}")
            report_lines.append("")
        
        report_lines.extend([
            "=== Algorithm Details ===",
            "- PCA reduces dimensionality while preserving maximum variance",
            "- Anomalies detected via high reconstruction error",
            "- Unsupervised approach suitable for unlabeled data",
            "- Linear transformation assumes Gaussian-like data distribution",
            "- Threshold set via percentile of training reconstruction errors",
            "",
            "=== Thesis Integration ===",
            "- Serves as baseline for dimensionality reduction approaches",
            "- Demonstrates linear manifold learning for anomaly detection", 
            "- Component analysis provides feature importance insights",
            "- Reconstruction errors offer interpretable anomaly scores",
            "- Training efficiency suitable for large-scale log analysis"
        ])
        
        return "\n".join(report_lines)