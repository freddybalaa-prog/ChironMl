"""
XAI Explainer for ChironML
Explainable AI using SHAP and LIME for all model types.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional, Tuple
import logging
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    
try:
    import lime
    from lime.lime_tabular import LimeTabularExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False

from pathlib import Path


class ModelExplainer:
    """
    Unified explainer for all ChironML models using SHAP and LIME.
    CPU-optimized for thesis implementation.
    """
    
    def __init__(self, model, feature_names: Optional[List[str]] = None):
        """
        Initialize explainer.
        
        Args:
            model: Trained model to explain
            feature_names: Names of input features
        """
        self.model = model
        self.feature_names = feature_names or []
        self.logger = logging.getLogger(__name__)
        
        # Initialize explainers
        self.shap_explainer = None
        self.lime_explainer = None
        
        # Check model type for appropriate explainer
        self.model_type = self._detect_model_type()
        
    def _detect_model_type(self):
        """Detect model type for appropriate explainer selection."""
        model_name = self.model.__class__.__name__
        
        if 'IsolationForest' in model_name:
            return 'tree'
        elif 'PCA' in model_name:
            return 'linear'
        elif 'LSTM' in model_name:
            return 'neural'
        elif 'DistilBERT' in model_name or 'GPT2' in model_name:
            return 'transformer'
        else:
            return 'unknown'
    
    def setup_shap_explainer(self, X_train: np.ndarray, max_samples: int = 100):
        """
        Setup SHAP explainer based on model type.
        
        Args:
            X_train: Training data for background distribution
            max_samples: Maximum samples to use for background
        """
        if not SHAP_AVAILABLE:
            self.logger.warning("SHAP not available. Install with: pip install shap")
            return False
        
        try:
            # Limit samples for CPU efficiency
            if len(X_train) > max_samples:
                indices = np.random.choice(len(X_train), max_samples, replace=False)
                background = X_train[indices]
            else:
                background = X_train
            
            if self.model_type == 'tree':
                # For tree-based models (Isolation Forest)
                self.shap_explainer = shap.Explainer(self.model.predict, background)
            elif self.model_type in ['linear', 'neural', 'transformer']:
                # For other models, use KernelExplainer (slower but works for all)
                self.shap_explainer = shap.KernelExplainer(self.model.predict, background)
            else:
                # Default to KernelExplainer
                self.shap_explainer = shap.KernelExplainer(self.model.predict, background)
            
            self.logger.info(f"SHAP explainer setup complete for {self.model_type} model")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to setup SHAP explainer: {e}")
            return False
    
    def setup_lime_explainer(self, X_train: np.ndarray, mode: str = 'classification'):
        """
        Setup LIME explainer.
        
        Args:
            X_train: Training data 
            mode: 'classification' or 'regression'
        """
        if not LIME_AVAILABLE:
            self.logger.warning("LIME not available. Install with: pip install lime")
            return False
        
        try:
            self.lime_explainer = LimeTabularExplainer(
                X_train,
                feature_names=self.feature_names or [f'feature_{i}' for i in range(X_train.shape[1])],
                class_names=['Normal', 'Anomaly'],
                mode=mode,
                discretize_continuous=True
            )
            
            self.logger.info("LIME explainer setup complete")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to setup LIME explainer: {e}")
            return False
    
    def explain_instance_shap(self, X_instance: np.ndarray, max_evals: int = 100) -> Optional[Dict]:
        """
        Explain single instance using SHAP.
        
        Args:
            X_instance: Single instance to explain
            max_evals: Maximum evaluations for explanation
            
        Returns:
            Dictionary with SHAP values and feature importance
        """
        if self.shap_explainer is None:
            self.logger.error("SHAP explainer not initialized")
            return None
        
        try:
            # Get SHAP values
            if hasattr(self.shap_explainer, 'shap_values'):
                shap_values = self.shap_explainer.shap_values(X_instance.reshape(1, -1))
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]  # Binary classification
            else:
                shap_values = self.shap_explainer(X_instance.reshape(1, -1), max_evals=max_evals)
                if hasattr(shap_values, 'values'):
                    shap_values = shap_values.values
            
            # Create explanation dictionary
            explanation = {
                'shap_values': shap_values.flatten(),
                'feature_importance': dict(zip(
                    self.feature_names or [f'feature_{i}' for i in range(len(shap_values.flatten()))],
                    np.abs(shap_values.flatten())
                )),
                'prediction': self.model.predict(X_instance.reshape(1, -1))[0]
            }
            
            return explanation
            
        except Exception as e:
            self.logger.error(f"SHAP explanation failed: {e}")
            return None
    
    def explain_instance_lime(self, X_instance: np.ndarray, num_features: int = 10) -> Optional[Dict]:
        """
        Explain single instance using LIME.
        
        Args:
            X_instance: Single instance to explain
            num_features: Number of features to show in explanation
            
        Returns:
            Dictionary with LIME explanation
        """
        if self.lime_explainer is None:
            self.logger.error("LIME explainer not initialized")
            return None
        
        try:
            # Get LIME explanation
            explanation = self.lime_explainer.explain_instance(
                X_instance, 
                self.model.predict_proba if hasattr(self.model, 'predict_proba') else self.model.predict,
                num_features=num_features
            )
            
            # Extract feature importance
            feature_importance = dict(explanation.as_list())
            
            return {
                'lime_explanation': explanation,
                'feature_importance': feature_importance,
                'prediction': self.model.predict(X_instance.reshape(1, -1))[0]
            }
            
        except Exception as e:
            self.logger.error(f"LIME explanation failed: {e}")
            return None
    
    def explain_global_shap(self, X_sample: np.ndarray, max_samples: int = 50, save_path: Optional[str] = None) -> Optional[Dict]:
        """
        Generate global SHAP explanations.
        
        Args:
            X_sample: Sample of data to explain
            max_samples: Maximum samples to use
            save_path: Path to save plots
            
        Returns:
            Global explanation results
        """
        if self.shap_explainer is None:
            self.logger.error("SHAP explainer not initialized")
            return None
        
        try:
            # Limit samples for efficiency
            if len(X_sample) > max_samples:
                indices = np.random.choice(len(X_sample), max_samples, replace=False)
                X_sample = X_sample[indices]
            
            # Get SHAP values for sample
            if hasattr(self.shap_explainer, 'shap_values'):
                shap_values = self.shap_explainer.shap_values(X_sample)
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]  # Binary classification
            else:
                shap_values = self.shap_explainer(X_sample)
                if hasattr(shap_values, 'values'):
                    shap_values = shap_values.values
            
            # Calculate global feature importance
            global_importance = np.mean(np.abs(shap_values), axis=0)
            
            # Create feature importance dictionary
            feature_importance = dict(zip(
                self.feature_names or [f'feature_{i}' for i in range(len(global_importance))],
                global_importance
            ))
            
            # Sort by importance
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            
            # Generate plots if matplotlib is available
            if save_path:
                try:
                    # Summary plot
                    plt.figure(figsize=(10, 8))
                    feature_names = [item[0] for item in sorted_features[:15]]
                    importance_values = [item[1] for item in sorted_features[:15]]
                    
                    plt.barh(range(len(feature_names)), importance_values)
                    plt.yticks(range(len(feature_names)), feature_names)
                    plt.xlabel('Mean |SHAP value|')
                    plt.title('Global Feature Importance (SHAP)')
                    plt.tight_layout()
                    plt.savefig(f"{save_path}_global_shap.png", dpi=300, bbox_inches='tight')
                    plt.close()
                    
                    self.logger.info(f"SHAP plots saved to {save_path}_global_shap.png")
                except Exception as plot_error:
                    self.logger.warning(f"Failed to save SHAP plots: {plot_error}")
            
            return {
                'global_importance': global_importance,
                'feature_importance': feature_importance,
                'sorted_features': sorted_features,
                'shap_values': shap_values
            }
            
        except Exception as e:
            self.logger.error(f"Global SHAP explanation failed: {e}")
            return None
    
    def generate_explanation_report(self, X_sample: np.ndarray, y_sample: np.ndarray, 
                                   save_path: str = "results/explanations") -> Dict:
        """
        Generate comprehensive explanation report.
        
        Args:
            X_sample: Sample data for explanation
            y_sample: True labels
            save_path: Directory to save reports
            
        Returns:
            Comprehensive explanation results
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        
        report = {
            'model_type': self.model_type,
            'model_name': self.model.__class__.__name__,
            'sample_size': len(X_sample),
            'explanations': {}
        }
        
        # Global SHAP analysis
        if SHAP_AVAILABLE and self.shap_explainer:
            self.logger.info("Generating global SHAP explanations...")
            shap_results = self.explain_global_shap(X_sample, save_path=f"{save_path}/shap")
            if shap_results:
                report['explanations']['shap'] = shap_results
        
        # Sample instance explanations (both SHAP and LIME)
        if len(X_sample) > 0:
            # Select a few representative instances
            n_instances = min(5, len(X_sample))
            instance_indices = np.random.choice(len(X_sample), n_instances, replace=False)
            
            report['explanations']['instances'] = {}
            
            for i, idx in enumerate(instance_indices):
                instance_explanations = {}
                
                # SHAP explanation for instance
                if SHAP_AVAILABLE and self.shap_explainer:
                    shap_inst = self.explain_instance_shap(X_sample[idx])
                    if shap_inst:
                        instance_explanations['shap'] = shap_inst
                
                # LIME explanation for instance
                if LIME_AVAILABLE and self.lime_explainer:
                    lime_inst = self.explain_instance_lime(X_sample[idx])
                    if lime_inst:
                        instance_explanations['lime'] = {
                            'feature_importance': lime_inst['feature_importance'],
                            'prediction': lime_inst['prediction']
                        }
                
                if instance_explanations:
                    report['explanations']['instances'][f'instance_{i}'] = instance_explanations
        
        # Save report
        import json
        with open(f"{save_path}/explanation_report.json", 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            def convert_numpy(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                return obj
            
            json.dump(report, f, indent=2, default=convert_numpy)
        
        self.logger.info(f"Explanation report saved to {save_path}/explanation_report.json")
        
        return report