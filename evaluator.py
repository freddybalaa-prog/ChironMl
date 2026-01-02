"""
ChironML Model Evaluator
Master's Thesis Implementation

Model evaluation utilities for anomaly detection models.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    matthews_corrcoef
)
import time


class ModelEvaluator:
    """
    Model evaluation class for anomaly detection models.
    """
    
    def __init__(self, config):
        """
        Initialize evaluator with configuration.
        
        Args:
            config (dict): Evaluation configuration
        """
        self.config = config
        self.metrics = config.get('metrics', [
            'accuracy', 'precision', 'recall', 'f1_score', 'roc_auc'
        ])
    
    def evaluate_model(self, model, features, labels, model_name="Model"):
        """
        Evaluate a trained model on the given features and labels.
        
        Args:
            model: Trained anomaly detection model
            features: Feature matrix (numpy array or pandas DataFrame)
            labels: True labels (numpy array)
            model_name (str): Name of the model for logging
            
        Returns:
            dict: Evaluation results including metrics and confusion matrix
        """
        start_time = time.time()
        
        # Get predictions
        if hasattr(model, 'predict'):
            predictions = model.predict(features)
        else:
            raise AttributeError(f"Model {model_name} does not have a predict method")
        
        # Get prediction probabilities if available
        if hasattr(model, 'predict_proba'):
            try:
                probabilities = model.predict_proba(features)
                if probabilities.shape[1] == 2:
                    probabilities = probabilities[:, 1]  # Use positive class probabilities
                else:
                    probabilities = probabilities.ravel()
            except:
                probabilities = None
        elif hasattr(model, 'decision_function'):
            try:
                probabilities = model.decision_function(features)
            except:
                probabilities = None
        else:
            probabilities = None
        
        prediction_time = time.time() - start_time
        
        # Calculate metrics
        results = {
            'model_name': model_name,
            'prediction_time': prediction_time,
            'classification_metrics': {},
            'confusion_matrix': confusion_matrix(labels, predictions).tolist(),
            'predictions': predictions.tolist() if hasattr(predictions, 'tolist') else predictions,
        }
        
        # Classification metrics
        if 'accuracy' in self.metrics:
            results['classification_metrics']['accuracy'] = accuracy_score(labels, predictions)
        
        if 'precision' in self.metrics:
            results['classification_metrics']['precision'] = precision_score(
                labels, predictions, average='binary', zero_division=0
            )
        
        if 'recall' in self.metrics:
            results['classification_metrics']['recall'] = recall_score(
                labels, predictions, average='binary', zero_division=0
            )
        
        if 'f1_score' in self.metrics:
            results['classification_metrics']['f1_score'] = f1_score(
                labels, predictions, average='binary', zero_division=0
            )
        
        if 'roc_auc' in self.metrics and probabilities is not None:
            try:
                results['classification_metrics']['roc_auc'] = roc_auc_score(labels, probabilities)
            except ValueError:
                # ROC AUC can fail if only one class is present
                results['classification_metrics']['roc_auc'] = 0.5
        
        if 'matthews_corrcoef' in self.metrics:
            results['classification_metrics']['matthews_corrcoef'] = matthews_corrcoef(labels, predictions)
        
        # False positive rate
        if 'false_positive_rate' in self.metrics:
            cm = confusion_matrix(labels, predictions)
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            results['classification_metrics']['false_positive_rate'] = fpr
        
        # Classification report
        results['classification_report'] = classification_report(
            labels, predictions, output_dict=True, zero_division=0
        )
        
        return results
    
    def compare_models(self, results_list, primary_metric='f1_score'):
        """
        Compare multiple model results and rank them.
        
        Args:
            results_list (list): List of evaluation results from evaluate_model
            primary_metric (str): Primary metric for ranking
            
        Returns:
            dict: Comparison results with rankings
        """
        comparison = {
            'models': [],
            'rankings': {},
            'best_model': None,
            'metric_comparison': {}
        }
        
        # Extract model performances
        for result in results_list:
            model_info = {
                'name': result['model_name'],
                'metrics': result['classification_metrics'],
                'prediction_time': result['prediction_time']
            }
            comparison['models'].append(model_info)
        
        # Rank models by primary metric
        if primary_metric in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']:
            # Higher is better
            ranked_models = sorted(
                comparison['models'], 
                key=lambda x: x['metrics'].get(primary_metric, 0), 
                reverse=True
            )
        elif primary_metric in ['false_positive_rate']:
            # Lower is better
            ranked_models = sorted(
                comparison['models'], 
                key=lambda x: x['metrics'].get(primary_metric, float('inf'))
            )
        else:
            ranked_models = comparison['models']
        
        comparison['rankings'][primary_metric] = [model['name'] for model in ranked_models]
        comparison['best_model'] = ranked_models[0]['name'] if ranked_models else None
        
        # Create metric comparison matrix
        all_metrics = set()
        for model in comparison['models']:
            all_metrics.update(model['metrics'].keys())
        
        for metric in all_metrics:
            comparison['metric_comparison'][metric] = {}
            for model in comparison['models']:
                comparison['metric_comparison'][metric][model['name']] = model['metrics'].get(metric, None)
        
        return comparison