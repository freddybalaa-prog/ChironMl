"""
ChironML Result Visualizer
Master's Thesis Implementation

Visualization utilities for model results and performance analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path


class ResultVisualizer:
    """
    Visualization class for model results and performance analysis.
    """
    
    def __init__(self, output_dir='results/plots'):
        """
        Initialize visualizer.
        
        Args:
            output_dir (str): Directory to save plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_model_comparison(self, comparison_results, metric='f1_score', save_path=None):
        """
        Plot comparison of multiple models on a specific metric.
        
        Args:
            comparison_results (dict): Results from ModelEvaluator.compare_models
            metric (str): Metric to plot
            save_path (str, optional): Path to save plot
        """
        models = comparison_results['models']
        model_names = [model['name'] for model in models]
        metric_values = [model['metrics'].get(metric, 0) for model in models]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(model_names, metric_values)
        plt.title(f'Model Comparison: {metric.title()}')
        plt.ylabel(metric.title())
        plt.xlabel('Models')
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, metric_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.output_dir / f'model_comparison_{metric}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return save_path
    
    def plot_confusion_matrices(self, results_list, save_path=None):
        """
        Plot confusion matrices for multiple models.
        
        Args:
            results_list (list): List of evaluation results
            save_path (str, optional): Path to save plot
        """
        n_models = len(results_list)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        for i, result in enumerate(results_list):
            cm = np.array(result['confusion_matrix'])
            model_name = result['model_name']
            
            sns.heatmap(cm, annot=True, fmt='d', ax=axes[i],
                       cmap='Blues', cbar=True)
            axes[i].set_title(f'{model_name}\nConfusion Matrix')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.output_dir / 'confusion_matrices.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return save_path
    
    def plot_metrics_radar(self, comparison_results, save_path=None):
        """
        Plot radar chart comparing all models on all metrics.
        
        Args:
            comparison_results (dict): Results from ModelEvaluator.compare_models
            save_path (str, optional): Path to save plot
        """
        models = comparison_results['models']
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        # Filter metrics that exist in the data
        available_metrics = []
        for metric in metrics:
            if any(metric in model['metrics'] for model in models):
                available_metrics.append(metric)
        
        if not available_metrics:
            print("No compatible metrics found for radar plot")
            return None
        
        # Create angles for each metric
        angles = np.linspace(0, 2 * np.pi, len(available_metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        
        for model in models:
            values = [model['metrics'].get(metric, 0) for metric in available_metrics]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=model['name'])
            ax.fill(angles, values, alpha=0.25)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([m.title() for m in available_metrics])
        ax.set_ylim(0, 1)
        ax.set_title('Model Performance Comparison\n(Radar Chart)', y=1.08)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.output_dir / 'metrics_radar.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return save_path
    
    def plot_training_times(self, results_list, save_path=None):
        """
        Plot training/prediction times for models.
        
        Args:
            results_list (list): List of evaluation results
            save_path (str, optional): Path to save plot
        """
        model_names = [result['model_name'] for result in results_list]
        times = [result.get('prediction_time', 0) for result in results_list]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(model_names, times)
        plt.title('Model Prediction Times')
        plt.ylabel('Time (seconds)')
        plt.xlabel('Models')
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar, time_val in zip(bars, times):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{time_val:.2f}s', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.output_dir / 'prediction_times.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return save_path