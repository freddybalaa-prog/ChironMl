"""
LSTM-based Binary Classification Model for ChironML

Implementation of LSTM neural network for supervised binary classification of log anomalies.
Uses sequence modeling to capture temporal patterns in log data for anomaly detection.
Designed for thesis-level academic rigor and reproducibility.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple, List, Union
import logging
import time
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from utils.config import ConfigManager


class LSTMClassifier(nn.Module):
    """
    LSTM neural network for binary classification of log anomalies.
    """
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, 
                 dropout: float = 0.2, bidirectional: bool = False):
        """
        Initialize LSTM classifier.
        
        Args:
            input_size: Number of input features
            hidden_size: Hidden layer size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            bidirectional: Whether to use bidirectional LSTM
        """
        super(LSTMClassifier, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Output layer
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights."""
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_length, input_size)
            
        Returns:
            Output predictions
        """
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use the last output for classification
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            output = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        else:
            output = hidden[-1, :, :]
        
        # Final classification
        predictions = self.fc(output)
        
        return predictions.squeeze()


class LSTMAnomalyDetector:
    """
    LSTM-based supervised binary classifier for log anomaly detection.
    
    This implementation provides:
    - Supervised learning using labeled log sequences
    - LSTM neural network for temporal pattern recognition
    - Binary classification (normal vs anomaly)
    - Comprehensive training and evaluation
    - Thesis-ready documentation and reporting
    """
    
    def __init__(self, config: ConfigManager):
        """
        Initialize LSTM anomaly detector.
        
        Args:
            config: ConfigManager instance with model configuration
        """
        self.config = config
        self.model_config = config.baseline_models_config['lstm_anomaly']
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Model components
        self.model = None
        self.scaler = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_fitted = False
        
        # Training history
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
        
        # Training and evaluation metrics
        self.training_time = 0.0
        self.evaluation_metrics = {}
        
        # Model parameters for thesis documentation
        self.model_params = {}
        
        # Feature analysis
        self.feature_names = []
        
        self.logger.info(f"Using device: {self.device}")
    
    def _create_sequences(self, X: np.ndarray, y: np.ndarray, 
                         sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences from feature data for LSTM training.
        
        Args:
            X: Feature matrix
            y: Labels
            sequence_length: Length of sequences to create
            
        Returns:
            Tuple of (sequence_features, sequence_labels)
        """
        sequences = []
        labels = []
        
        for i in range(len(X) - sequence_length + 1):
            # Create sequence of features
            seq = X[i:i + sequence_length]
            # Use the label of the last item in the sequence
            label = y[i + sequence_length - 1]
            
            sequences.append(seq)
            labels.append(label)
        
        return np.array(sequences), np.array(labels)
    
    def fit(self, X: np.ndarray, y: np.ndarray, X_val: Optional[np.ndarray] = None, 
            y_val: Optional[np.ndarray] = None, feature_names: Optional[List[str]] = None) -> 'LSTMAnomalyDetector':
        """
        Train the LSTM model.
        
        Args:
            X: Training feature matrix
            y: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            feature_names: Optional names for features
            
        Returns:
            Self for method chaining
        """
        self.logger.info("Training LSTM anomaly detection model...")
        
        start_time = time.time()
        
        # Store feature names
        if feature_names is not None:
            self.feature_names = feature_names
        else:
            self.feature_names = [f'feature_{i}' for i in range(X.shape[1])]
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
        
        # Get sequence length from config
        sequence_length = self.model_config.get('sequence_length', 50)
        
        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled, y, sequence_length)
        
        if X_val is not None:
            X_val_seq, y_val_seq = self._create_sequences(X_val_scaled, y_val, sequence_length)
        else:
            # Use a portion of training data for validation
            val_split = 0.2
            val_size = int(len(X_seq) * val_split)
            
            X_val_seq = X_seq[-val_size:]
            y_val_seq = y_seq[-val_size:]
            X_seq = X_seq[:-val_size]
            y_seq = y_seq[:-val_size]
        
        self.logger.info(f"Created {len(X_seq)} training sequences and {len(X_val_seq)} validation sequences")
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_seq)
        y_train_tensor = torch.FloatTensor(y_seq)
        X_val_tensor = torch.FloatTensor(X_val_seq)
        y_val_tensor = torch.FloatTensor(y_val_seq)
        
        # Create data loaders
        batch_size = self.model_config.get('batch_size', 32)
        
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Initialize model
        self.model = LSTMClassifier(
            input_size=X.shape[1],
            hidden_size=self.model_config.get('hidden_size', 128),
            num_layers=self.model_config.get('num_layers', 2),
            dropout=self.model_config.get('dropout', 0.2),
            bidirectional=self.model_config.get('bidirectional', False)
        ).to(self.device)
        
        # Store model parameters
        self.model_params = {
            'input_size': X.shape[1],
            'hidden_size': self.model_config.get('hidden_size', 128),
            'num_layers': self.model_config.get('num_layers', 2),
            'dropout': self.model_config.get('dropout', 0.2),
            'bidirectional': self.model_config.get('bidirectional', False),
            'sequence_length': sequence_length,
            'batch_size': batch_size,
            'n_features': X.shape[1],
            'n_training_sequences': len(X_seq),
            'n_validation_sequences': len(X_val_seq)
        }
        
        # Setup training
        criterion = nn.BCELoss()
        optimizer = optim.Adam(
            self.model.parameters(), 
            lr=self.model_config.get('learning_rate', 0.001),
            weight_decay=1e-5
        )
        
        # Training loop
        epochs = self.model_config.get('epochs', 50)
        best_val_loss = float('inf')
        patience = 10
        patience_counter = 0
        
        self.logger.info(f"Starting training for {epochs} epochs...")
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                
                # Calculate accuracy
                predicted = (outputs > 0.5).float()
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    
                    val_loss += loss.item()
                    
                    predicted = (outputs > 0.5).float()
                    val_total += batch_y.size(0)
                    val_correct += (predicted == batch_y).sum().item()
            
            # Calculate averages
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            train_acc = train_correct / train_total
            val_acc = val_correct / val_total
            
            # Store history
            self.training_history['train_loss'].append(avg_train_loss)
            self.training_history['val_loss'].append(avg_val_loss)
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_acc'].append(val_acc)
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # Save best model state
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                self.logger.info(
                    f'Epoch [{epoch+1}/{epochs}] - '
                    f'Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, '
                    f'Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}'
                )
            
            if patience_counter >= patience:
                self.logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        # Load best model
        if 'best_model_state' in locals():
            self.model.load_state_dict(best_model_state)
        
        self.is_fitted = True
        self.training_time = time.time() - start_time
        
        self.logger.info(f"LSTM training completed in {self.training_time:.2f} seconds")
        self.logger.info(f"Best validation loss: {best_val_loss:.4f}")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict binary labels.
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            Binary predictions (0 for anomaly, 1 for normal)
        """
        probabilities = self.predict_proba(X)
        return (probabilities > 0.5).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            Probability scores for normal class
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        self.model.eval()
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Create sequences
        sequence_length = self.model_params['sequence_length']
        X_seq, _ = self._create_sequences(X_scaled, np.zeros(len(X)), sequence_length)
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X_seq).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probabilities = outputs.cpu().numpy()
        
        return probabilities
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
        """
        Comprehensive evaluation of the LSTM model.
        
        Args:
            X: Feature matrix for evaluation
            y_true: True labels
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        self.logger.info("Evaluating LSTM model...")
        
        # Get predictions and probabilities
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)
        
        # Ensure same length (sequences reduce the length)
        sequence_length = self.model_params['sequence_length']
        y_true_seq = y_true[sequence_length-1:]  # Align with sequences
        
        # Calculate evaluation metrics
        metrics = {}
        
        # Basic classification metrics
        try:
            report = classification_report(y_true_seq, y_pred, output_dict=True, zero_division=0)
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
            roc_auc = roc_auc_score(y_true_seq, y_proba)
            metrics['roc_auc'] = roc_auc
        except Exception as e:
            self.logger.warning(f"Failed to calculate ROC-AUC: {e}")
            metrics['roc_auc'] = 0.0
        
        # Confusion matrix and related metrics
        try:
            cm = confusion_matrix(y_true_seq, y_pred)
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
        
        # LSTM-specific metrics
        metrics.update({
            'training_time': self.training_time,
            'sequence_length': self.model_params['sequence_length'],
            'hidden_size': self.model_params['hidden_size'],
            'num_layers': self.model_params['num_layers'],
            'final_train_loss': self.training_history['train_loss'][-1] if self.training_history['train_loss'] else 0,
            'final_val_loss': self.training_history['val_loss'][-1] if self.training_history['val_loss'] else 0,
            'final_train_acc': self.training_history['train_acc'][-1] if self.training_history['train_acc'] else 0,
            'final_val_acc': self.training_history['val_acc'][-1] if self.training_history['val_acc'] else 0
        })
        
        self.evaluation_metrics = metrics
        
        self.logger.info("LSTM evaluation completed")
        return metrics
    
    def plot_training_history(self, output_dir: str = "results/plots"):
        """
        Plot training history for analysis.
        
        Args:
            output_dir: Directory to save plots
        """
        if not self.training_history['train_loss']:
            self.logger.warning("No training history available")
            return
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot loss
        epochs = range(1, len(self.training_history['train_loss']) + 1)
        ax1.plot(epochs, self.training_history['train_loss'], 'b-', label='Training Loss')
        ax1.plot(epochs, self.training_history['val_loss'], 'r-', label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot accuracy
        ax2.plot(epochs, self.training_history['train_acc'], 'b-', label='Training Accuracy')
        ax2.plot(epochs, self.training_history['val_acc'], 'r-', label='Validation Accuracy')
        ax2.set_title('Model Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(output_dir / "lstm_training_history.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Training history plot saved to {output_dir}")
    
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
        
        # Save model state dict and other components
        model_data = {
            'model_state_dict': self.model.state_dict(),
            'model_params': self.model_params,
            'scaler': self.scaler,
            'training_history': self.training_history
        }
        
        torch.save(model_data, output_path)
        
        # Save metadata
        metadata = {
            'model_type': 'LSTM_BinaryClassifier',
            'model_params': self.model_params,
            'training_time': self.training_time,
            'evaluation_metrics': self.evaluation_metrics,
            'feature_names': self.feature_names,
            'training_history': self.training_history,
            'thesis_info': {
                'model_class': 'Baseline',
                'algorithm': 'LSTM Neural Network',
                'learning_type': 'Supervised',
                'purpose': 'Binary classification for log anomaly detection'
            }
        }
        
        metadata_path = output_path.parent / f"{output_path.stem}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        self.logger.info(f"LSTM model saved to {output_path}")
        self.logger.info(f"Metadata saved to {metadata_path}")
    
    def generate_model_report(self) -> str:
        """
        Generate comprehensive model report for thesis documentation.
        
        Returns:
            Formatted report string
        """
        report_lines = [
            "=== LSTM Binary Classification Model Report ===",
            "",
            "=== Model Architecture ===",
            f"Input Size: {self.model_params.get('input_size', 'N/A')}",
            f"Hidden Size: {self.model_params.get('hidden_size', 'N/A')}",
            f"Number of Layers: {self.model_params.get('num_layers', 'N/A')}",
            f"Dropout Rate: {self.model_params.get('dropout', 'N/A')}",
            f"Bidirectional: {self.model_params.get('bidirectional', 'N/A')}",
            f"Sequence Length: {self.model_params.get('sequence_length', 'N/A')}",
            "",
            "=== Training Information ===",
            f"Training Time: {self.training_time:.2f} seconds",
            f"Training Sequences: {self.model_params.get('n_training_sequences', 'N/A'):,}",
            f"Validation Sequences: {self.model_params.get('n_validation_sequences', 'N/A'):,}",
            f"Batch Size: {self.model_params.get('batch_size', 'N/A')}",
            f"Device: {self.device}",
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
                "=== Training Performance ===",
                f"Final Training Loss: {self.evaluation_metrics.get('final_train_loss', 'N/A'):.4f}",
                f"Final Validation Loss: {self.evaluation_metrics.get('final_val_loss', 'N/A'):.4f}",
                f"Final Training Accuracy: {self.evaluation_metrics.get('final_train_acc', 'N/A'):.4f}",
                f"Final Validation Accuracy: {self.evaluation_metrics.get('final_val_acc', 'N/A'):.4f}",
                ""
            ])
        
        report_lines.extend([
            "=== Algorithm Details ===",
            "- LSTM (Long Short-Term Memory) neural network for sequence modeling",
            "- Supervised learning approach using labeled anomaly data",
            "- Captures temporal dependencies in log sequences",
            "- Binary classification with sigmoid activation",
            "- Early stopping to prevent overfitting",
            "- Adam optimizer with weight decay regularization",
            "",
            "=== Thesis Integration ===",
            "- Demonstrates deep learning approach to log anomaly detection",
            "- Captures temporal patterns that traditional models may miss",
            "- Provides probabilistic outputs suitable for threshold tuning",
            "- Training curves support model convergence analysis",
            "- Sequence-based modeling reflects real-world log stream nature"
        ])
        
        return "\n".join(report_lines)