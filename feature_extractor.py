"""
Feature Extraction Module for ChironML

Advanced feature extraction for log anomaly detection models.
Supports both traditional ML features and deep learning embeddings.
Designed for thesis-level reproducibility and academic rigor.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
from pathlib import Path
import logging
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import pickle
import json

from utils.config import ConfigManager


class FeatureExtractor:
    """
    Advanced feature extractor for ChironML anomaly detection.
    
    Provides comprehensive feature extraction including:
    - TF-IDF and count vectorization
    - Statistical features from log content
    - Temporal features for sequence models
    - Dimensionality reduction techniques
    - Feature selection and scaling
    """
    
    def __init__(self, config: ConfigManager):
        """
        Initialize feature extractor with configuration.
        
        Args:
            config: ConfigManager instance
        """
        self.config = config
        self.preprocessing_config = config.preprocessing_config
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Initialize feature extraction components
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
        self.scaler = None
        self.label_encoder = None
        self.pca = None
        
        # Feature extraction statistics
        self.feature_stats = {}
        self.feature_names = []
    
    def extract_features(self, df: pd.DataFrame, fit_transform: bool = True) -> Dict[str, np.ndarray]:
        """
        Extract comprehensive features from processed log data.
        
        Args:
            df: Processed DataFrame with log data
            fit_transform: Whether to fit extractors (True) or just transform (False)
            
        Returns:
            Dictionary containing different feature types
        """
        self.logger.info(f"Extracting features from {len(df)} log entries...")
        
        features = {}
        
        # Extract text-based features
        if 'template' in df.columns:
            features['tfidf_features'] = self._extract_tfidf_features(df, fit_transform)
            features['count_features'] = self._extract_count_features(df, fit_transform)
        
        # Extract statistical features
        features['statistical_features'] = self._extract_statistical_features(df)
        
        # Extract categorical features
        features['categorical_features'] = self._extract_categorical_features(df, fit_transform)
        
        # Extract temporal features if available
        if 'extracted_timestamp' in df.columns:
            features['temporal_features'] = self._extract_temporal_features(df)
        
        # Extract sequence features
        if 'sequence_id' in df.columns:
            features['sequence_features'] = self._extract_sequence_features(df)
        
        # Combine all features
        features['combined_features'] = self._combine_features(features)
        
        # Apply dimensionality reduction if configured
        if self.preprocessing_config.get('apply_pca', False):
            features['pca_features'] = self._apply_pca(features['combined_features'], fit_transform)
        
        # Update feature statistics
        self._update_feature_stats(features)
        
        self.logger.info("Feature extraction completed successfully")
        return features
    
    def _extract_tfidf_features(self, df: pd.DataFrame, fit_transform: bool = True) -> np.ndarray:
        """Extract TF-IDF features from log templates."""
        self.logger.info("Extracting TF-IDF features...")
        
        # Use template column for TF-IDF
        text_data = df['template'].fillna('').astype(str)
        
        if fit_transform:
            # Initialize and fit TF-IDF vectorizer
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                lowercase=True,
                strip_accents='unicode'
            )
            tfidf_features = self.tfidf_vectorizer.fit_transform(text_data)
        else:
            if self.tfidf_vectorizer is None:
                raise ValueError("TF-IDF vectorizer not fitted. Call with fit_transform=True first.")
            tfidf_features = self.tfidf_vectorizer.transform(text_data)
        
        return tfidf_features.toarray()
    
    def _extract_count_features(self, df: pd.DataFrame, fit_transform: bool = True) -> np.ndarray:
        """Extract count-based features from log templates."""
        self.logger.info("Extracting count features...")
        
        text_data = df['template'].fillna('').astype(str)
        
        if fit_transform:
            # Initialize and fit count vectorizer
            self.count_vectorizer = CountVectorizer(
                max_features=500,
                stop_words='english',
                ngram_range=(1, 1),
                min_df=2,
                max_df=0.95,
                binary=True  # Binary occurrence instead of counts
            )
            count_features = self.count_vectorizer.fit_transform(text_data)
        else:
            if self.count_vectorizer is None:
                raise ValueError("Count vectorizer not fitted. Call with fit_transform=True first.")
            count_features = self.count_vectorizer.transform(text_data)
        
        return count_features.toarray()
    
    def _extract_statistical_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract statistical features from log data."""
        self.logger.info("Extracting statistical features...")
        
        statistical_features = []
        feature_names = []
        
        # Basic length and count features
        if 'log_length' in df.columns:
            statistical_features.append(df['log_length'].values)
            feature_names.append('log_length')
        
        if 'word_count' in df.columns:
            statistical_features.append(df['word_count'].values)
            feature_names.append('word_count')
        
        if 'unique_word_count' in df.columns:
            statistical_features.append(df['unique_word_count'].values)
            feature_names.append('unique_word_count')
        
        # Character type counts
        char_count_features = ['digit_count', 'special_char_count', 'uppercase_count']
        for feature in char_count_features:
            if feature in df.columns:
                statistical_features.append(df[feature].values)
                feature_names.append(feature)
        
        # Boolean features
        boolean_features = ['has_error_keywords']
        for feature in boolean_features:
            if feature in df.columns:
                statistical_features.append(df[feature].astype(int).values)
                feature_names.append(feature)
        
        # System component features
        system_features = [col for col in df.columns if col.startswith('mentions_')]
        for feature in system_features:
            statistical_features.append(df[feature].astype(int).values)
            feature_names.append(feature)
        
        # Template-based features
        if 'template_id' in df.columns:
            # Template frequency (how common is this template)
            template_counts = df['template_id'].value_counts().to_dict()
            template_frequencies = df['template_id'].map(template_counts).values
            statistical_features.append(template_frequencies)
            feature_names.append('template_frequency')
            
            # Is rare template
            if 'is_rare_template' in df.columns:
                statistical_features.append(df['is_rare_template'].astype(int).values)
                feature_names.append('is_rare_template')
        
        # Store feature names for later reference
        self.statistical_feature_names = feature_names
        
        if not statistical_features:
            return np.array([]).reshape(len(df), 0)
        
        return np.column_stack(statistical_features)
    
    def _extract_categorical_features(self, df: pd.DataFrame, fit_transform: bool = True) -> np.ndarray:
        """Extract and encode categorical features."""
        self.logger.info("Extracting categorical features...")
        
        categorical_features = []
        
        # Log level encoding
        if 'log_level' in df.columns:
            if fit_transform:
                self.label_encoder = LabelEncoder()
                log_level_encoded = self.label_encoder.fit_transform(df['log_level'].fillna('unknown'))
            else:
                if self.label_encoder is None:
                    raise ValueError("Label encoder not fitted. Call with fit_transform=True first.")
                log_level_encoded = self.label_encoder.transform(df['log_level'].fillna('unknown'))
            
            categorical_features.append(log_level_encoded)
        
        # Template ID (if not too many unique values)
        if 'template_id' in df.columns:
            unique_templates = df['template_id'].nunique()
            if unique_templates < 100:  # Avoid too many dimensions
                template_ids = df['template_id'].fillna(-999).astype(int)
                categorical_features.append(template_ids)
        
        # Sequence position (normalized)
        if 'position_in_sequence' in df.columns:
            seq_length = self.config.get('data.sequence_length', 100)
            position_normalized = df['position_in_sequence'] / seq_length
            categorical_features.append(position_normalized.values)
        
        if not categorical_features:
            return np.array([]).reshape(len(df), 0)
        
        return np.column_stack(categorical_features)
    
    def _extract_temporal_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract temporal features from timestamps."""
        self.logger.info("Extracting temporal features...")
        
        temporal_features = []
        
        # Convert timestamp to datetime
        try:
            timestamps = pd.to_datetime(df['extracted_timestamp'], errors='coerce')
            valid_mask = timestamps.notna()
            
            if valid_mask.sum() > 0:
                # Hour of day
                hour_of_day = np.zeros(len(df))
                hour_of_day[valid_mask] = timestamps[valid_mask].dt.hour
                temporal_features.append(hour_of_day)
                
                # Day of week
                day_of_week = np.zeros(len(df))
                day_of_week[valid_mask] = timestamps[valid_mask].dt.dayofweek
                temporal_features.append(day_of_week)
                
                # Is weekend
                is_weekend = np.zeros(len(df))
                is_weekend[valid_mask] = (timestamps[valid_mask].dt.dayofweek >= 5).astype(int)
                temporal_features.append(is_weekend)
                
                # Time since previous log (if sequential)
                if len(df) > 1:
                    time_diff = np.zeros(len(df))
                    valid_timestamps = timestamps[valid_mask]
                    if len(valid_timestamps) > 1:
                        time_diffs = valid_timestamps.diff().dt.total_seconds().fillna(0)
                        time_diff[valid_mask] = time_diffs
                    temporal_features.append(time_diff)
        
        except Exception as e:
            self.logger.warning(f"Failed to extract temporal features: {e}")
        
        if not temporal_features:
            return np.array([]).reshape(len(df), 0)
        
        return np.column_stack(temporal_features)
    
    def _extract_sequence_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract features related to log sequences."""
        self.logger.info("Extracting sequence features...")
        
        sequence_features = []
        
        # Sequence ID
        if 'sequence_id' in df.columns:
            sequence_features.append(df['sequence_id'].values)
        
        # Position in sequence
        if 'position_in_sequence' in df.columns:
            sequence_features.append(df['position_in_sequence'].values)
        
        # Sequence-based statistics
        if 'sequence_id' in df.columns:
            # Count of error keywords in sequence
            if 'has_error_keywords' in df.columns:
                error_counts_per_seq = df.groupby('sequence_id')['has_error_keywords'].transform('sum')
                sequence_features.append(error_counts_per_seq.values)
            
            # Unique templates in sequence
            if 'template_id' in df.columns:
                unique_templates_per_seq = df.groupby('sequence_id')['template_id'].transform('nunique')
                sequence_features.append(unique_templates_per_seq.values)
        
        if not sequence_features:
            return np.array([]).reshape(len(df), 0)
        
        return np.column_stack(sequence_features)
    
    def _combine_features(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine all feature types into a single matrix."""
        self.logger.info("Combining features...")
        
        feature_matrices = []
        combined_feature_names = []
        
        # Add each feature type
        for feature_type, feature_matrix in features.items():
            if feature_type == 'combined_features':  # Skip to avoid recursion
                continue
            
            if feature_matrix.size > 0:
                feature_matrices.append(feature_matrix)
                
                # Add feature names for interpretation
                if feature_type == 'tfidf_features' and self.tfidf_vectorizer:
                    combined_feature_names.extend([f"tfidf_{name}" for name in self.tfidf_vectorizer.get_feature_names_out()])
                elif feature_type == 'count_features' and self.count_vectorizer:
                    combined_feature_names.extend([f"count_{name}" for name in self.count_vectorizer.get_feature_names_out()])
                elif feature_type == 'statistical_features':
                    combined_feature_names.extend([f"stat_{name}" for name in self.statistical_feature_names])
                else:
                    # Generic naming for other feature types
                    n_features = feature_matrix.shape[1] if len(feature_matrix.shape) > 1 else 1
                    combined_feature_names.extend([f"{feature_type}_{i}" for i in range(n_features)])
        
        if not feature_matrices:
            return np.array([]).reshape(0, 0)
        
        combined_matrix = np.hstack(feature_matrices)
        self.feature_names = combined_feature_names
        
        return combined_matrix
    
    def _apply_pca(self, features: np.ndarray, fit_transform: bool = True) -> np.ndarray:
        """Apply PCA for dimensionality reduction."""
        if features.size == 0:
            return features
        
        self.logger.info("Applying PCA for dimensionality reduction...")
        
        n_components = min(50, features.shape[1], features.shape[0])  # Reasonable default
        
        if fit_transform:
            self.pca = PCA(n_components=n_components, random_state=42)
            pca_features = self.pca.fit_transform(features)
            
            # Log explained variance for thesis documentation
            explained_var = self.pca.explained_variance_ratio_.sum()
            self.logger.info(f"PCA explained variance: {explained_var:.3f}")
        else:
            if self.pca is None:
                raise ValueError("PCA not fitted. Call with fit_transform=True first.")
            pca_features = self.pca.transform(features)
        
        return pca_features
    
    def scale_features(self, features: np.ndarray, fit_transform: bool = True) -> np.ndarray:
        """Scale features using StandardScaler."""
        if features.size == 0:
            return features
        
        self.logger.info("Scaling features...")
        
        if fit_transform:
            self.scaler = StandardScaler()
            scaled_features = self.scaler.fit_transform(features)
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call with fit_transform=True first.")
            scaled_features = self.scaler.transform(features)
        
        return scaled_features
    
    def _update_feature_stats(self, features: Dict[str, np.ndarray]):
        """Update feature extraction statistics."""
        self.feature_stats = {
            'total_features': features['combined_features'].shape[1] if features['combined_features'].size > 0 else 0,
            'tfidf_features': features['tfidf_features'].shape[1] if 'tfidf_features' in features and features['tfidf_features'].size > 0 else 0,
            'count_features': features['count_features'].shape[1] if 'count_features' in features and features['count_features'].size > 0 else 0,
            'statistical_features': features['statistical_features'].shape[1] if 'statistical_features' in features and features['statistical_features'].size > 0 else 0,
            'categorical_features': features['categorical_features'].shape[1] if 'categorical_features' in features and features['categorical_features'].size > 0 else 0,
            'temporal_features': features['temporal_features'].shape[1] if 'temporal_features' in features and features['temporal_features'].size > 0 else 0,
            'sequence_features': features['sequence_features'].shape[1] if 'sequence_features' in features and features['sequence_features'].size > 0 else 0,
        }
        
        if self.pca is not None:
            self.feature_stats['pca_components'] = self.pca.n_components_
            self.feature_stats['pca_explained_variance'] = self.pca.explained_variance_ratio_.sum()
    
    def get_feature_importance(self, model=None, feature_type: str = 'combined') -> Dict[str, float]:
        """
        Get feature importance scores.
        
        Args:
            model: Trained model with feature importance (optional)
            feature_type: Type of features to get importance for
            
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not self.feature_names:
            return {}
        
        importance_dict = {}
        
        if model is not None and hasattr(model, 'feature_importances_'):
            # Use model's feature importance
            importances = model.feature_importances_
            for name, importance in zip(self.feature_names, importances):
                importance_dict[name] = float(importance)
        elif model is not None and hasattr(model, 'coef_'):
            # Use model coefficients for linear models
            coef = np.abs(model.coef_).flatten()
            for name, coef_val in zip(self.feature_names, coef):
                importance_dict[name] = float(coef_val)
        else:
            # Default to uniform importance
            uniform_importance = 1.0 / len(self.feature_names)
            for name in self.feature_names:
                importance_dict[name] = uniform_importance
        
        return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
    
    def save_extractors(self, output_dir: str):
        """Save fitted extractors for reuse."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save each extractor component
        extractors_to_save = {
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'count_vectorizer': self.count_vectorizer,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'pca': self.pca
        }
        
        for name, extractor in extractors_to_save.items():
            if extractor is not None:
                file_path = output_dir / f"{name}.pkl"
                with open(file_path, 'wb') as f:
                    pickle.dump(extractor, f)
                self.logger.info(f"Saved {name} to {file_path}")
        
        # Save feature statistics and metadata
        metadata = {
            'feature_stats': self.feature_stats,
            'feature_names': self.feature_names,
            'statistical_feature_names': getattr(self, 'statistical_feature_names', [])
        }
        
        metadata_path = output_dir / "feature_extraction_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        self.logger.info(f"Saved feature extraction metadata to {metadata_path}")
    
    def load_extractors(self, input_dir: str):
        """Load previously saved extractors."""
        input_dir = Path(input_dir)
        
        if not input_dir.exists():
            self.logger.warning(f"Extractor directory not found: {input_dir}")
            return
        
        # Load each extractor component
        extractors_to_load = {
            'tfidf_vectorizer': 'tfidf_vectorizer.pkl',
            'count_vectorizer': 'count_vectorizer.pkl',
            'scaler': 'scaler.pkl',
            'label_encoder': 'label_encoder.pkl',
            'pca': 'pca.pkl'
        }
        
        for attr_name, file_name in extractors_to_load.items():
            file_path = input_dir / file_name
            if file_path.exists():
                try:
                    with open(file_path, 'rb') as f:
                        setattr(self, attr_name, pickle.load(f))
                    self.logger.info(f"Loaded {attr_name} from {file_path}")
                except Exception as e:
                    self.logger.error(f"Failed to load {attr_name}: {e}")
        
        # Load metadata
        metadata_path = input_dir / "feature_extraction_metadata.json"
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                
                self.feature_stats = metadata.get('feature_stats', {})
                self.feature_names = metadata.get('feature_names', [])
                self.statistical_feature_names = metadata.get('statistical_feature_names', [])
                
                self.logger.info(f"Loaded feature extraction metadata from {metadata_path}")
            except Exception as e:
                self.logger.error(f"Failed to load metadata: {e}")
    
    def generate_feature_report(self) -> str:
        """Generate comprehensive feature extraction report for thesis."""
        if not self.feature_stats:
            return "No feature extraction statistics available"
        
        report_lines = [
            "=== ChironML Feature Extraction Report ===",
            "",
            f"Total Features: {self.feature_stats.get('total_features', 0)}",
            f"TF-IDF Features: {self.feature_stats.get('tfidf_features', 0)}",
            f"Count Features: {self.feature_stats.get('count_features', 0)}",
            f"Statistical Features: {self.feature_stats.get('statistical_features', 0)}",
            f"Categorical Features: {self.feature_stats.get('categorical_features', 0)}",
            f"Temporal Features: {self.feature_stats.get('temporal_features', 0)}",
            f"Sequence Features: {self.feature_stats.get('sequence_features', 0)}",
            "",
        ]
        
        if self.feature_stats.get('pca_components'):
            report_lines.extend([
                "=== Dimensionality Reduction ===",
                f"PCA Components: {self.feature_stats['pca_components']}",
                f"Explained Variance: {self.feature_stats.get('pca_explained_variance', 0):.3f}",
                ""
            ])
        
        report_lines.extend([
            "=== Feature Engineering Strategy ===",
            "- TF-IDF captures template semantic similarity",
            "- Statistical features capture log structure patterns",
            "- Temporal features capture time-based anomalies",
            "- Sequence features capture order-dependent patterns",
            "- Categorical encoding preserves discrete relationships",
            "",
            "=== Thesis Integration Notes ===",
            "- Feature extraction methodology supports baseline models",
            "- Comprehensive feature set enables comparative analysis",
            "- Feature importance analysis supports result interpretation",
            "- All preprocessing steps are reproducible and documented"
        ])
        
        return "\n".join(report_lines)