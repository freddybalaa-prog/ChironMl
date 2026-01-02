"""
Log Processing Module for ChironML

Advanced log processing capabilities including template extraction,
normalization, and structured parsing for anomaly detection.
Designed for thesis-level academic rigor and reproducibility.
"""

import pandas as pd
import numpy as np
import re
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import logging
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import json

from utils.config import ConfigManager


class LogProcessor:
    """
    Advanced log processor for ChironML anomaly detection.
    
    Provides comprehensive log preprocessing including:
    - Template extraction using Drain algorithm
    - Log normalization and cleaning
    - Feature extraction for ML models
    - Sequence generation for temporal models
    """
    
    def __init__(self, config: ConfigManager):
        """
        Initialize log processor with configuration.
        
        Args:
            config: ConfigManager instance
        """
        self.config = config
        self.preprocessing_config = config.preprocessing_config
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Initialize NLP components
        self._setup_nlp()
        
        # Initialize template miner for log parsing
        self._setup_template_miner()
        
        # Processing statistics for thesis documentation
        self.processing_stats = {}
    
    def _setup_nlp(self):
        """Setup NLTK components for text processing."""
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
            
            self.stop_words = set(stopwords.words('english'))
            self.lemmatizer = WordNetLemmatizer()
            self.logger.info("NLP components initialized successfully")
            
        except Exception as e:
            self.logger.warning(f"Failed to initialize NLP components: {e}")
            self.stop_words = set()
            self.lemmatizer = None
    
    def _setup_template_miner(self):
        """Setup Drain template miner for log parsing."""
        try:
            # Configure template miner with simpler approach
            self.template_miner = TemplateMiner()
            self.templates = {}
            self.template_counter = 0
            self.logger.info("Template miner initialized successfully")
            
        except Exception as e:
            self.logger.warning(f"Failed to initialize template miner: {e}")
            self.template_miner = None
            self.templates = {}
            self.template_counter = 0
    
    def process_logs(self, df: pd.DataFrame, text_column: str = 'log_content') -> pd.DataFrame:
        """
        Process logs with comprehensive preprocessing pipeline.
        
        Args:
            df: DataFrame containing log data
            text_column: Name of column containing log text
            
        Returns:
            Processed DataFrame with additional features
        """
        self.logger.info(f"Processing {len(df)} log entries...")
        
        # Create copy to avoid modifying original data
        processed_df = df.copy()
        
        # Step 1: Basic cleaning and normalization
        if self.preprocessing_config.get('normalize_text', True):
            processed_df = self._normalize_logs(processed_df, text_column)
        
        # Step 2: Timestamp processing
        if self.preprocessing_config.get('remove_timestamps', True):
            processed_df = self._process_timestamps(processed_df, text_column)
        
        # Step 3: Template extraction
        if self.preprocessing_config.get('extract_templates', True):
            processed_df = self._extract_templates(processed_df, text_column)
        
        # Step 4: Generate additional features
        processed_df = self._extract_log_features(processed_df, text_column)
        
        # Step 5: Create sequences for temporal models
        processed_df = self._create_sequences(processed_df)
        
        # Update processing statistics
        self._update_processing_stats(df, processed_df)
        
        self.logger.info("Log processing completed successfully")
        return processed_df
    
    def _normalize_logs(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """Normalize log text for consistent processing."""
        self.logger.info("Normalizing log text...")
        
        # Create normalized column
        df['normalized_log'] = df[text_column].astype(str)
        
        # Convert to lowercase
        df['normalized_log'] = df['normalized_log'].str.lower()
        
        # Remove extra whitespace
        df['normalized_log'] = df['normalized_log'].str.strip()
        df['normalized_log'] = df['normalized_log'].str.replace(r'\s+', ' ', regex=True)
        
        # Replace common variations
        replacements = {
            r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}': '<IP>',  # IP addresses
            r'\d{4}-\d{2}-\d{2}': '<DATE>',  # Dates
            r'\d{2}:\d{2}:\d{2}': '<TIME>',  # Times
            r'\b\d+\b': '<NUM>',  # Numbers
            r'[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}': '<UUID>',  # UUIDs
            r'/[\w/]+': '<PATH>',  # File paths
        }
        
        for pattern, replacement in replacements.items():
            df['normalized_log'] = df['normalized_log'].str.replace(pattern, replacement, regex=True)
        
        return df
    
    def _process_timestamps(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """Process and remove timestamps from logs."""
        self.logger.info("Processing timestamps...")
        
        # Common timestamp patterns
        timestamp_patterns = [
            r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d{3})?',  # 2021-01-01 12:00:00.000
            r'\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}',              # 01/01/2021 12:00:00
            r'\w{3} \d{2} \d{2}:\d{2}:\d{2}',                    # Jan 01 12:00:00
            r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{3})?Z?', # ISO format
        ]
        
        df['extracted_timestamp'] = None
        df['cleaned_log'] = df[text_column].astype(str)
        
        for pattern in timestamp_patterns:
            # Extract timestamps
            timestamps = df['cleaned_log'].str.extract(f'({pattern})')
            mask = timestamps[0].notna()
            df.loc[mask, 'extracted_timestamp'] = timestamps.loc[mask, 0]
            
            # Remove timestamps from log text
            df['cleaned_log'] = df['cleaned_log'].str.replace(pattern, '', regex=True)
        
        # Clean up extra whitespace after timestamp removal
        df['cleaned_log'] = df['cleaned_log'].str.strip()
        df['cleaned_log'] = df['cleaned_log'].str.replace(r'\s+', ' ', regex=True)
        
        return df
    
    def _extract_templates(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """Extract log templates using Drain algorithm."""
        if self.template_miner is None:
            self.logger.warning("Template miner not available, skipping template extraction")
            df['template'] = df[text_column]
            df['template_id'] = 0
            return df
        
        self.logger.info("Extracting log templates...")
        
        templates = []
        template_ids = []
        
        # Use cleaned_log if available, otherwise use original
        log_column = 'cleaned_log' if 'cleaned_log' in df.columns else text_column
        
        for log_message in df[log_column].fillna(''):
            result = self.template_miner.add_log_message(log_message)
            
            if result is not None:
                template = result['template_mined']
                cluster_id = result['cluster_id']
                
                templates.append(template)
                template_ids.append(cluster_id)
                
                # Store template for later reference
                if cluster_id not in self.templates:
                    self.templates[cluster_id] = {
                        'template': template,
                        'count': 0,
                        'examples': []
                    }
                
                self.templates[cluster_id]['count'] += 1
                if len(self.templates[cluster_id]['examples']) < 5:
                    self.templates[cluster_id]['examples'].append(log_message)
            else:
                templates.append(log_message)
                template_ids.append(-1)  # No template found
        
        df['template'] = templates
        df['template_id'] = template_ids
        
        # Filter rare templates if configured
        min_frequency = self.preprocessing_config.get('min_log_frequency', 5)
        if min_frequency > 1:
            df = self._filter_rare_templates(df, min_frequency)
        
        self.logger.info(f"Extracted {len(self.templates)} unique templates")
        return df
    
    def _filter_rare_templates(self, df: pd.DataFrame, min_frequency: int) -> pd.DataFrame:
        """Filter out rare templates based on frequency threshold."""
        template_counts = df['template_id'].value_counts()
        frequent_templates = template_counts[template_counts >= min_frequency].index
        
        # Mark rare templates
        df['is_rare_template'] = ~df['template_id'].isin(frequent_templates)
        
        # Optionally replace rare templates with a generic one
        rare_mask = df['is_rare_template']
        df.loc[rare_mask, 'template'] = '<RARE_TEMPLATE>'
        df.loc[rare_mask, 'template_id'] = -999
        
        self.logger.info(f"Filtered {rare_mask.sum()} rare templates")
        return df
    
    def _extract_log_features(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """Extract various features from log messages."""
        self.logger.info("Extracting log features...")
        
        # Use cleaned_log if available
        log_column = 'cleaned_log' if 'cleaned_log' in df.columns else text_column
        
        # Basic text features
        df['log_length'] = df[log_column].str.len()
        df['word_count'] = df[log_column].str.split().str.len()
        df['unique_word_count'] = df[log_column].apply(lambda x: len(set(str(x).split())))
        
        # Special character counts
        df['digit_count'] = df[log_column].str.count(r'\d')
        df['special_char_count'] = df[log_column].str.count(r'[^a-zA-Z0-9\s]')
        df['uppercase_count'] = df[log_column].str.count(r'[A-Z]')
        
        # Log level detection
        log_levels = ['debug', 'info', 'warn', 'error', 'fatal', 'trace']
        df['log_level'] = 'unknown'
        for level in log_levels:
            mask = df[log_column].str.contains(level, case=False, na=False)
            df.loc[mask, 'log_level'] = level
        
        # Error indicators
        error_keywords = ['error', 'exception', 'failed', 'timeout', 'denied', 'invalid']
        df['has_error_keywords'] = df[log_column].str.contains('|'.join(error_keywords), case=False, na=False)
        
        # System component detection
        system_components = ['kernel', 'network', 'disk', 'memory', 'cpu', 'process']
        for component in system_components:
            df[f'mentions_{component}'] = df[log_column].str.contains(component, case=False, na=False)
        
        return df
    
    def _create_sequences(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create sequences for temporal models."""
        seq_length = self.config.get('data.sequence_length', 100)
        
        # Create sequence ID (for grouping logs into sequences)
        df['sequence_id'] = df.index // seq_length
        
        # Create position within sequence
        df['position_in_sequence'] = df.index % seq_length
        
        return df
    
    def _update_processing_stats(self, original_df: pd.DataFrame, processed_df: pd.DataFrame):
        """Update processing statistics for thesis documentation."""
        self.processing_stats = {
            'original_records': len(original_df),
            'processed_records': len(processed_df),
            'unique_templates': len(self.templates) if self.templates else 0,
            'template_coverage': len(processed_df[processed_df['template_id'] != -1]) / len(processed_df) if len(processed_df) > 0 else 0,
            'avg_log_length': processed_df['log_length'].mean() if 'log_length' in processed_df.columns else 0,
            'error_rate': processed_df['has_error_keywords'].sum() / len(processed_df) if 'has_error_keywords' in processed_df.columns else 0,
            'features_extracted': len([col for col in processed_df.columns if col not in original_df.columns])
        }
    
    def get_template_summary(self) -> Dict[str, Any]:
        """Get summary of extracted templates for thesis documentation."""
        if not self.templates:
            return {'message': 'No templates extracted'}
        
        # Sort templates by frequency
        sorted_templates = sorted(
            self.templates.items(),
            key=lambda x: x[1]['count'],
            reverse=True
        )
        
        summary = {
            'total_templates': len(self.templates),
            'most_common_templates': [],
            'template_distribution': {}
        }
        
        # Get top 10 most common templates
        for template_id, template_info in sorted_templates[:10]:
            summary['most_common_templates'].append({
                'id': template_id,
                'template': template_info['template'],
                'count': template_info['count'],
                'examples': template_info['examples'][:3]  # First 3 examples
            })
        
        # Template frequency distribution
        counts = [info['count'] for info in self.templates.values()]
        summary['template_distribution'] = {
            'min_count': min(counts),
            'max_count': max(counts),
            'avg_count': np.mean(counts),
            'median_count': np.median(counts)
        }
        
        return summary
    
    def save_templates(self, output_path: str):
        """Save extracted templates to file for reuse."""
        if not self.templates:
            self.logger.warning("No templates to save")
            return
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to JSON-serializable format
        templates_data = {
            'templates': self.templates,
            'processing_stats': self.processing_stats,
            'config': {
                'sim_th': 0.4,  # Template similarity threshold
                'depth': 4,     # Drain depth parameter
                'extraction_method': self.preprocessing_config.get('template_extraction_method', 'drain')
            }
        }
        
        with open(output_path, 'w') as f:
            json.dump(templates_data, f, indent=2, default=str)
        
        self.logger.info(f"Templates saved to {output_path}")
    
    def load_templates(self, template_path: str):
        """Load previously extracted templates."""
        template_path = Path(template_path)
        
        if not template_path.exists():
            self.logger.warning(f"Template file not found: {template_path}")
            return
        
        try:
            with open(template_path, 'r') as f:
                templates_data = json.load(f)
            
            self.templates = templates_data.get('templates', {})
            self.processing_stats = templates_data.get('processing_stats', {})
            
            self.logger.info(f"Loaded {len(self.templates)} templates from {template_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to load templates: {e}")
    
    def generate_processing_report(self) -> str:
        """Generate comprehensive processing report for thesis documentation."""
        if not self.processing_stats:
            return "No processing statistics available"
        
        template_summary = self.get_template_summary()
        
        report_lines = [
            "=== ChironML Log Processing Report ===",
            "",
            f"Records Processed: {self.processing_stats.get('processed_records', 0):,}",
            f"Features Extracted: {self.processing_stats.get('features_extracted', 0)}",
            f"Template Coverage: {self.processing_stats.get('template_coverage', 0):.2%}",
            f"Average Log Length: {self.processing_stats.get('avg_log_length', 0):.1f} characters",
            f"Error Rate: {self.processing_stats.get('error_rate', 0):.2%}",
            "",
            "=== Template Analysis ===",
            f"Unique Templates: {template_summary.get('total_templates', 0)}",
        ]
        
        if template_summary.get('template_distribution'):
            dist = template_summary['template_distribution']
            report_lines.extend([
                f"Template Frequency - Min: {dist['min_count']}, Max: {dist['max_count']}, Avg: {dist['avg_count']:.1f}",
            ])
        
        if template_summary.get('most_common_templates'):
            report_lines.extend([
                "",
                "=== Most Common Templates ===",
            ])
            
            for i, template in enumerate(template_summary['most_common_templates'][:5]):
                report_lines.append(f"{i+1}. [{template['count']} times] {template['template'][:80]}...")
        
        report_lines.extend([
            "",
            "=== Thesis Integration Notes ===",
            "- Template extraction provides structured log representation",
            "- Feature engineering supports baseline model training",
            "- Processing statistics validate methodology choices",
            "- All preprocessing steps are documented and reproducible"
        ])
        
        return "\n".join(report_lines)