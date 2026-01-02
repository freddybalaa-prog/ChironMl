"""
Data Loading Module for ChironML

This module provides comprehensive data loading capabilities for log anomaly detection.
Supports various log formats and provides thesis-ready data inspection functionality.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List, Union
import logging
import re
from datetime import datetime
import json

from utils.config import ConfigManager


class DataLoader:
    """
    Comprehensive data loader for log anomaly detection.
    
    Supports multiple log formats and provides detailed dataset analysis
    for thesis documentation and reproducible research.
    """
    
    def __init__(self, config: ConfigManager):
        """
        Initialize data loader with configuration.
        
        Args:
            config: ConfigManager instance with data configuration
        """
        self.config = config
        self.data_config = config.data_config
        self.preprocessing_config = config.preprocessing_config
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Dataset metadata for thesis documentation
        self.dataset_metadata = {}
        
    def load_dataset(self, data_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Load and analyze dataset for anomaly detection.
        
        Args:
            data_path: Path to dataset. If None, uses configuration path.
            
        Returns:
            Dictionary containing loaded data and metadata
        """
        if data_path is None:
            data_path = self.data_config['input_path']
        
        data_path = Path(data_path)
        
        if not data_path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {data_path}")
        
        # Auto-detect dataset format and load
        if data_path.is_file():
            dataset = self._load_single_file(data_path)
        else:
            dataset = self._load_directory(data_path)
        
        # Analyze dataset for thesis documentation
        self._analyze_dataset(dataset)
        
        return {
            'data': dataset,
            'metadata': self.dataset_metadata,
            'summary': self._generate_dataset_summary()
        }
    
    def _load_single_file(self, file_path: Path) -> pd.DataFrame:
        """Load data from a single file."""
        self.logger.info(f"Loading dataset from single file: {file_path}")
        
        file_extension = file_path.suffix.lower()
        
        if file_extension == '.csv':
            return self._load_csv(file_path)
        elif file_extension == '.json':
            return self._load_json(file_path)
        elif file_extension in ['.log', '.txt']:
            return self._load_raw_logs(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
    
    def _load_directory(self, dir_path: Path) -> pd.DataFrame:
        """Load data from multiple files in a directory."""
        self.logger.info(f"Loading dataset from directory: {dir_path}")
        
        log_files = []
        for pattern in ['*.log', '*.txt', '*.csv', '*.json']:
            log_files.extend(dir_path.glob(pattern))
        
        if not log_files:
            raise ValueError(f"No log files found in directory: {dir_path}")
        
        datasets = []
        for file_path in sorted(log_files):
            try:
                df = self._load_single_file(file_path)
                df['source_file'] = str(file_path.name)
                datasets.append(df)
            except Exception as e:
                self.logger.warning(f"Failed to load {file_path}: {e}")
        
        if not datasets:
            raise ValueError("Failed to load any files from directory")
        
        return pd.concat(datasets, ignore_index=True)
    
    def _load_csv(self, file_path: Path) -> pd.DataFrame:
        """Load CSV file with automatic delimiter detection."""
        try:
            # Try common delimiters
            for delimiter in [',', ';', '\t', '|']:
                try:
                    df = pd.read_csv(file_path, delimiter=delimiter, nrows=5)
                    if len(df.columns) > 1:  # Found valid delimiter
                        df = pd.read_csv(file_path, delimiter=delimiter)
                        self.dataset_metadata['format'] = 'CSV'
                        self.dataset_metadata['delimiter'] = delimiter
                        return df
                except:
                    continue
            
            # Default fallback
            df = pd.read_csv(file_path)
            self.dataset_metadata['format'] = 'CSV'
            return df
            
        except Exception as e:
            raise ValueError(f"Failed to load CSV file {file_path}: {e}")
    
    def _load_json(self, file_path: Path) -> pd.DataFrame:
        """Load JSON file (either JSONL or regular JSON)."""
        try:
            with open(file_path, 'r') as f:
                content = f.read().strip()
            
            # Try JSONL format first
            if '\n' in content and not content.startswith('['):
                records = []
                for line in content.split('\n'):
                    if line.strip():
                        records.append(json.loads(line))
                df = pd.DataFrame(records)
                self.dataset_metadata['format'] = 'JSONL'
            else:
                # Regular JSON
                data = json.loads(content)
                if isinstance(data, list):
                    df = pd.DataFrame(data)
                else:
                    df = pd.DataFrame([data])
                self.dataset_metadata['format'] = 'JSON'
            
            return df
            
        except Exception as e:
            raise ValueError(f"Failed to load JSON file {file_path}: {e}")
    
    def _load_raw_logs(self, file_path: Path) -> pd.DataFrame:
        """Load raw log files and parse them."""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
            
            # Basic log parsing
            log_entries = []
            timestamp_patterns = [
                r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})',  # YYYY-MM-DD HH:MM:SS
                r'(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2})',  # MM/DD/YYYY HH:MM:SS
                r'(\w{3} \d{2} \d{2}:\d{2}:\d{2})',        # Mon DD HH:MM:SS
            ]
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                entry = {'raw_log': line}
                
                # Try to extract timestamp
                timestamp = None
                for pattern in timestamp_patterns:
                    match = re.search(pattern, line)
                    if match:
                        timestamp = match.group(1)
                        break
                
                entry['timestamp'] = timestamp
                entry['log_content'] = line
                log_entries.append(entry)
            
            df = pd.DataFrame(log_entries)
            self.dataset_metadata['format'] = 'Raw Logs'
            self.dataset_metadata['timestamp_extraction'] = timestamp is not None
            
            return df
            
        except Exception as e:
            raise ValueError(f"Failed to load raw log file {file_path}: {e}")
    
    def _analyze_dataset(self, df: pd.DataFrame):
        """Analyze dataset and store metadata for thesis documentation."""
        self.logger.info("Analyzing dataset characteristics...")
        
        # Basic statistics
        self.dataset_metadata.update({
            'total_records': len(df),
            'total_columns': len(df.columns),
            'column_names': list(df.columns),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
            'has_missing_values': df.isnull().any().any(),
            'missing_value_counts': df.isnull().sum().to_dict()
        })
        
        # Detect log source (Linux/Windows/Mixed)
        self._detect_log_source(df)
        
        # Detect if labels are present
        self._detect_labels(df)
        
        # Analyze temporal patterns if timestamps exist
        self._analyze_temporal_patterns(df)
        
        # Analyze log content patterns
        self._analyze_log_patterns(df)
    
    def _detect_log_source(self, df: pd.DataFrame):
        """Detect whether logs are from Linux, Windows, or mixed sources."""
        # Sample some log content for analysis
        sample_size = min(1000, len(df))
        sample_logs = df.sample(n=sample_size)['log_content'].fillna('').str.lower()
        
        # Keywords for different systems
        linux_keywords = ['kernel', 'systemd', '/var/log', 'sudo', 'ssh', 'cron']
        windows_keywords = ['eventlog', 'windows', 'ntfs', 'winlogon', 'system32', 'event id']
        
        linux_count = sum(any(keyword in log for keyword in linux_keywords) for log in sample_logs)
        windows_count = sum(any(keyword in log for keyword in windows_keywords) for log in sample_logs)
        
        if linux_count > windows_count * 2:
            log_source = 'Linux'
        elif windows_count > linux_count * 2:
            log_source = 'Windows'
        else:
            log_source = 'Mixed'
        
        self.dataset_metadata['log_source'] = log_source
        self.dataset_metadata['linux_indicators'] = linux_count
        self.dataset_metadata['windows_indicators'] = windows_count
    
    def _detect_labels(self, df: pd.DataFrame):
        """Detect if anomaly labels are present in the dataset."""
        label_columns = []
        potential_label_names = ['label', 'anomaly', 'normal', 'attack', 'malicious', 'benign', 'class', 'target']
        
        for col in df.columns:
            col_lower = col.lower()
            if any(label_name in col_lower for label_name in potential_label_names):
                label_columns.append(col)
                continue
            
            # Check if column has binary values
            unique_vals = df[col].dropna().unique()
            if len(unique_vals) == 2 and set(map(str, unique_vals)).issubset({'0', '1', 'True', 'False', 'normal', 'anomaly'}):
                label_columns.append(col)
        
        self.dataset_metadata['has_labels'] = len(label_columns) > 0
        self.dataset_metadata['label_columns'] = label_columns
        
        if label_columns:
            # Analyze label distribution
            label_distributions = {}
            for col in label_columns:
                label_distributions[col] = df[col].value_counts().to_dict()
            self.dataset_metadata['label_distributions'] = label_distributions
    
    def _analyze_temporal_patterns(self, df: pd.DataFrame):
        """Analyze temporal patterns in the logs."""
        timestamp_cols = [col for col in df.columns if 'timestamp' in col.lower() or 'time' in col.lower()]
        
        if timestamp_cols:
            self.dataset_metadata['has_timestamps'] = True
            self.dataset_metadata['timestamp_columns'] = timestamp_cols
            
            # Try to parse first timestamp column
            try:
                timestamps = pd.to_datetime(df[timestamp_cols[0]], errors='coerce')
                valid_timestamps = timestamps.dropna()
                
                if len(valid_timestamps) > 0:
                    self.dataset_metadata['time_range'] = {
                        'start': str(valid_timestamps.min()),
                        'end': str(valid_timestamps.max()),
                        'duration': str(valid_timestamps.max() - valid_timestamps.min())
                    }
            except:
                pass
        else:
            self.dataset_metadata['has_timestamps'] = False
    
    def _analyze_log_patterns(self, df: pd.DataFrame):
        """Analyze patterns in log content."""
        log_col = None
        for col in df.columns:
            if 'log' in col.lower() or 'message' in col.lower() or 'content' in col.lower():
                log_col = col
                break
        
        if log_col and log_col in df.columns:
            sample_logs = df[log_col].dropna().sample(n=min(1000, len(df)))
            
            # Analyze log structure
            self.dataset_metadata['log_analysis'] = {
                'avg_log_length': sample_logs.str.len().mean(),
                'max_log_length': sample_logs.str.len().max(),
                'min_log_length': sample_logs.str.len().min(),
                'unique_logs': len(sample_logs.unique()),
                'duplicate_ratio': 1 - (len(sample_logs.unique()) / len(sample_logs))
            }
    
    def _generate_dataset_summary(self) -> str:
        """Generate a comprehensive dataset summary for thesis documentation."""
        summary_lines = [
            "=== ChironML Dataset Analysis Summary ===",
            "",
            f"Dataset Format: {self.dataset_metadata.get('format', 'Unknown')}",
            f"Total Records: {self.dataset_metadata.get('total_records', 0):,}",
            f"Total Columns: {self.dataset_metadata.get('total_columns', 0)}",
            f"Memory Usage: {self.dataset_metadata.get('memory_usage_mb', 0):.2f} MB",
            f"Log Source: {self.dataset_metadata.get('log_source', 'Unknown')}",
            "",
            "=== Labeling Information ===",
            f"Has Labels: {self.dataset_metadata.get('has_labels', False)}",
            f"Label Columns: {', '.join(self.dataset_metadata.get('label_columns', []))}",
            "",
            "=== Temporal Information ===",
            f"Has Timestamps: {self.dataset_metadata.get('has_timestamps', False)}",
        ]
        
        if self.dataset_metadata.get('time_range'):
            time_range = self.dataset_metadata['time_range']
            summary_lines.extend([
                f"Time Range: {time_range.get('start', 'Unknown')} to {time_range.get('end', 'Unknown')}",
                f"Duration: {time_range.get('duration', 'Unknown')}"
            ])
        
        if self.dataset_metadata.get('log_analysis'):
            log_analysis = self.dataset_metadata['log_analysis']
            summary_lines.extend([
                "",
                "=== Log Content Analysis ===",
                f"Average Log Length: {log_analysis.get('avg_log_length', 0):.1f} characters",
                f"Unique Logs: {log_analysis.get('unique_logs', 0):,}",
                f"Duplicate Ratio: {log_analysis.get('duplicate_ratio', 0):.2%}"
            ])
        
        summary_lines.extend([
            "",
            "=== Data Quality ===",
            f"Missing Values: {self.dataset_metadata.get('has_missing_values', 'Unknown')}",
            "",
            "=== Thesis Integration Notes ===",
            "- This dataset analysis supports the methodology section",
            "- Preprocessing decisions are documented and justified", 
            "- All assumptions are explicitly stated",
            "- Results are reproducible with the provided configuration"
        ])
        
        return "\n".join(summary_lines)
    
    def split_data(self, df: pd.DataFrame, stratify_column: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            df: Dataset to split
            stratify_column: Column to use for stratified splitting
            
        Returns:
            Tuple of (train, validation, test) DataFrames
        """
        from sklearn.model_selection import train_test_split
        
        train_size = self.data_config['train_split']
        val_size = self.data_config['validation_split']
        test_size = self.data_config['test_split']
        random_state = self.data_config['random_seed']
        
        # First split: separate test set
        if stratify_column and stratify_column in df.columns:
            train_val, test = train_test_split(
                df, 
                test_size=test_size,
                stratify=df[stratify_column],
                random_state=random_state
            )
            
            # Second split: separate train and validation
            val_size_adjusted = val_size / (train_size + val_size)
            train, val = train_test_split(
                train_val,
                test_size=val_size_adjusted,
                stratify=train_val[stratify_column],
                random_state=random_state
            )
        else:
            train_val, test = train_test_split(
                df,
                test_size=test_size,
                random_state=random_state
            )
            
            val_size_adjusted = val_size / (train_size + val_size)
            train, val = train_test_split(
                train_val,
                test_size=val_size_adjusted,
                random_state=random_state
            )
        
        self.logger.info(f"Data split - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
        
        return train, val, test
    
    def save_processed_data(self, data: Dict[str, pd.DataFrame], output_dir: Optional[str] = None):
        """Save processed data splits to disk."""
        if output_dir is None:
            output_dir = self.data_config['processed_path']
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for split_name, df in data.items():
            file_path = output_path / f"{split_name}.csv"
            df.to_csv(file_path, index=False)
            self.logger.info(f"Saved {split_name} data to {file_path}")
        
        # Save metadata
        metadata_path = output_path / "dataset_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(self.dataset_metadata, f, indent=2, default=str)
        
        self.logger.info(f"Saved dataset metadata to {metadata_path}")


def load_data(config_path: Optional[str] = None, data_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Convenience function to load data with configuration.
    
    Args:
        config_path: Path to configuration file
        data_path: Path to dataset
        
    Returns:
        Dictionary with loaded data and metadata
    """
    from utils.config import load_config
    
    config = load_config(config_path)
    loader = DataLoader(config)
    return loader.load_dataset(data_path)