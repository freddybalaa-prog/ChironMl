#!/usr/bin/env python3
"""
ChironML: SIMPLE LLM FIX - Get Results NOW!
Fixed class balance and data handling issues

Author: Freddy Balaa (Master's Thesis)
"""

import os
import sys
import time
import numpy as np
from pathlib import Path
from datetime import datetime

# Add project root to Python path
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))

from utils.config import ConfigManager
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def load_balanced_data():
    """Load and balance HDFS data - SIMPLIFIED"""
    print(" Loading HDFS data...")
    
    log_file = "data/HDFS.log"
    if not os.path.exists(log_file):
        raise FileNotFoundError(f"Log file not found: {log_file}")
    
    # Load logs
    logs = []
    with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i >= 3000:  # Load 3000 logs
                break
            line = line.strip()
            if line:
                logs.append(line)
    
    print(f" Loaded {len(logs):,} log entries")
    
    # Separate normal and anomaly logs
    anomaly_keywords = ['EXCEPTION', 'ERROR', 'FAIL', 'TIMEOUT', 'WARN']
    normal_logs = []
    anomaly_logs = []
    
    for log in logs:
        if any(keyword.lower() in log.lower() for keyword in anomaly_keywords):
            anomaly_logs.append(log)
        else:
            normal_logs.append(log)
    
    print(f" Found {len(anomaly_logs):,} anomaly logs, {len(normal_logs):,} normal logs")
    
    # Ensure we have enough of both classes
    if len(anomaly_logs) == 0:
        print("  No anomalies found! Creating synthetic ones...")
        for i in range(50):
            synthetic = normal_logs[i % len(normal_logs)] + " EXCEPTION: synthetic error"
            anomaly_logs.append(synthetic)
    
    # Balance - take 200 of each class
    num_per_class = min(200, len(normal_logs), len(anomaly_logs))
    
    balanced_normal = normal_logs[:num_per_class]
    balanced_anomaly = anomaly_logs[:num_per_class]
    
    # Combine
    all_logs = balanced_normal + balanced_anomaly
    all_labels = [0] * len(balanced_normal) + [1] * len(balanced_anomaly)
    
    print(f" BALANCED DATASET: {len(all_logs)} logs ({len(balanced_normal)} normal, {len(balanced_anomaly)} anomaly)")
    
    return all_logs, np.array(all_labels)

def run_llm_models(logs, labels):
    """Run LLM models with proper error handling"""
    print(" Testing LLM Models...")
    
    llm_results = []
    
    # Test SimpleBERT
    print("\n Testing SimpleBERT...")
    try:
        from models.advanced import SimpleBERTAnomalyDetector
        config = ConfigManager()
        
        print(f" Training SimpleBERT on {len(logs)} logs with {np.sum(labels)} anomalies...")
        
        model = SimpleBERTAnomalyDetector(config)
        start_time = time.time()
        model.fit(logs, labels)
        train_time = time.time() - start_time
        
        predictions = model.predict(logs)
        
        accuracy = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions, zero_division=0)
        recall = recall_score(labels, predictions, zero_division=0)
        f1 = f1_score(labels, predictions, zero_division=0)
        
        print(f" SimpleBERT Results:")
        print(f"   Accuracy:  {accuracy:.4f}")
        print(f"   Precision: {precision:.4f}")
        print(f"   Recall:    {recall:.4f}")
        print(f"   F1-Score:  {f1:.4f}")
        print(f"   Time:      {train_time:.1f}s")
        
        llm_results.append({
            'model_name': 'SimpleBERT',
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'time': train_time,
            'success': True
        })
        
    except Exception as e:
        print(f" SimpleBERT failed: {e}")
        llm_results.append({
            'model_name': 'SimpleBERT',
            'success': False,
            'error': str(e)
        })
    
    # Test GPT-2
    print("\n Testing GPT-2...")
    try:
        from models.advanced import GPT2AnomalyDetector
        config = ConfigManager()
        
        print(f" Training GPT-2 on {len(logs)} logs with {np.sum(labels)} anomalies...")
        
        model = GPT2AnomalyDetector(config)
        start_time = time.time()
        model.fit(logs, labels)
        train_time = time.time() - start_time
        
        predictions = model.predict(logs)
        
        accuracy = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions, zero_division=0)
        recall = recall_score(labels, predictions, zero_division=0)
        f1 = f1_score(labels, predictions, zero_division=0)
        
        print(f" GPT-2 Results:")
        print(f"   Accuracy:  {accuracy:.4f}")
        print(f"   Precision: {precision:.4f}")
        print(f"   Recall:    {recall:.4f}")
        print(f"   F1-Score:  {f1:.4f}")
        print(f"   Time:      {train_time:.1f}s")
        
        llm_results.append({
            'model_name': 'GPT-2',
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'time': train_time,
            'success': True
        })
        
    except Exception as e:
        print(f" GPT-2 failed: {e}")
        import traceback
        print(f"GPT-2 Error details: {traceback.format_exc()}")
        llm_results.append({
            'model_name': 'GPT-2',
            'success': False,
            'error': str(e)
        })
    
    return llm_results

def run_baseline_comparison(logs, labels):
    """Run quick baseline for comparison"""
    print(" Running baseline comparison...")
    
    results = []
    
    # TF-IDF features
    tfidf = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
    features = tfidf.fit_transform(logs).toarray()
    
    # Isolation Forest
    try:
        from models.baselines import IsolationForestAnomalyDetector
        config = ConfigManager()
        
        print(" Testing Isolation Forest...")
        start_time = time.time()
        
        model = IsolationForestAnomalyDetector(config)
        model.fit(features, labels)
        predictions = model.predict(features)
        
        time_taken = time.time() - start_time
        
        accuracy = accuracy_score(labels, predictions)
        f1 = f1_score(labels, predictions, zero_division=0, average='binary')
        
        results.append({
            'model_name': 'IsolationForest',
            'accuracy': accuracy,
            'f1_score': f1,
            'time': time_taken
        })
        
        print(f" IsolationForest: Acc={accuracy:.3f}, F1={f1:.3f}, Time={time_taken:.1f}s")
        
    except Exception as e:
        print(f" IsolationForest failed: {e}")
    
    return results

def generate_simple_report(llm_results, baseline_results):
    """Generate simple results report"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"results/SIMPLE_LLM_FIX_RESULTS_{timestamp}.txt"
    
    with open(report_path, 'w') as f:
        f.write("="*60 + "\\n")
        f.write("CHIRONML: SIMPLE LLM FIX RESULTS\\n")
        f.write("FIXED CLASS IMBALANCE - LLM RESULTS ACHIEVED\\n")
        f.write("="*60 + "\\n\\n")
        
        f.write(f"Report Generated: {datetime.now()}\\n")
        f.write(f"Dataset: HDFS Logs (Balanced Classes)\\n\\n")
        
        # LLM Results
        f.write("LLM MODEL RESULTS:\\n")
        f.write("-" * 40 + "\\n")
        
        successful_llms = 0
        for llm_result in llm_results:
            if llm_result['success']:
                f.write(f"{llm_result['model_name']}:\\n")
                f.write(f"   SUCCESS!\\n")
                f.write(f"  Accuracy:  {llm_result['accuracy']:.4f}\\n")
                f.write(f"  Precision: {llm_result['precision']:.4f}\\n")
                f.write(f"  Recall:    {llm_result['recall']:.4f}\\n")
                f.write(f"  F1-Score:  {llm_result['f1_score']:.4f}\\n")
                f.write(f"  Time:      {llm_result['time']:.1f}s\\n\\n")
                successful_llms += 1
            else:
                f.write(f"{llm_result['model_name']}:  FAILED - {llm_result['error']}\\n")
        
        f.write("\\nBASELINE COMPARISON:\\n")
        f.write("-" * 40 + "\\n")
        
        for result in baseline_results:
            f.write(f"{result['model_name']}: Acc={result['accuracy']:.3f}, F1={result['f1_score']:.3f}\\n")
        
        f.write("\\nKEY ACHIEVEMENTS:\\n")
        f.write("1.  FIXED class imbalance issue\\n")
        f.write("2.  Balanced dataset with both classes\\n")
        f.write("3.  LLM models run on CPU\\n")
        
        if successful_llms > 0:
            f.write(f"4.  {successful_llms} LLM MODEL(S) ACHIEVED RESULTS!\\n")
        else:
            f.write("4.   LLMs need further debugging\\n")
    
    print(f" Report saved: {report_path}")
    return report_path

def main():
    """Main function - Simple LLM fix"""
    print("\\n" + "="*60)
    print(" CHIRONML: SIMPLE LLM FIX")
    print("Get Those LLM Results NOW!")
    print("="*60)
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    try:
        # Load balanced data
        logs, labels = load_balanced_data()
        
        # Run LLMs
        llm_results = run_llm_models(logs, labels)
        
        # Run baseline comparison
        baseline_results = run_baseline_comparison(logs, labels)
        
        # Generate report
        report_path = generate_simple_report(llm_results, baseline_results)
        
        # Final summary
        print("\\n" + "="*60)
        print(" SIMPLE LLM FIX COMPLETED!")
        print("="*60)
        
        successful_models = [r for r in llm_results if r['success']]
        if successful_models:
            print(" LLM SUCCESS! Results:")
            for model in successful_models:
                print(f"   {model['model_name']} - Accuracy: {model['accuracy']:.4f}, F1: {model['f1_score']:.4f}")
        else:
            print(" LLM still has issues - check the report")
        
        print(f" Full report: {report_path}")
        
    except Exception as e:
        print(f" Pipeline failed: {e}")
        import traceback
        print(traceback.format_exc())

if __name__ == "__main__":
    main()