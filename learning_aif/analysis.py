"""
Performance Analysis Module
---------------------------
Analyzes simulation performance metrics for different discretization levels.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

class PerformanceAnalyzer:
    """Analyzes performance metrics from simulation data"""
    
    def __init__(self, data_dir: str = 'results/data'):
        """
        Initialize analyzer
        
        Args:
            data_dir: Directory containing CSV files
        """
        self.data_dir = data_dir
        self.data = {}
        self.metrics = {}
        
    def load_data(self) -> None:
        """Load all CSV files from data directory"""
        if not os.path.exists(self.data_dir):
            logging.error(f"Data directory {self.data_dir} not found")
            return
            
        csv_files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv')]
        
        if not csv_files:
            # Try to find CSV files in parent directory
            parent_dir = os.path.dirname(self.data_dir)
            if os.path.exists(parent_dir):
                csv_files = [f for f in os.listdir(parent_dir) if f.endswith('.csv')]
                if csv_files:
                    self.data_dir = parent_dir
                    logging.info(f"Found CSV files in {parent_dir}")
        
        if not csv_files:
            logging.error("No CSV files found")
            return
            
        for csv_file in csv_files:
            try:
                # Extract number of states from filename
                if 'states' in csv_file:
                    # Look for pattern like "states51" or "states_51"
                    import re
                    match = re.search(r'states(\d+)', csv_file)
                    if match:
                        num_states = int(match.group(1))
                    else:
                        num_states = 21  # Default
                else:
                    num_states = 21  # Default
                
                file_path = os.path.join(self.data_dir, csv_file)
                df = pd.read_csv(file_path)
                self.data[num_states] = df
                logging.info(f"Loaded {csv_file} with {len(df)} rows")
                
            except Exception as e:
                logging.error(f"Error loading {csv_file}: {e}")
    
    def calculate_headway_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate headway-related metrics"""
        headway = df['Headway'].values
        target_headway = 15.0  # Assuming target headway
        
        # Calculate errors
        headway_error = headway - target_headway
        
        metrics = {
            'rmse': np.sqrt(np.mean(headway_error**2)),
            'mae': np.mean(np.abs(headway_error)),
            'max_error': np.max(np.abs(headway_error)),
            'mean_headway': np.mean(headway),
            'std_headway': np.std(headway),
            'settling_time': self._calculate_settling_time(headway_error)
        }
        
        return metrics
    
    def calculate_velocity_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate velocity-related metrics"""
        ego_velocity = df['EgoVelocity'].values
        lead_velocity = df['LeadVelocity'].values
        
        metrics = {
            'mean_ego_velocity': np.mean(ego_velocity),
            'std_ego_velocity': np.std(ego_velocity),
            'mean_lead_velocity': np.mean(lead_velocity),
            'std_lead_velocity': np.std(lead_velocity),
            'velocity_tracking_error': np.mean(np.abs(ego_velocity - lead_velocity))
        }
        
        return metrics
    
    def calculate_control_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate control-related metrics"""
        ego_acceleration = df['EgoAcceleration'].values
        
        # Control effort (integral of squared acceleration)
        control_effort = np.sum(ego_acceleration**2)
        
        # Control variance
        control_variance = np.var(ego_acceleration)
        
        # Smoothness (rate of change of acceleration)
        if len(ego_acceleration) > 1:
            acc_diff = np.diff(ego_acceleration)
            smoothness = np.mean(acc_diff**2)
        else:
            smoothness = 0.0
        
        # Adaptive metrics
        adaptive_metrics = {}
        if 'SmoothingFactor' in df.columns:
            smoothing_factor = df['SmoothingFactor'].dropna()
            if len(smoothing_factor) > 0:
                adaptive_metrics['mean_smoothing_factor'] = np.mean(smoothing_factor)
                adaptive_metrics['smoothing_factor_variance'] = np.var(smoothing_factor)
        
        if 'AccScaling' in df.columns:
            acc_scaling = df['AccScaling'].dropna()
            if len(acc_scaling) > 0:
                adaptive_metrics['mean_acc_scaling'] = np.mean(acc_scaling)
                adaptive_metrics['acc_scaling_variance'] = np.var(acc_scaling)
        
        if 'DipFactor' in df.columns:
            dip_factor = df['DipFactor'].dropna()
            if len(dip_factor) > 0:
                adaptive_metrics['mean_dip_factor'] = np.mean(dip_factor)
                adaptive_metrics['dip_factor_variance'] = np.var(dip_factor)
        
        metrics = {
            'control_effort': control_effort,
            'control_variance': control_variance,
            'smoothness': smoothness,
            'max_acceleration': np.max(ego_acceleration),
            'min_acceleration': np.min(ego_acceleration),
            'acceleration_range': np.max(ego_acceleration) - np.min(ego_acceleration)
        }
        
        metrics.update(adaptive_metrics)
        return metrics
    
    def calculate_ai_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate active inference specific metrics"""
        # EFE metrics
        efe_best = df['EFE_Best'].dropna()
        efe_mean = df['EFE_Mean'].dropna()
        
        metrics = {
            'efe_best_mean': np.mean(efe_best) if len(efe_best) > 0 else 0.0,
            'efe_best_std': np.std(efe_best) if len(efe_best) > 0 else 0.0,
            'efe_best_min': np.min(efe_best) if len(efe_best) > 0 else 0.0,
            'efe_best_max': np.max(efe_best) if len(efe_best) > 0 else 0.0,
            'efe_mean_mean': np.mean(efe_mean) if len(efe_mean) > 0 else 0.0,
            'efe_mean_std': np.std(efe_mean) if len(efe_mean) > 0 else 0.0
        }
        
        return metrics
    
    def _calculate_settling_time(self, error: np.ndarray, target_threshold: float = 0.5) -> float:
        """Calculate settling time (time to reach and stay within threshold)"""
        # Find first time error stays within threshold for at least 10 consecutive samples
        within_threshold = np.abs(error) <= target_threshold
        
        for i in range(len(within_threshold) - 10):
            if np.all(within_threshold[i:i+10]):
                return i * 0.05  # Assuming 0.05s time step
        
        return len(error) * 0.05  # Return total time if never settles
    
    def analyze_all(self) -> None:
        """Analyze all loaded data"""
        if not self.data:
            logging.error("No data loaded")
            return
        
        logging.info("Analyzing performance metrics...")
        self.metrics = {}
        
        for num_states, df in self.data.items():
            logging.info(f"Analyzing data for {num_states} states...")
            
            metrics = {
                'headway': self.calculate_headway_metrics(df),
                'velocity': self.calculate_velocity_metrics(df),
                'control': self.calculate_control_metrics(df),
                'ai': self.calculate_ai_metrics(df)
            }
            
            self.metrics[num_states] = metrics
            
            # Log key metrics
            logging.info(f"  Headway RMSE: {metrics['headway']['rmse']:.3f}m")
            logging.info(f"  Control Effort: {metrics['control']['control_effort']:.3f}")
            logging.info(f"  EFE Best Mean: {metrics['ai']['efe_best_mean']:.3f}")
    
    def get_metrics_summary(self) -> pd.DataFrame:
        """Get summary of all metrics as DataFrame"""
        if not self.metrics:
            return pd.DataFrame()
        
        summary_data = []
        for num_states, metrics in self.metrics.items():
            row = {'num_states': num_states}
            
            # Flatten metrics
            for category, category_metrics in metrics.items():
                for metric_name, value in category_metrics.items():
                    row[f"{category}_{metric_name}"] = value
            
            summary_data.append(row)
        
        return pd.DataFrame(summary_data)
    
    def get_summary_table(self) -> pd.DataFrame:
        """Get summary table for plotting"""
        return self.get_metrics_summary()
