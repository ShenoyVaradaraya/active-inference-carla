
#!/usr/bin/env python

"""
Performance Plotting Module
---------------------------
Generates comprehensive visualizations for discretization analysis.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import logging
from analysis import PerformanceAnalyzer

class PerformancePlotter:
    """Creates performance analysis plots"""
    
    def __init__(self, data_dir: str = 'results/data', output_dir: str = 'results/plots'):
        """
        Initialize plotter
        
        Args:
            data_dir: Directory containing CSV files
            output_dir: Directory to save plots
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.analyzer = PerformanceAnalyzer(data_dir)
        
        # Create output directories
        self.timeseries_dir = os.path.join(output_dir, 'timeseries')
        self.statistical_dir = os.path.join(output_dir, 'statistical')
        self.heatmap_dir = os.path.join(output_dir, 'heatmaps')
        self.dashboard_dir = os.path.join(output_dir, 'dashboard')
        self.efe_dir = os.path.join(output_dir, 'efe')
        self.entropy_dir = os.path.join(output_dir, 'entropy')
        
        for dir_path in [self.timeseries_dir, self.statistical_dir, 
                        self.heatmap_dir, self.dashboard_dir, self.efe_dir, self.entropy_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def load_data(self):
        """Load all simulation data"""
        self.analyzer.load_data()
        self.data = self.analyzer.data
        self.metrics = self.analyzer.analyze_all()
    
    def plot_time_series(self, save: bool = True) -> None:
        """Create time series comparison plots"""
        if not hasattr(self, 'data'):
            self.load_data()
        
        logging.info("Creating time series plots...")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Time Series Comparison Across Discretizations', fontsize=16)
        
        # Colors for different discretizations
        colors = plt.cm.viridis(np.linspace(0, 1, len(self.data)))
        
        # Plot 1: Headway over time
        ax1 = axes[0, 0]
        for i, (num_states, df) in enumerate(self.data.items()):
            time = df['Time'].values
            headway = df['Headway'].values
            ax1.plot(time, headway, label=f'{num_states} states', color=colors[i], alpha=0.8)
        
        ax1.axhline(y=15.0, color='red', linestyle='--', alpha=0.7, label='Target (15m)')
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Headway (m)')
        ax1.set_title('Headway Tracking')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Velocity comparison
        ax2 = axes[0, 1]
        for i, (num_states, df) in enumerate(self.data.items()):
            time = df['Time'].values
            ego_velocity = df['EgoVelocity'].values
            ax2.plot(time, ego_velocity, label=f'{num_states} states', color=colors[i], alpha=0.8)
        
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Ego Velocity (m/s)')
        ax2.set_title('Ego Vehicle Velocity')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Acceleration comparison
        ax3 = axes[1, 0]
        for i, (num_states, df) in enumerate(self.data.items()):
            time = df['Time'].values
            acceleration = df['EgoAcceleration'].values
            ax3.plot(time, acceleration, label=f'{num_states} states', color=colors[i], alpha=0.8)
        
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Ego Acceleration (m/s²)')
        ax3.set_title('Ego Vehicle Acceleration')
        ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Headway error over time
        ax4 = axes[1, 1]
        for i, (num_states, df) in enumerate(self.data.items()):
            time = df['Time'].values
            headway = df['Headway'].values
            headway_error = headway - 15.0  # Target headway
            ax4.plot(time, headway_error, label=f'{num_states} states', color=colors[i], alpha=0.8)
            # Debug: print first few values
            print(f"States {num_states}: headway={headway[:3]}, error={headway_error[:3]}")
        
        ax4.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='Target (0m error)')
        ax4.set_xlabel('Time (s)')
        ax4.set_ylabel('Headway Error (m)')
        ax4.set_title('Headway Tracking Error')
        ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.timeseries_dir, 'time_series_comparison.png'), 
                       dpi=300, bbox_inches='tight')
            logging.info(f"Time series plot saved to {self.timeseries_dir}")
        
        # plt.show()  # Commented out for non-interactive backend
    
    def plot_efe_over_time(self, save: bool = True) -> None:
        """Plot EFE metrics over time, including per-step normalized traces for convergence."""
        if not hasattr(self, 'data'):
            self.load_data()
        
        # Verify columns exist in at least one dataframe
        have_any = any(('EFE_Best' in df.columns or 'EFE_Mean' in df.columns) for df in self.data.values())
        if not have_any:
            logging.info("No EFE columns found in data; skipping EFE plots")
            return
        
        logging.info("Creating EFE over time plots...")
        
        # Colors for different discretizations
        colors = plt.cm.plasma(np.linspace(0, 1, len(self.data)))
        
        # Figure 1: Raw EFE over time
        fig1, axes1 = plt.subplots(1, 2, figsize=(16, 6))
        fig1.suptitle('EFE over Time Across Discretizations', fontsize=16)
        
        ax_best = axes1[0]
        ax_mean = axes1[1]
        
        for i, (num_states, df) in enumerate(sorted(self.data.items())):
            time = df['Time'].values if 'Time' in df.columns else np.arange(len(df))
            if 'EFE_Best' in df.columns:
                ax_best.plot(time, df['EFE_Best'].values, label=f'{num_states} states', color=colors[i], alpha=0.85)
            if 'EFE_Mean' in df.columns:
                ax_mean.plot(time, df['EFE_Mean'].values, label=f'{num_states} states', color=colors[i], alpha=0.85)
        
        ax_best.set_title('EFE Best (per step)')
        ax_best.set_xlabel('Time (s)')
        ax_best.set_ylabel('EFE')
        ax_best.grid(True, alpha=0.3)
        ax_best.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        ax_mean.set_title('EFE Mean (per step)')
        ax_mean.set_xlabel('Time (s)')
        ax_mean.set_ylabel('EFE')
        ax_mean.grid(True, alpha=0.3)
        ax_mean.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        if save:
            out1 = os.path.join(self.efe_dir, 'efe_over_time.png')
            plt.savefig(out1, dpi=300, bbox_inches='tight')
            logging.info(f"EFE over time plot saved to {out1}")
        
        # Figure 2: Normalized (cumulative mean) EFE for convergence visualization
        fig2, axes2 = plt.subplots(1, 2, figsize=(16, 6))
        fig2.suptitle('Normalized EFE (cumulative mean) for Convergence', fontsize=16)
        
        ax_best_n = axes2[0]
        ax_mean_n = axes2[1]
        
        for i, (num_states, df) in enumerate(sorted(self.data.items())):
            if len(df) == 0:
                continue
            time = df['Time'].values if 'Time' in df.columns else np.arange(len(df))
            if 'EFE_Best' in df.columns:
                best = df['EFE_Best'].values.astype(float)
                cum_best = np.cumsum(best) / (np.arange(len(best)) + 1)
                ax_best_n.plot(time, cum_best, label=f'{num_states} states', color=colors[i], alpha=0.85)
            if 'EFE_Mean' in df.columns:
                meanv = df['EFE_Mean'].values.astype(float)
                cum_mean = np.cumsum(meanv) / (np.arange(len(meanv)) + 1)
                ax_mean_n.plot(time, cum_mean, label=f'{num_states} states', color=colors[i], alpha=0.85)
        
        ax_best_n.set_title('EFE Best (cumulative mean)')
        ax_best_n.set_xlabel('Time (s)')
        ax_best_n.set_ylabel('Normalized EFE')
        ax_best_n.grid(True, alpha=0.3)
        ax_best_n.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        ax_mean_n.set_title('EFE Mean (cumulative mean)')
        ax_mean_n.set_xlabel('Time (s)')
        ax_mean_n.set_ylabel('Normalized EFE')
        ax_mean_n.grid(True, alpha=0.3)
        ax_mean_n.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        if save:
            out2 = os.path.join(self.efe_dir, 'efe_normalized_over_time.png')
            plt.savefig(out2, dpi=300, bbox_inches='tight')
            logging.info(f"EFE normalized over time plot saved to {out2}")

    def plot_entropy_over_time(self, save: bool = True) -> None:
        """Plot entropy of q(s) and q(π) over time (raw and normalized)."""
        if not hasattr(self, 'data'):
            self.load_data()
        
        have_state = any('StateEntropy' in df.columns for df in self.data.values())
        have_policy = any('PolicyEntropy' in df.columns for df in self.data.values())
        if not (have_state or have_policy):
            logging.info("No entropy columns found in data; skipping entropy plots")
            return
        
        logging.info("Creating entropy over time plots...")
        colors = plt.cm.cividis(np.linspace(0, 1, len(self.data)))
        
        # Raw entropies
        fig1, axes1 = plt.subplots(1, 2, figsize=(16, 6))
        fig1.suptitle('Entropy over Time', fontsize=16)
        ax_s_raw, ax_p_raw = axes1
        
        for i, (num_states, df) in enumerate(sorted(self.data.items())):
            time = df['Time'].values if 'Time' in df.columns else np.arange(len(df))
            if have_state and 'StateEntropy' in df.columns:
                ax_s_raw.plot(time, df['StateEntropy'].values.astype(float), label=f'{num_states} states', color=colors[i], alpha=0.85)
            if have_policy and 'PolicyEntropy' in df.columns:
                ax_p_raw.plot(time, df['PolicyEntropy'].values.astype(float), label=f'{num_states} states', color=colors[i], alpha=0.85)
        
        ax_s_raw.set_title('State Entropy H[q(s)]')
        ax_s_raw.set_xlabel('Time (s)')
        ax_s_raw.set_ylabel('Entropy (nats)')
        ax_s_raw.grid(True, alpha=0.3)
        ax_s_raw.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        ax_p_raw.set_title('Policy Entropy H[q(π)]')
        ax_p_raw.set_xlabel('Time (s)')
        ax_p_raw.set_ylabel('Entropy (nats)')
        ax_p_raw.grid(True, alpha=0.3)
        ax_p_raw.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        if save:
            out1 = os.path.join(self.entropy_dir, 'entropy_over_time.png')
            plt.savefig(out1, dpi=300, bbox_inches='tight')
            logging.info(f"Entropy over time plot saved to {out1}")
        
        # Normalized state entropy H/ln(K). Policy entropy left raw (Kπ varies across models)
        fig2, ax_s_norm = plt.subplots(1, 1, figsize=(8, 6))
        fig2.suptitle('Normalized State Entropy H[q(s)] / ln(K)', fontsize=16)
        
        for i, (num_states, df) in enumerate(sorted(self.data.items())):
            if have_state and 'StateEntropy' in df.columns:
                time = df['Time'].values if 'Time' in df.columns else np.arange(len(df))
                K = num_states  # number of discrete states for distance factor
                denom = np.log(K) if K > 1 else 1.0
                norm = df['StateEntropy'].values.astype(float) / denom
                ax_s_norm.plot(time, norm, label=f'{num_states} states', color=colors[i], alpha=0.9)
        
        ax_s_norm.set_xlabel('Time (s)')
        ax_s_norm.set_ylabel('Normalized Entropy (0-1)')
        ax_s_norm.grid(True, alpha=0.3)
        ax_s_norm.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        if save:
            out2 = os.path.join(self.entropy_dir, 'entropy_normalized_state.png')
            plt.savefig(out2, dpi=300, bbox_inches='tight')
            logging.info(f"Normalized state entropy plot saved to {out2}")

    def plot_statistical_comparison(self, save: bool = True) -> None:
        """Create statistical comparison plots"""
        if not hasattr(self, 'metrics'):
            self.load_data()
        
        logging.info("Creating statistical comparison plots...")
        
        # Get summary data
        summary_df = self.analyzer.get_summary_table()
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Statistical Performance Comparison Across Discretizations', fontsize=16)
        
        # Plot 1: Headway RMSE
        ax1 = axes[0, 0]
        summary_df['headway_rmse'].plot(kind='bar', ax=ax1, color='skyblue')
        ax1.set_title('Headway RMSE')
        ax1.set_ylabel('RMSE (m)')
        ax1.set_xlabel('Number of States')
        ax1.tick_params(axis='x', rotation=45)
        
        # Plot 2: Headway MAE
        ax2 = axes[0, 1]
        summary_df['headway_mae'].plot(kind='bar', ax=ax2, color='lightcoral')
        ax2.set_title('Headway MAE')
        ax2.set_ylabel('MAE (m)')
        ax2.set_xlabel('Number of States')
        ax2.tick_params(axis='x', rotation=45)
        
        # Plot 3: Velocity RMSE
        ax3 = axes[0, 2]
        summary_df['velocity_velocity_tracking_error'].plot(kind='bar', ax=ax3, color='lightgreen')
        ax3.set_title('Velocity RMSE')
        ax3.set_ylabel('RMSE (m/s)')
        ax3.set_xlabel('Number of States')
        ax3.tick_params(axis='x', rotation=45)
        
        # Plot 4: Control Variance
        ax4 = axes[1, 0]
        summary_df['control_control_variance'].plot(kind='bar', ax=ax4, color='gold')
        ax4.set_title('Control Variance')
        ax4.set_ylabel('Variance')
        ax4.set_xlabel('Number of States')
        ax4.tick_params(axis='x', rotation=45)
        
        # Plot 5: Settling Time
        ax5 = axes[1, 1]
        summary_df['headway_settling_time'].plot(kind='bar', ax=ax5, color='plum')
        ax5.set_title('Settling Time')
        ax5.set_ylabel('Time (s)')
        ax5.set_xlabel('Number of States')
        ax5.tick_params(axis='x', rotation=45)
        
        # Plot 6: Overshoot
        ax6 = axes[1, 2]
        summary_df['headway_max_error'].plot(kind='bar', ax=ax6, color='orange')
        ax6.set_title('Max Headway Error')
        ax6.set_ylabel('Error (m)')
        ax6.set_xlabel('Number of States')
        ax6.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.statistical_dir, 'statistical_comparison.png'), 
                       dpi=300, bbox_inches='tight')
            logging.info(f"Statistical comparison plot saved to {self.statistical_dir}")
        
        # plt.show()  # Commented out for non-interactive backend
    
    def plot_box_plots(self, save: bool = True) -> None:
        """Create box plots for error distributions"""
        if not hasattr(self, 'data'):
            self.load_data()
        
        logging.info("Creating box plots...")
        
        # Prepare data for box plots
        headway_errors = []
        velocity_errors = []
        discretizations = []
        
        for num_states, df in self.data.items():
            headway_error = df['Headway'].values - 15.0
            velocity_error = df['EgoVelocity'].values - df['LeadVelocity'].values
            
            headway_errors.extend(headway_error)
            velocity_errors.extend(velocity_error)
            discretizations.extend([f'{num_states} states'] * len(headway_error))
        
        # Create DataFrame for box plots
        plot_data = pd.DataFrame({
            'Discretization': discretizations,
            'Headway Error (m)': headway_errors,
            'Velocity Error (m/s)': velocity_errors
        })
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('Error Distribution Across Discretizations', fontsize=16)
        
        # Box plot for headway error
        sns.boxplot(data=plot_data, x='Discretization', y='Headway Error (m)', ax=axes[0])
        axes[0].set_title('Headway Error Distribution')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].axhline(y=0, color='red', linestyle='--', alpha=0.7)
        
        # Box plot for velocity error
        sns.boxplot(data=plot_data, x='Discretization', y='Velocity Error (m/s)', ax=axes[1])
        axes[1].set_title('Velocity Error Distribution')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].axhline(y=0, color='red', linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.statistical_dir, 'box_plots.png'), 
                       dpi=300, bbox_inches='tight')
            logging.info(f"Box plots saved to {self.statistical_dir}")
        
        # plt.show()  # Commented out for non-interactive backend
    
    def plot_heatmaps(self, save: bool = True) -> None:
        """Create heatmap visualizations"""
        if not hasattr(self, 'metrics'):
            self.load_data()
        
        logging.info("Creating heatmaps...")
        
        # Get summary data
        summary_df = self.analyzer.get_summary_table()
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Performance Heatmaps', fontsize=16)
        
        # Select key metrics for heatmaps
        metrics_to_plot = [
            ('headway_rmse', 'Headway RMSE'),
            ('headway_mae', 'Headway MAE'),
            ('velocity_velocity_tracking_error', 'Velocity RMSE'),
            ('control_control_variance', 'Control Variance')
        ]
        
        for i, (metric, title) in enumerate(metrics_to_plot):
            ax = axes[i//2, i%2]
            
            # Create heatmap data
            metric_data = summary_df[metric].values.reshape(-1, 1)
            
            # Create heatmap
            im = ax.imshow(metric_data.T, cmap='RdYlBu_r', aspect='auto')
            
            # Set labels
            ax.set_xticks(range(len(summary_df)))
            ax.set_xticklabels(summary_df.index)
            ax.set_yticks([0])
            ax.set_yticklabels([title])
            
            # Add colorbar
            plt.colorbar(im, ax=ax)
            
            # Add text annotations
            for j, value in enumerate(metric_data.flatten()):
                ax.text(j, 0, f'{value:.3f}', ha='center', va='center', 
                       color='white' if value > metric_data.mean() else 'black')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.heatmap_dir, 'performance_heatmaps.png'), 
                       dpi=300, bbox_inches='tight')
            logging.info(f"Heatmaps saved to {self.heatmap_dir}")
        
        # plt.show()  # Commented out for non-interactive backend
    
    def create_dashboard(self, save: bool = True) -> None:
        """Create comprehensive dashboard"""
        if not hasattr(self, 'metrics'):
            self.load_data()
        
        logging.info("Creating performance dashboard...")
        
        # Create large figure
        fig = plt.figure(figsize=(20, 16))
        fig.suptitle('Performance Analysis Dashboard', fontsize=20, fontweight='bold')
        
        # Create grid layout
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
        
        # Get summary data
        summary_df = self.analyzer.get_summary_table()
        
        # Plot 1: Headway RMSE (top-left)
        ax1 = fig.add_subplot(gs[0, 0])
        summary_df['headway_rmse'].plot(kind='bar', ax=ax1, color='skyblue')
        ax1.set_title('Headway RMSE', fontweight='bold')
        ax1.set_ylabel('RMSE (m)')
        ax1.tick_params(axis='x', rotation=45)
        
        # Plot 2: Velocity Tracking Error (top-center-left)
        ax2 = fig.add_subplot(gs[0, 1])
        summary_df['velocity_velocity_tracking_error'].plot(kind='bar', ax=ax2, color='lightcoral')
        ax2.set_title('Velocity Tracking Error', fontweight='bold')
        ax2.set_ylabel('Error (m/s)')
        ax2.tick_params(axis='x', rotation=45)
        
        # Plot 3: Control Variance (top-center-right)
        ax3 = fig.add_subplot(gs[0, 2])
        summary_df['control_control_variance'].plot(kind='bar', ax=ax3, color='gold')
        ax3.set_title('Control Variance', fontweight='bold')
        ax3.set_ylabel('Variance')
        ax3.tick_params(axis='x', rotation=45)
        
        # Plot 4: Settling Time (top-right)
        ax4 = fig.add_subplot(gs[0, 3])
        summary_df['headway_settling_time'].plot(kind='bar', ax=ax4, color='plum')
        ax4.set_title('Settling Time', fontweight='bold')
        ax4.set_ylabel('Time (s)')
        ax4.tick_params(axis='x', rotation=45)
        
        # Plot 5: Time series - Headway (middle-left, spans 2 columns)
        ax5 = fig.add_subplot(gs[1, :2])
        colors = plt.cm.viridis(np.linspace(0, 1, len(self.data)))
        for i, (num_states, df) in enumerate(self.data.items()):
            time = df['Time'].values
            headway = df['Headway'].values
            ax5.plot(time, headway, label=f'{num_states} states', color=colors[i], alpha=0.8)
        ax5.axhline(y=15.0, color='red', linestyle='--', alpha=0.7, label='Target')
        ax5.set_title('Headway Tracking Over Time', fontweight='bold')
        ax5.set_xlabel('Time (s)')
        ax5.set_ylabel('Headway (m)')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # Plot 6: Time series - Velocity (middle-right, spans 2 columns)
        ax6 = fig.add_subplot(gs[1, 2:])
        for i, (num_states, df) in enumerate(self.data.items()):
            time = df['Time'].values
            ego_velocity = df['EgoVelocity'].values
            ax6.plot(time, ego_velocity, label=f'{num_states} states', color=colors[i], alpha=0.8)
        ax6.set_title('Ego Velocity Over Time', fontweight='bold')
        ax6.set_xlabel('Time (s)')
        ax6.set_ylabel('Velocity (m/s)')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # Plot 7: Box plot - Headway Error (bottom-left, spans 2 columns)
        ax7 = fig.add_subplot(gs[2, :2])
        headway_errors = []
        discretizations = []
        for num_states, df in self.data.items():
            headway_error = df['Headway'].values - 15.0
            headway_errors.extend(headway_error)
            discretizations.extend([f'{num_states} states'] * len(headway_error))
        
        plot_data = pd.DataFrame({
            'Discretization': discretizations,
            'Headway Error (m)': headway_errors
        })
        
        sns.boxplot(data=plot_data, x='Discretization', y='Headway Error (m)', ax=ax7)
        ax7.set_title('Headway Error Distribution', fontweight='bold')
        ax7.tick_params(axis='x', rotation=45)
        ax7.axhline(y=0, color='red', linestyle='--', alpha=0.7)
        
        # Plot 8: Performance Summary Table (bottom-right, spans 2 columns)
        ax8 = fig.add_subplot(gs[2:, 2:])
        ax8.axis('off')
        
        # Create summary table
        try:
            # Try to use available columns
            available_cols = []
            col_mapping = {
                'headway_rmse': 'Headway RMSE',
                'headway_mae': 'Headway MAE', 
                'velocity_velocity_tracking_error': 'Velocity RMSE',
                'velocity_velocity_tracking_error': 'Velocity RMSE',
                'control_control_variance': 'Control Var'
            }
            
            for col, display_name in col_mapping.items():
                if col in summary_df.columns:
                    available_cols.append(col)
            
            if available_cols:
                table_data = summary_df[available_cols].round(3)
                table_data.columns = [col_mapping[col] for col in available_cols]
            else:
                # Fallback to first few numeric columns
                numeric_cols = summary_df.select_dtypes(include=[np.number]).columns[:4]
                table_data = summary_df[numeric_cols].round(3)
                table_data.columns = [col.replace('_', ' ').title() for col in numeric_cols]
                
        except Exception as e:
            logging.error(f"Table creation error: {e}")
            logging.error(f"Available columns: {list(summary_df.columns)}")
            # Use first few columns as fallback
            table_data = summary_df.iloc[:, :4].round(3)
            table_data.columns = [f'Metric {i+1}' for i in range(len(table_data.columns))]
        
        # Create table
        table = ax8.table(cellText=table_data.values,
                         rowLabels=table_data.index,
                         colLabels=table_data.columns,
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        
        # Highlight best performance
        for i, col in enumerate(['headway_rmse', 'headway_mae', 'velocity_velocity_tracking_error']):
            best_idx = table_data[col].idxmin()
            best_row = list(table_data.index).index(best_idx)
            table[(best_row+1, i)].set_facecolor('lightgreen')
        
        ax8.set_title('Performance Summary', fontweight='bold', pad=20)
        
        if save:
            plt.savefig(os.path.join(self.dashboard_dir, 'performance_dashboard.png'), 
                       dpi=300, bbox_inches='tight')
            logging.info(f"Dashboard saved to {self.dashboard_dir}")
        
        # plt.show()  # Commented out for non-interactive backend
    
    def generate_all_plots(self) -> None:
        """Generate all types of plots"""
        logging.info("Generating all performance plots...")
        
        self.plot_time_series()
        self.plot_statistical_comparison()
        self.plot_box_plots()
        self.plot_heatmaps()
        self.plot_efe_over_time()
        self.plot_entropy_over_time()
        self.create_dashboard()
        
        logging.info("All plots generated successfully!")

def main():
    """Main function to generate all plots"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate performance analysis plots')
    parser.add_argument('--data_dir', default='results/data',
                       help='Directory containing CSV files')
    parser.add_argument('--output_dir', default='results/plots',
                       help='Output directory for plots')
    parser.add_argument('--plot_type', choices=['all', 'timeseries', 'statistical', 
                                               'box', 'heatmap', 'dashboard'],
                       default='all', help='Type of plots to generate')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Create plotter
    plotter = PerformancePlotter(args.data_dir, args.output_dir)
    
    try:
        if args.plot_type == 'all':
            plotter.generate_all_plots()
        elif args.plot_type == 'timeseries':
            plotter.plot_time_series()
        elif args.plot_type == 'statistical':
            plotter.plot_statistical_comparison()
        elif args.plot_type == 'box':
            plotter.plot_box_plots()
        elif args.plot_type == 'heatmap':
            plotter.plot_heatmaps()
        elif args.plot_type == 'dashboard':
            plotter.create_dashboard()
        
        logging.info(f"Plots saved to {args.output_dir}")
        
    except Exception as e:
        logging.error(f"Plot generation failed: {e}")
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main())
