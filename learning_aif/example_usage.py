#!/usr/bin/env python

"""
Example Usage of Discretization Analysis System
-----------------------------------------------
Demonstrates how to use the analysis tools for different scenarios.
"""

import os
import sys
import subprocess
import logging

def example_1_basic_analysis():
    """Example 1: Basic analysis with default parameters"""
    print("="*60)
    print("EXAMPLE 1: Basic Analysis")
    print("="*60)
    
    # Run complete analysis pipeline
    cmd = [sys.executable, 'run_analysis.py']
    
    print("Running basic analysis with default parameters...")
    print("This will test discretizations: [21, 31, 41, 51, 61, 71, 81]")
    print("Duration: 200 seconds per simulation")
    print("Adaptive controller: enabled")
    
    try:
        result = subprocess.run(cmd, check=True)
        print("✓ Basic analysis completed successfully!")
        print("Check results/ directory for outputs")
    except subprocess.CalledProcessError as e:
        print(f"✗ Analysis failed: {e}")

def example_2_custom_discretizations():
    """Example 2: Custom discretization range"""
    print("\n" + "="*60)
    print("EXAMPLE 2: Custom Discretization Range")
    print("="*60)
    
    # Test a custom range of discretizations
    cmd = [
        sys.executable, 'run_analysis.py',
        '--num_states_list', '15', '25', '35', '45', '55', '65', '75',
        '--duration', '150'  # Shorter duration for testing
    ]
    
    print("Testing custom discretizations: [15, 25, 35, 45, 55, 65, 75]")
    print("Duration: 150 seconds per simulation")
    
    try:
        result = subprocess.run(cmd, check=True)
        print("✓ Custom analysis completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"✗ Analysis failed: {e}")

def example_3_non_adaptive():
    """Example 3: Non-adaptive controller comparison"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Non-Adaptive Controller")
    print("="*60)
    
    # Run with non-adaptive controller
    cmd = [
        sys.executable, 'run_analysis.py',
        '--num_states_list', '21', '31', '51', '71',
        '--duration', '100',
        '--adaptive'  # This enables adaptive mode, but we want non-adaptive
    ]
    
    print("Testing non-adaptive controller...")
    print("Note: Remove --adaptive flag to test non-adaptive mode")
    
    # Actually run without adaptive flag
    cmd = [
        sys.executable, 'run_analysis.py',
        '--num_states_list', '21', '31', '51', '71',
        '--duration', '100'
    ]
    
    try:
        result = subprocess.run(cmd, check=True)
        print("✓ Non-adaptive analysis completed!")
    except subprocess.CalledProcessError as e:
        print(f"✗ Analysis failed: {e}")

def example_4_individual_components():
    """Example 4: Using individual components"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Individual Components")
    print("="*60)
    
    print("Step 1: Run batch simulations...")
    cmd1 = [
        sys.executable, 'batch_runner.py',
        '--num_states_list', '21', '31', '51',
        '--duration', '100'
    ]
    
    try:
        result1 = subprocess.run(cmd1, check=True)
        print("✓ Batch simulations completed")
    except subprocess.CalledProcessError as e:
        print(f"✗ Batch simulations failed: {e}")
        return
    
    print("\nStep 2: Run analysis...")
    cmd2 = [sys.executable, 'analysis.py']
    
    try:
        result2 = subprocess.run(cmd2, check=True)
        print("✓ Analysis completed")
    except subprocess.CalledProcessError as e:
        print(f"✗ Analysis failed: {e}")
        return
    
    print("\nStep 3: Generate plots...")
    cmd3 = [sys.executable, 'plot_analysis.py']
    
    try:
        result3 = subprocess.run(cmd3, check=True)
        print("✓ Plotting completed")
    except subprocess.CalledProcessError as e:
        print(f"✗ Plotting failed: {e}")

def example_5_plotting_only():
    """Example 5: Generate plots from existing data"""
    print("\n" + "="*60)
    print("EXAMPLE 5: Plotting from Existing Data")
    print("="*60)
    
    # Check if data exists
    if not os.path.exists('results/data'):
        print("No existing data found. Run simulations first.")
        return
    
    # Generate specific plot types
    plot_types = ['timeseries', 'statistical', 'box', 'heatmap', 'dashboard']
    
    for plot_type in plot_types:
        print(f"Generating {plot_type} plots...")
        cmd = [
            sys.executable, 'plot_analysis.py',
            '--plot_type', plot_type
        ]
        
        try:
            result = subprocess.run(cmd, check=True)
            print(f"✓ {plot_type} plots generated")
        except subprocess.CalledProcessError as e:
            print(f"✗ {plot_type} plotting failed: {e}")

def example_6_quick_test():
    """Example 6: Quick test with minimal parameters"""
    print("\n" + "="*60)
    print("EXAMPLE 6: Quick Test")
    print("="*60)
    
    # Very quick test with just 2 discretizations
    cmd = [
        sys.executable, 'run_analysis.py',
        '--num_states_list', '21', '51',  # Just 2 discretizations
        '--duration', '50',  # Very short duration
        '--delay', '2'  # Short delay between runs
    ]
    
    print("Running quick test with minimal parameters...")
    print("Discretizations: [21, 51]")
    print("Duration: 50 seconds each")
    print("This is useful for testing the system setup")
    
    try:
        result = subprocess.run(cmd, check=True)
        print("✓ Quick test completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"✗ Quick test failed: {e}")

def main():
    """Run all examples"""
    print("DISCRETIZATION ANALYSIS - EXAMPLE USAGE")
    print("="*60)
    print("This script demonstrates various ways to use the analysis system.")
    print("Choose an example to run:")
    print()
    print("1. Basic Analysis (default parameters)")
    print("2. Custom Discretization Range")
    print("3. Non-Adaptive Controller")
    print("4. Individual Components")
    print("5. Plotting from Existing Data")
    print("6. Quick Test")
    print("0. Exit")
    print()
    
    while True:
        try:
            choice = input("Enter your choice (0-6): ").strip()
            
            if choice == '0':
                print("Goodbye!")
                break
            elif choice == '1':
                example_1_basic_analysis()
            elif choice == '2':
                example_2_custom_discretizations()
            elif choice == '3':
                example_3_non_adaptive()
            elif choice == '4':
                example_4_individual_components()
            elif choice == '5':
                example_5_plotting_only()
            elif choice == '6':
                example_6_quick_test()
            else:
                print("Invalid choice. Please enter 0-6.")
                continue
            
            print("\n" + "="*60)
            print("Example completed. Choose another or exit.")
            print("="*60)
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == '__main__':
    main()


