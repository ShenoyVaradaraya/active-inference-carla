# Adaptive Headway Controller for CARLA

An adaptive headway maintenance system using active inference (PyMDP) for autonomous vehicle following in the CARLA simulator.

## Overview

This project implements an adaptive cruise control system that maintains a safe following distance behind a lead vehicle using active inference principles. The controller adapts to different driving scenarios and can handle both longitudinal (speed) and lateral (steering) control.

## Features

- **Active Inference Control**: Uses PyMDP for probabilistic decision-making
- **Adaptive Parameters**: Dynamically adjusts control parameters based on performance
- **Dual Mode Control**: Switches between normal and catch-up modes
- **Online Learning**: Updates model parameters (A, B, D matrices) during runtime
- **Path Following**: Tracks and follows the lead vehicle's trajectory
- **Lane Centering**: Maintains position within the lane
- **Real-time Visualization**: Camera view with performance metrics
- **Video Recording**: Automatically records simulation runs
- **Performance Logging**: CSV output with detailed metrics

## Requirements

### System Requirements
- Python 3.7+
- CARLA Simulator 0.9.13+ (tested with 0.9.13)
- Windows or Linux

### Python Dependencies

```bash
pip install numpy
pip install pygame
pip install opencv-python
pip install inferactively-pymdp  # or pymdp
pip install carla  # CARLA Python API
```

## Installation

1. **Install CARLA Simulator**
   - Download from [CARLA Releases](https://github.com/carla-simulator/carla/releases)
   - Extract to a directory (e.g., `C:\CARLA` or `~/CARLA`)

2. **Clone or Download This Project**
   ```bash
   git clone <repository-url>
   cd adaptive-headway-controller
   ```

3. **Install Python Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify CARLA Python API Path**
   - The script looks for the CARLA .egg file in `../carla/dist/`
   - Update the path in `main.py` if your CARLA installation is elsewhere

## File Structure

```
.
├── main.py                          # Main simulation script
├── adaptive_aif.py                  # Longitudinal control only
├── adaptive_aif_with_steering.py    # Longitudinal + lateral control
├── lead_vehicle_controller.py       # Lead vehicle behavior patterns
├── visualization.py                 # Visualization and video recording
├── README.md                        # This file
```

## Running the Simulation

### Step 1: Start CARLA Server

Open a terminal and start the CARLA server:

**Windows:**
```bash
cd C:\CARLA\
CarlaUE4.exe -quality-level=Low -fps=20
```

**Linux:**
```bash
cd ~/CARLA/
./CarlaUE4.sh -quality-level=Low -fps=20
```

**Optional Server Arguments:**
- `-quality-level=Low`: Better performance (use `Epic` for better graphics)
- `-fps=20`: Limit frame rate
- `-windowed`: Run in windowed mode
- `-ResX=800 -ResY=600`: Set resolution

### Step 2: Run the Controller

In a new terminal, navigate to the project directory and run:

```bash
python3 main.py
```

### Command Line Arguments

```bash
python3 main.py [OPTIONS]
```

**Options:**

| Argument | Description | Default |
|----------|-------------|---------|
| `--host` | CARLA server IP address | `127.0.0.1` |
| `--port` | CARLA server port | `2000` |
| `--scenario` | CARLA map to use | `town03` |
| `--adaptive` | Enable adaptive control | `False` |
| `--duration` | Simulation duration (seconds) | `200` |
| `--num_states` | Number of states for discretization | `51` |

**Examples:**

```bash
# Basic run with default settings
python3 main.py

# Run for 300 seconds with 101 states
python3 main.py --duration 300 --num_states 101
```

## Understanding the Output

### Console Output

The script prints:
- Connection status
- Simulation progress
- Turn detection events
- Computational timing statistics
- Data file locations

### Generated Files

1. **CSV Data File**: `headway_data_states{N}_{timestamp}.csv`
   - Contains step-by-step metrics:
     - Headway distance
     - Velocities and accelerations
     - Steering angles
     - Adaptive parameters
     - Expected Free Energy (EFE)
     - Entropies (state and policy)
     - Computation times

2. **Timing Summary**: `timing_summary_states{N}_{timestamp}.txt`
   - Statistical analysis of computation times
   - Mean, std dev, min, max, median

3. **Video Recording**: `output_videos/headway_recording_{timestamp}.mp4`
   - Combined view of camera feed and visualization dashboard
   - 30 FPS MP4 format

## Visualization Dashboard

The visualization window shows:

### Left Panel (Camera View)
- Third-person view following the ego vehicle
- Real-time simulation rendering

### Right Panel (Metrics Dashboard)

1. **HUD (Top)**
   - Headway distance and error
   - Vehicle velocities and accelerations
   - Adaptive parameters (smoothing, dip factor, acc scaling)
   - Control mode (Normal/Catchup)

2. **Path Visualization (Middle)**
   - Top-down view with compass directions
   - Blue circle: Ego vehicle
   - Red circle: Lead vehicle
   - Yellow line: Connection/distance
   - 3D distance measurement

3. **Performance Plots (Bottom)**
   - Top graph: Headway over time (green) vs target (yellow)
   - Bottom graph: Velocities (blue=ego, red=lead)

## Configuration

### Modifying Controller Parameters

Edit the controller initialization in `main.py`:

```python
controller = AdaptiveHeadwayController(
    ego_vehicle, 
    lead_vehicle, 
    target_headway=15.0,      # Target following distance (meters)
    adaptive=True,            # Enable adaptive control
    time_step=0.1,            # Simulation time step (seconds)
    num_states=51             # State space discretization
)
```

### Changing Lead Vehicle Behavior

In `main.py`, modify the Traffic Manager settings:

```python
# Speed adjustment (-20 = 20% below speed limit)
traffic_manager.vehicle_percentage_speed_difference(lead_vehicle, -20.0)

# Lane change behavior
traffic_manager.auto_lane_change(lead_vehicle, False)  # Disable lane changes
```

### Spawn Location

Change the spawn point index in `main.py`:

```python
spawn_point = spawn_points[104]  # Change index for different starting positions
```

**Recommended spawn points:**
- Town03: Index 104
- Town01: Index 83

## Troubleshooting

### Connection Issues

**Problem**: "RuntimeError: time-out of 10000ms while waiting for the simulator"

**Solutions:**
1. Ensure CARLA server is running before starting the script
2. Check if another process is using port 2000
3. Increase timeout in `main.py`:
   ```python
   client.set_timeout(30.0)  # Increase from 10.0
   ```

### Performance Issues

**Problem**: Simulation running slowly or lagging

**Solutions:**
1. Reduce CARLA graphics quality:
   ```bash
   CarlaUE4.exe -quality-level=Low
   ```
2. Lower resolution:
   ```bash
   CarlaUE4.exe -ResX=800 -ResY=600
   ```
3. Disable video recording by setting `record=False` in `main.py`

### Import Errors

**Problem**: "ModuleNotFoundError: No module named 'carla'"

**Solutions:**
1. Verify CARLA Python API path in `main.py`
2. Manually add CARLA to Python path:
   ```python
   sys.path.append('C:/CARLA/PythonAPI/carla/dist/carla-0.9.13-py3.7-win-amd64.egg')
   ```

### PyMDP Issues

**Problem**: Issues with PyMDP installation

**Solutions:**
1. Try the maintained fork:
   ```bash
   pip install inferactively-pymdp
   ```
2. Or install from source:
   ```bash
   git clone https://github.com/infer-actively/pymdp
   cd pymdp
   pip install -e .
   ```

## Acknowledgments

- CARLA Simulator Team
- PyMDP Development Team
- Active Inference Community
- Minnesota Robotics Institute
- Center of Transportation Studies University of Minnesota Twin Cities
