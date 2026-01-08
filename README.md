# Multi-Project Research Repository

A comprehensive repository containing three major projects: Active Inference controllers for autonomous vehicles, and fisheye camera-based object detection systems.

## Repository Structure

```
.
├── learning_aif/                    # Active Inference with Online Learning
│   ├── adaptive_aif.py
│   ├── adaptive_aif_with_steering.py
│   ├── main.py
│   ├── visualization.py
│   ├── lead_vehicle_controller.py
│   └── README.md
│
├── no_learning_aif/                 # Active Inference without Learning
│   ├── adaptive_aif.py
│   ├── adaptive_aif_with_steering.py
│   ├── main.py
│   ├── visualization.py
│   ├── lead_vehicle_controller.py
│   └── README.md
│
├── yolo/                            # Fisheye Object Detection System
│   ├── auto_label.py
│   ├── calibrator.py
│   ├── GeoPixelTransformer.py
│   ├── highlight_crossing.py
│   ├── dataset/
│   ├── dataset_versions/
│   ├── weights/
│   └── README.md
│
├── README.md                        # This file
└── requirements.txt                 # All dependencies
```

## Projects Overview

### 1. Active Inference with Online Learning (`learning_aif/`)

**Description:** Advanced adaptive cruise control system using active inference with PyMDP online learning for autonomous vehicle headway maintenance in CARLA simulator.

**Key Features:**
- Online learning of A, B, D matrices using Dirichlet posteriors
- Configurable state space discretization
- Computational timing analysis
- Expected Free Energy (EFE) and entropy metrics
- Both longitudinal and lateral control variants

**Use Cases:**
- Research on adaptive control systems
- Active inference experiments with learning
- Autonomous vehicle behavior modeling
- Real-time parameter adaptation studies

**Quick Start:**
```bash
cd learning_aif/
python3 main.py --num_states 51 --duration 200
```

📖 **[Full Documentation](learning_aif/README.md)**

---

### 2. Active Inference without Learning (`no_learning_aif/`)

**Description:** Simplified active inference controller for headway maintenance without online learning, offering faster execution and simpler implementation.

**Key Features:**
- Fixed state space discretization
- No online learning overhead
- Faster execution time
- Dual-mode control (normal/catchup)
- Both longitudinal-only and longitudinal+lateral variants

**Use Cases:**
- Real-time control applications
- Baseline comparisons for learning systems
- Embedded systems with limited resources
- Educational demonstrations

**Quick Start:**
```bash
cd no_learning_aif/
python3 main.py  --duration 200
```

📖 **[Full Documentation](no_learning_aif/README.md)**

---

### 3. Fisheye Object Detection System (`yolo/`)

**Description:** Complete pipeline for fisheye camera calibration, distortion correction, and object detection using YOLOv11-OBB for traffic intersection monitoring.

**Key Features:**
- Fisheye camera calibration and undistortion
- YOLOv11-OBB training and inference
- Geographic coordinate transformations (Pixel ↔ Lat/Lon ↔ State Plane)
- Intersection crossing detection
- Video processing with real-time annotations

**Use Cases:**
- Traffic monitoring and analysis
- Pedestrian detection at intersections
- Geographic coordinate mapping
- Wide-angle camera surveillance

**Quick Start:**
```bash
cd yolo/
python3 auto_label.py  # Train model
python3 highlight_crossing.py  # Run detection
```

📖 **[Full Documentation](yolo/README.md)**

---

## Installation

### Prerequisites

- **Python**: 3.8 or higher
- **CARLA Simulator**: 0.9.13+ (for AIF projects)
- **CUDA**: 11.0+ (recommended for GPU acceleration)
- **Operating System**: Windows 10/11 or Linux

### Clone Repository

```bash
git clone https://github.com/yourusername/research-repo.git
cd active_inference_carla
```

### Install Dependencies

#### Option 1: Install All Dependencies (All Projects)

```bash
pip install -r requirements.txt
```

#### Option 2: Install Per-Project Dependencies

**For Active Inference Projects:**
```bash
pip install numpy pygame opencv-python carla inferactively-pymdp
# or
pip install numpy pygame opencv-python carla pymdp
```

**For YOLO Project:**
```bash
pip install ultralytics opencv-python numpy pandas pyproj cvzone openpyxl tqdm
```

### CARLA Setup (For AIF Projects)

1. Download CARLA 0.9.13+ from [CARLA Releases](https://github.com/carla-simulator/carla/releases)
2. Extract to a directory (e.g., `C:\CARLA` or `~/CARLA`)
3. Verify Python API path in project scripts

## Quick Start Guide

### Running Active Inference with Learning

```bash
# Terminal 1: Start CARLA Server
cd /path/to/CARLA
./CarlaUE4.sh -quality-level=Low

# Terminal 2: Run Controller
cd learning_aif/
python3 main.py --num_states 51 --duration 200
```

### Running Active Inference without Learning

```bash
# Terminal 1: Start CARLA Server
cd /path/to/CARLA
./CarlaUE4.sh -quality-level=Low

# Terminal 2: Run Controller
cd no_learning_aif/
python3 main.py --duration 200
```

### Running YOLO Detection

```bash
cd yolo/

# 1. Calibrate camera
python3 calibrator.py \
    --calibrate \
    --image_dir chessboard_images \
    --save_calibration calibration.json

# 2. Train model
python3 auto_label.py

# 3. Run detection
python3 highlight_crossing.py
```

## Project Dependencies

### Active Inference Projects

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | ≥1.19.0 | Numerical computations |
| pygame | ≥2.0.0 | Visualization |
| opencv-python | ≥4.5.0 | Video recording |
| carla | 0.9.13+ | CARLA simulator API |
| inferactively-pymdp | latest | Active inference (preferred) |
| pymdp | latest | Active inference (alternative) |

### YOLO Project

| Package | Version | Purpose |
|---------|---------|---------|
| ultralytics | ≥8.0.0 | YOLOv11 framework |
| opencv-python | ≥4.5.0 | Image/video processing |
| numpy | ≥1.19.0 | Numerical operations |
| pandas | ≥1.3.0 | Data handling |
| pyproj | ≥3.0.0 | Coordinate transformations |
| cvzone | ≥1.5.0 | Computer vision utilities |
| openpyxl | ≥3.0.0 | Excel file handling |
| tqdm | ≥4.60.0 | Progress bars |

## Documentation

Each project has its own detailed README with:
- Complete setup instructions
- Usage examples
- Configuration options

### Project-Specific READMEs

- **[Learning AIF Documentation](learning_aif/README.md)** - Detailed guide for active inference with learning
- **[No-Learning AIF Documentation](no_learning_aif/README.md)** - Guide for simplified controller
- **[YOLO Documentation](yolo/README.md)** - Complete fisheye detection pipeline



## Acknowledgments

- **CARLA Team**: Open-source autonomous driving simulator
- **Ultralytics**: YOLOv11 object detection framework
- **Active Inference Community**: PyMDP development
- Center of Transportation Studies University of Minnesota Twin Cities


