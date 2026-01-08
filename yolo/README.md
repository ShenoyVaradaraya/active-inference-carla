# Fisheye Camera Object Detection System

A complete pipeline for fisheye camera calibration, distortion correction, object detection using YOLOv11-OBB (Oriented Bounding Box), and geographic coordinate transformation for traffic intersection monitoring.

## Overview

This system processes fisheye camera footage to:
1. **Calibrate** fisheye lens distortion using chessboard patterns
2. **Undistort** images and videos to remove fisheye distortion
3. **Detect objects** (particularly vehicles and pedestrians) using YOLOv11-OBB
4. **Transform coordinates** between pixel space and geographic coordinates (lat/lon, State Plane Coordinates)
5. **Highlight crossing events** at traffic intersections with polygon-based region detection

## Features

- **Fisheye Camera Calibration**: Accurate lens distortion modeling
- **Batch Image/Video Undistortion**: Process entire datasets efficiently
- **YOLOv11-OBB Training**: Train oriented bounding box detection models
- **Real-time Inference**: Fast object detection with timing metrics
- **Geographic Transformation**: Pixel ↔ Lat/Lon ↔ State Plane Coordinates
- **Intersection Monitoring**: Detect objects crossing predefined regions
- **Video Output**: Generate annotated videos with detection results

## Project Structure

```
.
├── auto_label.py        # YOLOv11-OBB training and inference
├── calibrator.py        # Fisheye calibration and undistortion
├── GeoPixelTransformer.py  # Geographic coordinate transformations
├── highlight_crossing.py   # Intersection crossing detection
├── dataset/                            # Training dataset
│   ├── data.yaml                       # Dataset configuration
│   ├── train/                          # Training images and labels
│   ├── valid/                          # Validation images and labels
│   └── test/                           # Test images
├── dataset_versions/                   # Alternative dataset versions
├── weights/                            # Model weights
├── data/                               # Geographic reference data
│   └── Portland_66th_GE_Points.xlsx    # Ground control points
├── detections/                         # Detection results
└── README.md                           # This file
```

## Requirements

### System Requirements
- Python 3.8+
- CUDA-compatible GPU (recommended for training/inference)
- 8GB+ RAM (16GB+ for training)

### Python Dependencies

```bash
pip install ultralytics
pip install opencv-python
pip install numpy
pip install pandas
pip install pyproj
pip install cvzone
pip install openpyxl
pip install tqdm
```

Or install all at once:

```bash
pip install ultralytics opencv-python numpy pandas pyproj cvzone openpyxl tqdm
```


### 1. Train YOLOv11-OBB Model

#### Step 1: Prepare Dataset

Organize your dataset in YOLO format:

```
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    └── images/
```

**data.yaml example:**
```yaml
path: dataset
train: train/images
val: valid/images
test: test/images

names:
  0: vehicle
  1: pedestrian
  2: bicycle
```

#### Step 2: Train Model

```bash
python 1767855605843_auto_label.py
```

**Training Configuration:**
- **Model**: YOLOv11n-OBB (pre-trained weights from `weights/yolo11n-obb.pt`)
- **Epochs**: 100
- **Image Size**: 640×640
- **Device**: CUDA (GPU)

**Training Output:**
- Model saved to `runs/obb/train{N}/weights/best.pt`
- Metrics logged during training
- Validation results after training

#### Step 3: Run Inference

The script automatically runs inference on a test image after training:

```python
test_image = 'dataset/test/images/18_undistorted_png.rf.6f8fa322ba70575a11917736f8655b13.jpg'
inference = model(test_image, conf=0.2, iou=0.35)
```

**Inference Output:**
- Detection results saved to `detections/test_image_inference_yolov8n_obb.jpg`
- Inference timing metrics printed to console

### 2. Geographic Coordinate Transformation

Transform between pixel coordinates, lat/lon, and State Plane Coordinates.

**Coordinate Systems Supported:** 
- **WGS84 (EPSG:4326)**: Latitude/Longitude
- **Web Mercator (EPSG:3857)**: For pixel mapping
- **UTM Zone 15N (EPSG:26915)**: Universal Transverse Mercator
- **Minnesota State Plane (ESRI:103389)**: State Plane Coordinates in feet

### 3. Intersection Crossing Detection

Monitor specific regions at intersections and detect when objects cross them.

```bash
python highlight_crossing.py
```

**Features:**
- **Polygon-based regions**: Define left, right, top, bottom crossing zones
- **Real-time tracking**: Uses YOLO tracking to follow objects
- **Visual feedback**: Highlights detected crossings with colored boxes
- **Video output**: Saves annotated video with crossing events

**Customizing Detection Regions:**

Edit the polygon coordinates in the script:

```python
# Define crossing zones (x, y coordinates)
left = [(191,259), (223,459), (84,465), (52,333)]
right = [(402,207), (532,171), (596,256), (488,351)]
top = [(214,232), (195,131), (287,101), (349,173)]
bottom = [(445,407), (454,537), (331,596), (263,471)]
```

**Detection Logic:**
- Object center point (cx, cy) is calculated from bounding box
- `cv2.pointPolygonTest()` checks if center is inside any polygon
- If inside any zone, object is highlighted and labeled

## Dataset Management

### Switching Between Dataset Versions

The project supports multiple dataset versions stored in `dataset_versions/`.



## Model Weight Management

### Available Weights

The `weights/` directory contains all the weights of the models used.


### Using Different Weights

**For Training:**

```python
# In 1767855605843_auto_label.py
model = YOLO('weights/yolo11n-obb.pt')  # Start from pre-trained
# or
model = YOLO('weights/best.pt')         # Continue training
```

**For Inference:**

```python
# In 1767855605844_highlight_crossing.py
model = YOLO("weights/best.pt")         # Use your trained model
# or
model = YOLO("runs/obb/train26/weights/best.pt")  # Use specific run
```

## Performance Optimization

### Inference Speed

**CPU Inference:**
```python
model = YOLO('weights/best.pt')
results = model(image, device='cpu')
```

**GPU Inference:**
```python
model = YOLO('weights/best.pt')
results = model(image, device='cuda')  # or 'cuda:0', 'cuda:1', etc.
```

### Batch Processing

For processing multiple images:

```python
images = ['image1.jpg', 'image2.jpg', 'image3.jpg']
results = model(images, conf=0.2, iou=0.35)
```

### Confidence and IOU Thresholds

Adjust for accuracy vs. speed:

```python
# Higher confidence = fewer detections, higher precision
results = model(image, conf=0.5, iou=0.45)

# Lower confidence = more detections, lower precision
results = model(image, conf=0.2, iou=0.35)
```

## Configuration

### Calibration Parameters


### Camera Reference Point

Edit in `GeoPixelTransformer.py`:

```python
self.cam_pole_lat, self.cam_pole_lon = 44.88354957, -93.26783915
```

### Detection Zones

For intersection monitoring, adjust polygon coordinates to match your camera view:

```python
# Fine-tune by running the script and using mouse callback
# Uncomment these lines to get coordinates:
# def RGB(event, x, y, flags, param):
#     if event == cv2.EVENT_MOUSEMOVE:
#         point = [x, y]
#         print(point)
```

## Acknowledgments

- **Ultralytics YOLOv11**: Object detection framework
- **OpenCV**: Computer vision library
- **PyProj**: Coordinate transformation library
- Minnesota Robotics Institute
- Center of Transportation Studies University of Minnesota Twin Cities


## Additional Resources

- [YOLOv11 Documentation](https://docs.ultralytics.com/)
- [OpenCV Fisheye Calibration](https://docs.opencv.org/master/db/d58/group__calib3d__fisheye.html)
- [State Plane Coordinate System](https://en.wikipedia.org/wiki/State_Plane_Coordinate_System)
- [PyProj Documentation](https://pyproj4.github.io/pyproj/)
