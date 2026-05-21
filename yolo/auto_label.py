from ultralytics import YOLO
from ultralytics.data.annotator import auto_annotate
from IPython.display import Image
import cv2 
import time

# Train YOLOv8n-obb model
print("Loading YOLOv11n-obb model...")
model = YOLO('weights/yolov8n-obb.pt')  # Load model

print(model.args)
print("Starting training...")
results = model.train(data='dataset/data.yaml', epochs=100, imgsz=640, device='cuda')  # Train model
print("Training completed!")
print(results.args)
metrics = model.val()  # Validate model
print("Validation completed!")

# Load the best trained model
# After training, the model is already updated, but we'll load the best weights explicitly
import os
from pathlib import Path
best_model_path = Path(results.save_dir) / 'weights' / 'best.pt'
if best_model_path.exists():
    print(f"Loading best model from: {best_model_path}")
    model = YOLO(str(best_model_path))
else:
    print("Using the trained model directly")

# Run inference on test image
test_image = 'dataset/test/images/18_undistorted_png.rf.6f8fa322ba70575a11917736f8655b13.jpg'
print(f"Running inference on: {test_image}")

# Time the inference
start_time = time.time()
inference = model(test_image, conf=0.2, iou=0.35)  # Inference
end_time = time.time()

# Get inference time from results
inference_time_ms = inference[0].speed['inference']
total_time_ms = (end_time - start_time) * 1000

print(f"Inference time (from model): {inference_time_ms:.2f} ms")
print(f"Total time (including preprocessing/postprocessing): {total_time_ms:.2f} ms")

# Save the result
output_path = 'detections/test_image_inference_yolov8n_obb.jpg'
inference[0].save(output_path)  # Save image
print(f"Result saved to: {output_path}")


