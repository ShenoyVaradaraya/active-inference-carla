from ultralytics import YOLO
import pandas as pd
import time
from pathlib import Path

# Load best model
model = YOLO("weights/yolo11n-obb.pt")

# Train
results = model.train(
    data="dataset/data.yaml",
    epochs=100,
    imgsz=640,
    device="cuda"
)

best_model_path = Path(results.save_dir) / "weights" / "best.pt"
if best_model_path.exists():
    model = YOLO(str(best_model_path))

# Validate
metrics = model.val()

# --- Inspect available metric fields once ---
print("metrics type:", type(metrics))
print("metrics attrs:", [a for a in dir(metrics) if not a.startswith("_")])

# For OBB models, Ultralytics usually stores metrics under .obb
metric_obj = getattr(metrics, "obb", None)
if metric_obj is None:
    metric_obj = getattr(metrics, "box", None)

if metric_obj is None:
    raise RuntimeError("Could not find OBB/box metrics on validation output.")

print("metric_obj attrs:", [a for a in dir(metric_obj) if not a.startswith("_")])

# Class names
names = model.names  # dict: class_id -> class_name

# Try common Ultralytics per-class fields
# These names can vary slightly by version.
p = getattr(metric_obj, "p", None)          # precision per class
r = getattr(metric_obj, "r", None)          # recall per class
ap50 = getattr(metric_obj, "ap50", None)    # mAP50 per class
ap = getattr(metric_obj, "ap", None)        # mAP50-95 per class

# Validation stats often contain per-class counts
# Try several possible locations
instances = None
for attr in ["nt_per_class", "instances", "n", "nc_instances"]:
    if hasattr(metric_obj, attr):
        instances = getattr(metric_obj, attr)
        break

# Fallback: inspect metrics.results_dict
results_dict = getattr(metrics, "results_dict", {})
print("results_dict:", results_dict)

# Build table if per-class metrics are available
rows = []

# "All" summary row from aggregate metrics
mean_p = results_dict.get("metrics/precision(B)", results_dict.get("metrics/precision", None))
mean_r = results_dict.get("metrics/recall(B)", results_dict.get("metrics/recall", None))
mean_map50 = results_dict.get("metrics/mAP50(B)", results_dict.get("metrics/mAP50", None))
mean_map5095 = results_dict.get("metrics/mAP50-95(B)", results_dict.get("metrics/mAP50-95", None))

total_instances = int(sum(instances)) if instances is not None else None

rows.append({
    "Class": "All",
    "Instances": total_instances,
    "Precision": mean_p,
    "Recall": mean_r,
    "mAP50": mean_map50,
    "mAP50-95": mean_map5095,
})

# Per-class rows
if all(x is not None for x in [p, r, ap50, ap]):
    num_classes = len(p)
    for i in range(num_classes):
        rows.append({
            "Class": names[i] if isinstance(names, dict) else names[i],
            "Instances": int(instances[i]) if instances is not None else None,
            "Precision": float(p[i]),
            "Recall": float(r[i]),
            "mAP50": float(ap50[i]),
            "mAP50-95": float(ap[i]),
        })
else:
    print("Per-class arrays not found directly. Inspect metric_obj attrs above and adjust field names.")

df = pd.DataFrame(rows)

# Format for display
for col in ["Precision", "Recall", "mAP50", "mAP50-95"]:
    if col in df.columns:
        df[col] = df[col].map(lambda x: f"{x:.3f}" if pd.notnull(x) else "")

print(df.to_string(index=False))

# Save CSV for thesis tables
df.to_csv("validation_summary_table.csv", index=False)
print("Saved validation_summary_table.csv")
