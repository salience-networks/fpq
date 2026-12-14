"""Export YOLO26 checkpoints to ONNX with the official Ultralytics exporter (the baseline we compete with)."""
import sys

from ultralytics import YOLO

for path in sys.argv[1:] or ["models/yolo26n.pt"]:
    out = YOLO(path).export(format="onnx", imgsz=640, simplify=True, dynamic=False, batch=1)
    print("exported", out)
