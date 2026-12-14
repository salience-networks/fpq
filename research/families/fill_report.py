"""Copy the generated latency and summary tables from results/summary.md into the report, with readable model names:
replaces the markers {{SUMMARY_TABLE}}, {{T1}}, {{T8}} and {{GM}} in docs/reports/2026-12-13-model-families.md.

  python research/families/summarize.py && python research/families/fill_report.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REPORT = os.path.join(ROOT, "plans", "reports", "2026-12-13-model-families.md")
SUMMARY = os.path.join(HERE, "results", "summary.md")
NAMES = {"yolov5nu": "YOLOv5n (u)", "yolov8n": "YOLOv8n", "yolov9t": "YOLOv9t", "yolov10n": "YOLOv10n",
         "yolo11n": "YOLO11n", "yolo12n": "YOLO12n", "yolov5su": "YOLOv5s (u)", "yolov8s": "YOLOv8s",
         "yolov9s": "YOLOv9s", "yolov10s": "YOLOv10s", "yolo11s": "YOLO11s", "yolo12s": "YOLO12s",
         "resnet18": "ResNet-18", "resnet50": "ResNet-50", "mobilenet_v2": "MobileNetV2",
         "mobilenet_v3_large": "MobileNetV3-Large", "efficientnet_b0": "EfficientNet-B0",
         "convnext_tiny": "ConvNeXt-Tiny"}


def table_after(text, heading):
    """the first markdown table after `heading` (a line of the summary)"""
    lines = text.splitlines()
    i = lines.index(heading)
    while not lines[i].startswith("|"):
        i += 1
    out = []
    while i < len(lines) and lines[i].startswith("|"):
        out.append(lines[i])
        i += 1
    return out


def pretty(rows, header=None):
    out = []
    for k, row in enumerate(rows):
        cells = row.split("|")
        if k >= 2:
            cells[1] = " " + NAMES.get(cells[1].strip(), cells[1].strip()) + " "
        row = "|".join(cells)
        row = re.sub(r"(\d)x\b", r"\1×", row)
        out.append(row)
    if header:
        out[0] = header
    return "\n".join(out)


def main():
    s = open(SUMMARY, encoding="utf-8").read()
    rep = open(REPORT, encoding="utf-8").read()
    t_head = ("| Model | PyTorch | ONNX Runtime | OpenVINO | ours fp32 | ours int8 | int8 vs ONNX Runtime | "
              "int8 vs OpenVINO | int8 vs PyTorch | int8 vs ours fp32 |")
    fills = {
        "{{SUMMARY_TABLE}}": pretty(
            table_after(s, "## Summary (accuracy: COCO mAP50-95 or ImageNetV2 top-1, fp32 = ONNX Runtime; speed: "
                           "ours int8)"),
            "| Model | Accuracy, fp32 | Accuracy, int8 | Change (points) | int8 ms, 1 / 8 threads | "
            "Speed-up vs ONNX Runtime, 1 / 8 | vs OpenVINO, 1 / 8 | vs PyTorch, 1 / 8 |"),
        "{{T1}}": pretty(table_after(s, "### 1 thread"), t_head),
        "{{T8}}": pretty(table_after(s, "### 8 threads"), t_head),
        "{{GM}}": pretty(table_after(s, "### int8 speed-up, geometric mean per family"),
                         "| Family | Threads | vs ONNX Runtime | vs OpenVINO | vs PyTorch | vs ours fp32 |"),
    }
    missing = [k for k in fills if k not in rep]
    for k, v in fills.items():
        rep = rep.replace(k, v)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(rep)
    print("filled:", [k for k in fills if k not in missing], "not in the report:", missing)
    left = re.findall(r"\{\{[A-Z0-9_]+\}\}", rep)
    print("markers left:", left)
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
