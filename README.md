# YOLO Inference Post-Processing

This project implements the **post-processing stage of YOLO object detection**.

It focuses on inference-time logic such as:
- score filtering
- Intersection over Union (IoU)
- class-aware Non-Max Suppression (NMS)
- bounding box coordinate conversions

No model training is included. A pretrained YOLO model is assumed.
