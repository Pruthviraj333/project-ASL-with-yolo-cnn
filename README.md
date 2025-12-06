# FA2 - Real-Time ASL Alphabet Recognition (YOLOv8 + CNN)

This repository contains code and instructions for the FA2 implementation of the mini-project:
Real-Time ASL Alphabet to Text Conversion using a two-stage pipeline:
1. YOLOv8 for hand detection (ROI extraction)
2. Lightweight CNN for ASL alphabet classification (A-Z)

Files and folders:

- models/ : trained models saved here (asl_cnn.h5, yolov8-hand.pt)
- src/ : source scripts (train, evaluate, inference)
- outputs/ : generated outputs (training_curves.png, confusion_matrix.png)


Quick setup:
pip install -r requirements.txt
# Prepare dataset structure as described in FA1 and this README
python src/cnn_train.py
python src/evaluate_cnn.py
# For detection (requires a hand-detection YOLOv8 model)
python src/combined_inference.py

Notes:

- Save class_indices.json created during training; combined_inference.py reads it.